import os
import random
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]

from audio_analyzer import (
    BannerPlacementResult,
    SmartTrimResult,
    compute_banner_placements,
    compute_smart_banner_time,
)
from face_detector import FaceWebcamDetector, WebcamCrop
from ffmpeg_utils import WIN_NO_WINDOW, check_nvenc_support, get_ffmpeg_path
from subtitle_burner import SubtitleGenerator
from youtube_uploader import evaluate_transcript_hype


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class VideoClipper:
    """
    Склеивает .ts сегменты из кольцевого буфера, автоматически находит вебкамеру с лицом стримера
    (через нейросеть YuNet), генерирует субтитры Faster-Whisper и собирает вертикальный TikTok-ролик 9:16:
    [Сверху: крупно вебка стримера] + [По центру/снизу: экран самой трансляции] + [Баннер] + [Динамические субтитры].
    """

    def __init__(
        self,
        buffer_dir: Path,
        clips_dir: Path,
        video_cfg: dict,
        sub_generator: SubtitleGenerator,
    ):
        self.buffer_dir = buffer_dir.resolve()
        self.clips_dir = clips_dir.resolve()
        self.base_dir = Path(__file__).resolve().parent
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        self.video_cfg = video_cfg
        self.sub_generator = sub_generator
        self.face_detector = FaceWebcamDetector()

        self.mode: str = str(video_cfg.get("mode", "tiktok"))
        self.webcam_mode: str = str(video_cfg.get("webcam_position", "auto"))
        self.width: int = int(video_cfg.get("width", 1080))
        self.height: int = int(video_cfg.get("height", 1920))
        self.center_zoom: float = max(1.0, float(video_cfg.get("center_zoom", 1.35)))
        self.blur_strength: int = max(4, int(video_cfg.get("blur_strength", 25)))
        self.climax_zoom: bool = bool(video_cfg.get("climax_zoom", True))
        self.audio_normalize: bool = bool(video_cfg.get("audio_normalize", True))
        self.banner_cfg: dict = dict(video_cfg.get("banner") or {})
        self._banner_meta_cache: dict[tuple[str, int], dict] = {}
        self.last_skip_reason: str = ""
        self.last_banner_pause_info: str = ""
        self.last_transcript_text: str = ""
        self.last_layout_info: str = ""

        self.ffmpeg_exe = get_ffmpeg_path()
        want_nvenc = bool(video_cfg.get("use_nvenc", True))
        self.nvenc_available = want_nvenc and check_nvenc_support(self.ffmpeg_exe)

        # Очищаем зависшие временные файлы от прерванных рендеров (старше 2 часов)
        stale_cutoff = time.time() - 7200.0
        for pattern in ("concat_*.txt", "raw_*.mp4", "subs_*.ass", "render_*.mp4"):
            for stale_file in self.buffer_dir.glob(pattern):
                try:
                    if stale_file.is_file() and stale_file.stat().st_mtime < stale_cutoff:
                        stale_file.unlink()
                except OSError:
                    pass

    def update_banner_cfg(self, banner_cfg: dict) -> None:
        self.banner_cfg = dict(banner_cfg or {})

    def _audio_master_filter(self) -> str:
        if self.audio_normalize:
            return "dynaudnorm=f=150:g=13:p=0.88,loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.95"
        return "dynaudnorm=f=150:g=13:p=0.90"

    def _get_banner_speed(self) -> float:
        """Возвращает скорость баннера, строго ограниченную диапазоном [1.00, 1.10]."""
        try:
            sp = float(self.banner_cfg.get("speed", 1.0) or 1.0)
        except (TypeError, ValueError):
            sp = 1.0
        return round(max(1.0, min(1.10, sp)), 3)

    def _resolve_banner_path(self) -> Optional[Path]:
        if not self.banner_cfg.get("enabled", False):
            return None
        raw_path = str(self.banner_cfg.get("path", "") or "").strip()
        if not raw_path:
            return None
        p = Path(raw_path)
        if not p.is_absolute():
            p = (self.base_dir / p).resolve()
        return p if p.exists() and p.is_file() else None

    def _probe_media_meta(self, path: Path) -> tuple[float, bool, bool, int]:
        """Возвращает (duration_sec, has_audio, has_alpha, fps_int) через ffmpeg -i."""
        try:
            r = subprocess.run(
                [self.ffmpeg_exe, "-hide_banner", "-i", str(path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=WIN_NO_WINDOW,
            )
            txt = r.stderr or ""
        except Exception:
            return 0.0, False, False, 30

        dur = 0.0
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
        if m_dur:
            dur = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        has_audio = bool(re.search(r"Stream #\d+:\d+.*Audio:", txt))
        has_alpha = bool(re.search(r"Stream #\d+:\d+.*Video:.*\b(rgba|argb|bgra|abgr|yuva\w*|pal8)\b", txt))
        fps = 30
        m_fps = re.search(r"Stream #\d+:\d+.*Video:.*?(\d+(?:\.\d+)?)\s*fps", txt)
        if m_fps:
            try:
                fps_val = float(m_fps.group(1))
                fps = 60 if fps_val >= 45.0 else 30
            except ValueError:
                fps = 30
        return dur, has_audio, has_alpha, fps

    def _inspect_banner_asset(self, banner_path: Path) -> dict:
        """Кэширует метаданные баннера, проверяет реальный alpha-слой и цвет хромакея по углам кадра."""
        mtime = int(banner_path.stat().st_mtime)
        cache_key = (str(banner_path), mtime)
        if cache_key in self._banner_meta_cache:
            return self._banner_meta_cache[cache_key]

        is_image = banner_path.suffix.lower() in IMAGE_EXTS
        dur, has_audio, has_alpha, _fps = self._probe_media_meta(banner_path)
        if is_image or dur <= 0.0:
            dur = max(1.0, float(self.banner_cfg.get("static_duration", 3.5)))
            has_audio = False
        else:
            # Полная длительность анимации и концовки звука баннера без обрезки
            dur = round(dur, 2)

        detected_hex: Optional[str] = None
        if not has_alpha:
            tmp_png = self.buffer_dir / f"_ban_probe_{mtime}.png"
            try:
                arr: Optional[np.ndarray] = None
                if is_image:
                    if Image is not None:
                        img = Image.open(banner_path)
                        if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
                            has_alpha = True
                        else:
                            arr = np.array(img.convert("RGB"))
                else:
                    probe_t = min(1.0, max(0.25, dur * 0.25))
                    subprocess.run(
                        [
                            self.ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{probe_t:.2f}", "-i", str(banner_path),
                            "-frames:v", "1", "-pix_fmt", "rgba", str(tmp_png),
                        ],
                        capture_output=True,
                        timeout=15,
                        creationflags=WIN_NO_WINDOW,
                    )
                    if tmp_png.exists() and Image is not None:
                        rgba_arr = np.array(Image.open(tmp_png).convert("RGBA"))
                        alpha_ch = rgba_arr[:, :, 3]
                        if int(alpha_ch.min()) < 245 and int(alpha_ch.max()) > 10:
                            has_alpha = True
                        else:
                            arr = rgba_arr[:, :, :3]

                if arr is not None and not has_alpha and arr.shape[0] > 20 and arr.shape[1] > 20:
                    corners = np.array([arr[5, 5], arr[5, -6], arr[-6, 5], arr[-6, -6]], dtype=np.float32)
                    med = np.median(corners, axis=0)
                    max_dist = float(np.max(np.linalg.norm(corners - med, axis=1)))
                    if max_dist <= 28.0:
                        r_c, g_c, b_c = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
                        detected_hex = f"0x{r_c:02x}{g_c:02x}{b_c:02x}"
            except Exception:
                pass
            finally:
                tmp_png.unlink(missing_ok=True)

        info = {
            "is_image": is_image,
            "duration": dur,
            "has_audio": has_audio,
            "has_alpha": has_alpha,
            "chromakey_hex": detected_hex,
        }
        self._banner_meta_cache[cache_key] = info
        return info

    def create_clip_from_segments(
        self,
        segments: list[Path],
        channel: str,
        peak_score: float,
        fallback_webcam_crop: Optional[dict] = None,
        max_duration: Optional[float] = None,
        skip_silent_afk: bool = False,
    ) -> tuple[Optional[Path], int, float]:
        """
        Полный цикл создания одного клипа:
        1. Склеивание .ts сегментов во временный исходник
        2. Авто-поиск лица/вебкамеры стримера на кадрах клипа (YuNet ONNX)
        3. Распознавание речи через Faster-Whisper и генерация .ass субтитров
        4. Финальный рендер в формат TikTok 9:16 (Вебка сверху + Экран снизу + Субтитры)
        """
        t0 = time.perf_counter()
        if not segments:
            return None, 0, 0.0

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{channel}_{stamp}_score{int(peak_score)}"
        self.last_skip_reason = ""
        self.last_banner_pause_info = ""
        self.last_transcript_text = ""
        self.last_layout_info = ""

        has_active_banner = self._resolve_banner_path() is not None

        concat_list_path = self.buffer_dir / f"concat_{job_id}.txt"
        raw_mp4_path = self.buffer_dir / f"raw_{job_id}.mp4"
        ass_path = self.buffer_dir / f"subs_{job_id}.ass"
        render_tmp_path = self.buffer_dir / f"render_{job_id}.mp4"
        prefix = "с_баннером_" if has_active_banner else "клип_"
        final_mp4_path = self.clips_dir / f"{prefix}{job_id}.mp4"

        try:
            concat_lines = []
            for seg in segments:
                if seg.exists() and seg.stat().st_size > 1024:
                    safe_path = str(seg.resolve()).replace("\\", "/")
                    concat_lines.append(f"file '{safe_path}'")

            if not concat_lines:
                return None, 0, 0.0

            concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

            concat_cmd = [
                self.ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
                str(raw_mp4_path),
            ]
            res = subprocess.run(
                concat_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                creationflags=WIN_NO_WINDOW,
            )
            if res.returncode != 0 or not raw_mp4_path.exists():
                print(f"[clipper] Ошибка склейки сегментов: {res.stderr.strip()[-500:]}")
                return None, 0, 0.0

            # 2. Авто-определение области вебкамеры со стримером (динамически по ЭТОМУ клипу)
            cam_crop: Optional[WebcamCrop] = None
            if self.mode == "tiktok" and self.webcam_mode != "none":
                cam_crop = self.face_detector.detect_webcam_for_video(
                    video_path=raw_mp4_path,
                    target_aspect=self.width / 620.0,
                    position_mode=self.webcam_mode,
                    fallback_crop=fallback_webcam_crop,
                    channel=channel,
                )
            if cam_crop is None:
                self.last_layout_info = "🎮 без вебки"
            elif cam_crop.is_fullscreen_face:
                self.last_layout_info = "🌐 IRL / полный кадр"
            else:
                self.last_layout_info = f"📷 вебка ({cam_crop.preset_name}, {int(cam_crop.w * 100)}x{int(cam_crop.h * 100)}%)"

            # 3. Генерируем .ass субтитры через Faster-Whisper и рассчитываем умную подрезку Smart Hook
            effective_max_dur = max_duration
            if has_active_banner and max_duration is not None and bool(self.banner_cfg.get("pause_video", True)):
                ban_p = self._resolve_banner_path()
                if ban_p is not None and max_duration >= 22.0:
                    ban_speed = self._get_banner_speed()
                    ban_dur_est = float(self._inspect_banner_asset(ban_p)["duration"]) / ban_speed
                    n_banners = 1 if max_duration <= 60.5 else max(1, int((max_duration - 10.0 - 30.0) // 60.0) + 1)
                    effective_max_dur = max(15.0, max_duration - n_banners * ban_dur_est)

            word_count, trim_info = self.sub_generator.generate_ass_and_trim(
                raw_mp4_path, ass_path, max_duration=effective_max_dur
            )
            self.last_transcript_text = " ".join(
                str(w.word).strip() for w in (getattr(self.sub_generator, "last_words", None) or [])
            )

            # Отсеиваем короткие обрывки (< 18 сек), пустые моменты без речи стримера (< 6 слов),
            # а также английские катсцены без комментариев стримера, рекламу, розыгрыши и проверки звука ДО рендера!
            if skip_silent_afk:
                if trim_info is not None:
                    trimmed_len = float(trim_info.trim_end - trim_info.trim_start)
                    if trimmed_len < 18.0:
                        self.last_skip_reason = f"пропущен слишком короткий фрагмент ({trimmed_len:.1f}с < 18с)"
                        return None, 0, time.perf_counter() - t0
                    if trim_info.is_silent_afk:
                        self.last_skip_reason = "пропущен пустой/AFK момент (тишина)"
                        return None, 0, time.perf_counter() - t0
                if self.sub_generator.enabled:
                    if word_count < 6:
                        self.last_skip_reason = f"пропущен пустой момент без речи стримера (слов: {word_count} < 6)"
                        return None, 0, time.perf_counter() - t0
                    _sp_delta, sp_reason, is_low_value = evaluate_transcript_hype(
                        self.last_transcript_text, words_cnt=word_count
                    )
                    if is_low_value:
                        self.last_skip_reason = f"пропущен нецелевой фрагмент по речи Whisper ({sp_reason})"
                        return None, 0, time.perf_counter() - t0

            has_subs = word_count > 0 and ass_path.exists()

            # 4. Рендерим итоговое видео во временный файл, затем атомарно переносим в clips/
            self._render_final_video(
                raw_mp4_path=raw_mp4_path,
                ass_path=ass_path if has_subs else None,
                final_mp4_path=render_tmp_path,
                cam_crop=cam_crop,
                trim_info=trim_info,
                use_banner=has_active_banner,
            )

            if render_tmp_path.exists() and render_tmp_path.stat().st_size > 10_000:
                try:
                    os.replace(render_tmp_path, final_mp4_path)
                except OSError:
                    shutil.move(str(render_tmp_path), str(final_mp4_path))

            elapsed = time.perf_counter() - t0
            return (final_mp4_path if final_mp4_path.exists() else None), word_count, elapsed

        finally:
            for temp_file in (concat_list_path, raw_mp4_path, ass_path, render_tmp_path):
                if temp_file.exists():
                    try:
                        temp_file.unlink()
                    except OSError:
                        pass

    @staticmethod
    def _pick_clean_pause_time(
        target_t: float,
        clip_dur: float,
        words: list,
        phrases: Optional[list] = None,
        trim_info: Optional[SmartTrimResult] = None,
        position_mode: str = "smart",
        pause_video: bool = True,
        ban_dur: float = 3.5,
    ) -> BannerPlacementResult:
        """Подбирает идеальную точку вставки баннера (интрига перед кульминацией + чистая граница фразы)."""
        return compute_smart_banner_time(
            clip_dur=clip_dur,
            position_mode=position_mode,
            words=words,
            phrases=phrases,
            trim_info=trim_info,
            pause_video=pause_video,
            ban_dur=ban_dur,
        )

    def _render_final_video(
        self,
        raw_mp4_path: Path,
        ass_path: Optional[Path],
        final_mp4_path: Path,
        cam_crop: Optional[WebcamCrop] = None,
        trim_info: Optional[SmartTrimResult] = None,
        use_banner: bool = True,
        force_cpu: bool = False,
    ) -> None:
        """
        Собирает вертикальный кадр 1080x1920:
        - Если найдена угловая вебкамера (cam_crop и не fullscreen):
          Сверху (1080x620) крупно показывается лицо/вебка стримера,
          ниже (Y=626) — экран самой трансляции, внизу — динамические субтитры.
        - Если стример на весь экран (Just Chatting) или без вебки:
          Показывается центральный кроп трансляции на размытом фоне.
        """
        raw_mp4_path = raw_mp4_path.resolve()
        final_mp4_path = final_mp4_path.resolve()

        if self.mode == "tiktok":
            w, h = self.width, self.height
            small_w, small_h = max(180, w // 4), max(320, h // 4)
            sigma = max(4, self.blur_strength // 2)
            zoom = self.center_zoom

            use_split_cam = (cam_crop is not None) and (not cam_crop.is_fullscreen_face)

            if use_split_cam and cam_crop is not None:
                cam_h_px = int(round(h * 0.325))  # ~624px сверху под вебкамеру стримера
                cx = max(0.0, min(0.95, float(cam_crop.x)))
                cy = max(0.0, min(0.95, float(cam_crop.y)))
                cw = max(0.05, min(1.0 - cx, float(cam_crop.w)))
                ch = max(0.05, min(1.0 - cy, float(cam_crop.h)))
                max_fg_h = h - cam_h_px - 6

                # Если вебка слева, чуть сдвигаем кроп основного экрана вправо (и наоборот),
                # чтобы центр игры/видео был виден идеально и не дублировал угол с вебкой
                if zoom > 1.05:
                    if cx + cw / 2.0 < 0.35:
                        fg_x_expr = f"(iw-iw/{zoom:.2f})*0.82"
                    elif cx + cw / 2.0 > 0.65:
                        fg_x_expr = f"(iw-iw/{zoom:.2f})*0.18"
                    else:
                        fg_x_expr = f"(iw-iw/{zoom:.2f})*0.50"
                else:
                    fg_x_expr = "0"

                if self.climax_zoom and trim_info is not None:
                    peak_rel = max(0.8, trim_info.peak_audio_time - trim_info.trim_start)
                    t_z0 = max(0.4, peak_rel - 0.35)
                    t_z1 = t_z0 + 3.2
                    zw = int(round(w * 1.18))
                    zh = int(round(cam_h_px * 1.18))
                    cam_branch = (
                        f"[cam_in]crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
                        f"scale={w}:{cam_h_px}:force_original_aspect_ratio=increase,"
                        f"crop={w}:{cam_h_px},split=2[cam_base][cam_z_in];"
                        f"[cam_z_in]scale={zw}:{zh},crop={w}:{cam_h_px}:(iw-{w})/2:(ih-{cam_h_px})*0.42[cam_z];"
                        f"[cam_base][cam_z]overlay=0:0:enable='between(t\\,{t_z0:.2f}\\,{t_z1:.2f})'[cam];"
                    )
                else:
                    cam_branch = (
                        f"[cam_in]crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
                        f"scale={w}:{cam_h_px}:force_original_aspect_ratio=increase,"
                        f"crop={w}:{cam_h_px}[cam];"
                    )

                base_filter = (
                    f"[0:v]split=3[bg_in][fg_in][cam_in];"
                    f"[bg_in]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,"
                    f"crop={small_w}:{small_h},gblur=sigma={sigma},"
                    f"scale={w}:{h},eq=brightness=-0.10:saturation=1.1[bg];"
                    f"{cam_branch}"
                    f"[fg_in]crop=iw/{zoom:.2f}:ih:{fg_x_expr}:0,scale={w}:-2,crop={w}:min(ih\\,{max_fg_h})[fg];"
                    f"[bg][cam]overlay=0:0[tmp1];"
                    f"[tmp1][fg]overlay=(W-w)/2:{cam_h_px + 6},"
                    f"drawbox=x=0:y={cam_h_px}:w={w}:h=6:color=#18181b@1:t=fill[base_v]"
                )
            else:
                if cam_crop is not None and cam_crop.is_fullscreen_face:
                    irl_zoom = max(zoom, 1.45)
                    cw_norm = 1.0 / irl_zoom
                    fx = max(0.15, min(0.85, float(getattr(cam_crop, "focus_x", 0.5))))
                    pan = max(0.0, min(1.0, (fx - cw_norm * 0.5) / max(1e-4, 1.0 - cw_norm)))
                    crop_expr = f"crop=iw/{irl_zoom:.2f}:ih:(iw-iw/{irl_zoom:.2f})*{pan:.3f}:0,scale={w}:-2[fg];"
                else:
                    crop_expr = f"crop=iw/{zoom:.2f}:ih,scale={w}:-2[fg];"
                base_filter = (
                    f"[0:v]split=2[bg_in][fg_in];"
                    f"[bg_in]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,"
                    f"crop={small_w}:{small_h},gblur=sigma={sigma},"
                    f"scale={w}:{h},eq=brightness=-0.08:saturation=1.1[bg];"
                    f"[fg_in]{crop_expr}"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base_v]"
                )
        else:
            w, h = 1920, 1080
            base_filter = "[0:v]scale=1920:1080[base_v]"

        # Подготовка рекламного баннера (видео с хромакеем / прозрачностью или PNG) + звук баннера
        banner_path = self._resolve_banner_path() if use_banner else None
        extra_inputs: list[str] = []
        audio_map = "0:a?"
        filter_parts = [base_filter]
        temp_ban_ass_path: Optional[Path] = None

        if banner_path is not None:
            raw_dur, main_has_audio, _, main_fps = self._probe_media_meta(raw_mp4_path)
            if trim_info is not None and trim_info.trim_end > trim_info.trim_start + 3.0:
                clip_dur = trim_info.trim_end - trim_info.trim_start
            else:
                clip_dur = raw_dur if raw_dur > 0 else 30.0

            ban_info = self._inspect_banner_asset(banner_path)
            ban_speed = self._get_banner_speed()
            raw_ban_dur = float(ban_info["duration"])
            is_img = bool(ban_info["is_image"])
            ban_dur = round(max(0.5, raw_ban_dur if is_img else (raw_ban_dur / ban_speed)), 3)
            pause_video = bool(self.banner_cfg.get("pause_video", True))

            width_ratio = max(
                0.35, min(1.0, float(self.banner_cfg.get("width_ratio", 0.88)) * random.uniform(0.985, 1.015))
            )
            pos_y = max(
                0.05, min(0.90, float(self.banner_cfg.get("pos_y", 0.48)) + random.uniform(-0.015, 0.015))
            )
            ban_w = max(120, int(round((w * width_ratio) / 2.0)) * 2)

            use_ck = bool(self.banner_cfg.get("chromakey", True))
            ck_cfg_color = str(self.banner_cfg.get("chromakey_color", "auto") or "auto").strip()
            ck_color: Optional[str] = None
            if use_ck and not ban_info["has_alpha"]:
                if ck_cfg_color.lower() != "auto":
                    ck_color = ck_cfg_color if ck_cfg_color.startswith("0x") else f"0x{ck_cfg_color.lstrip('#')}"
                else:
                    ck_color = ban_info["chromakey_hex"]

            if ban_info["has_alpha"]:
                # Встроенный альфа-канал (HEVC Alpha / RGBA): 100% непрозрачное тело + сохранение плавной тени
                key_chain = f"format=rgba,scale={ban_w}:-2,lut=a='if(gt(val,235),255,val)',"
            elif ck_color:
                sim = max(0.02, min(0.5, float(self.banner_cfg.get("chromakey_similarity", 0.14))))
                blend = max(0.0, min(0.3, float(self.banner_cfg.get("chromakey_blend", 0.06))))
                key_chain = f"format=rgba,chromakey={ck_color}:{sim:.2f}:{blend:.2f},scale={ban_w}:-2,"
            else:
                key_chain = f"format=rgba,scale={ban_w}:-2,"

            if is_img:
                extra_inputs.extend(["-loop", "1", "-t", f"{ban_dur:.2f}", "-i", str(banner_path)])
            else:
                extra_inputs.extend(["-i", str(banner_path)])

            speed_v_prefix = f"setpts=(PTS-STARTPTS)/{ban_speed:.4f}," if (not is_img and ban_speed > 1.001) else ""
            atempo_part = f"atempo={ban_speed:.4f}," if (not is_img and ban_speed > 1.001) else ""
            ban_vol = max(
                0.0, min(2.0, float(self.banner_cfg.get("volume", 1.0)) * random.uniform(0.98, 1.02))
            )
            pos_time = str(self.banner_cfg.get("position_time", "mid_per_minute"))
            words_list = getattr(self.sub_generator, "last_words", None) or []
            phrases_list = getattr(self.sub_generator, "last_phrases", None) or []

            if pause_video and clip_dur >= 4.0:
                # В момент появления баннера (1 раз в середине <=1 мин или в середине каждой минуты >1 мин)
                # основное видео и звук СТАВЯТСЯ НА ПАУЗУ, играет ТОЛЬКО анимация и озвучка баннера!
                raw_placements = compute_banner_placements(
                    clip_dur=clip_dur,
                    position_mode=pos_time,
                    words=words_list,
                    phrases=phrases_list,
                    trim_info=trim_info,
                    pause_video=True,
                    ban_dur=ban_dur,
                )
                placements: list[BannerPlacementResult] = []
                for pl in sorted(raw_placements, key=lambda x: x.pause_time):
                    tp = round(max(0.5, min(clip_dur - 0.5, float(pl.pause_time))), 3)
                    if not placements or (tp - placements[-1].pause_time) >= 2.0:
                        placements.append(
                            BannerPlacementResult(
                                pause_time=tp,
                                reason=pl.reason,
                                gap_sec=pl.gap_sec,
                                lead_before_climax=pl.lead_before_climax,
                                is_phrase_boundary=pl.is_phrase_boundary,
                            )
                        )
                if not placements:
                    placements = [
                        BannerPlacementResult(pause_time=round(clip_dur * 0.50, 3), reason="середина клипа")
                    ]

                pause_times = [pl.pause_time for pl in placements]
                k_ban = len(pause_times)
                if k_ban == 1:
                    self.last_banner_pause_info = f"{pause_times[0]:.1f}с ({placements[0].reason})"
                else:
                    fmt_ts = []
                    for idx_b, pt in enumerate(pause_times):
                        ft = pt + idx_b * ban_dur
                        mm, ss = divmod(int(round(ft)), 60)
                        fmt_ts.append(f"{mm}:{ss:02d}")
                    self.last_banner_pause_info = f"{', '.join(fmt_ts)} ({k_ban} шт., по середине каждой мин)"

                frame_step = max(0.03, 1.5 / float(main_fps))

                # Готовим чистую версию субтитров с разрывом в каждой точке паузы
                effective_ass_path = ass_path
                if ass_path is not None and hasattr(self.sub_generator, "write_ass_for_pauses"):
                    cand_ass = ass_path.with_name(f"{ass_path.stem}_ban{ass_path.suffix}")
                    try:
                        if self.sub_generator.write_ass_for_pauses(cand_ass, pause_times) and cand_ass.exists():
                            effective_ass_path = cand_ass
                            temp_ban_ass_path = cand_ass
                    except Exception:
                        effective_ass_path = ass_path

                # Наложение субтитров на исходное видео (пока таймкоды 1-в-1 совпадают с речью)
                if effective_ass_path is not None:
                    filter_parts.append(
                        f"[base_v]ass={effective_ass_path.name},setsar=1,fps={main_fps},format=yuv420p[main_v]"
                    )
                else:
                    filter_parts.append(f"[base_v]setsar=1,fps={main_fps},format=yuv420p[main_v]")

                # Делим [main_v] на (k_ban + 1) фрагмент видео и k_ban стоп-кадров
                v_main_lbls = [f"[v_p{i}_in]" for i in range(k_ban + 1)]
                v_frz_lbls = [f"[v_frz{i}_in]" for i in range(k_ban)]
                filter_parts.append(f"[main_v]split={2 * k_ban + 1}{''.join(v_main_lbls + v_frz_lbls)}")

                bounds = [0.0, *pause_times]
                for i in range(k_ban + 1):
                    t0_seg = bounds[i]
                    if i < k_ban:
                        t1_seg = bounds[i + 1]
                        filter_parts.append(
                            f"[v_p{i}_in]trim=start={t0_seg:.3f}:end={t1_seg:.3f},setpts=PTS-STARTPTS[v_p{i}]"
                        )
                    else:
                        filter_parts.append(f"[v_p{i}_in]trim=start={t0_seg:.3f},setpts=PTS-STARTPTS[v_p{i}]")

                for i, tp in enumerate(pause_times):
                    filter_parts.append(
                        f"[v_frz{i}_in]trim=start={tp:.3f}:end={min(clip_dur, tp + frame_step):.3f},"
                        f"setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={ban_dur:.3f},"
                        f"trim=duration={ban_dur:.3f},setpts=PTS-STARTPTS[v_frz_bg_{i}]"
                    )

                ban_v_core = (
                    f"[1:v]{speed_v_prefix}fps={main_fps},{key_chain}"
                    f"trim=duration={ban_dur:.3f},setpts=PTS-STARTPTS"
                )
                if k_ban == 1:
                    filter_parts.append(f"{ban_v_core}[ban_v_0]")
                else:
                    ban_lbls = "".join(f"[ban_v_{i}]" for i in range(k_ban))
                    filter_parts.append(f"{ban_v_core},split={k_ban}{ban_lbls}")

                for i in range(k_ban):
                    filter_parts.append(
                        f"[v_frz_bg_{i}][ban_v_{i}]overlay=(W-w)/2:(H-h)*{pos_y:.3f}:"
                        f"eof_action=pass:shortest=1,setsar=1,format=yuv420p[v_mid_{i}]"
                    )

                has_ban_audio = bool(ban_info["has_audio"]) and ban_vol > 0.01
                if main_has_audio or has_ban_audio:
                    if main_has_audio:
                        a_lbls = "".join(f"[a_p{i}_in]" for i in range(k_ban + 1))
                        filter_parts.append(
                            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,"
                            f"dynaudnorm=f=150:g=13:p=0.90,asplit={k_ban + 1}{a_lbls}"
                        )
                        for i in range(k_ban + 1):
                            t0_seg = bounds[i]
                            if i < k_ban:
                                t1_seg = bounds[i + 1]
                                filter_parts.append(
                                    f"[a_p{i}_in]atrim=start={t0_seg:.3f}:end={t1_seg:.3f},asetpts=PTS-STARTPTS[a_p{i}]"
                                )
                            else:
                                filter_parts.append(
                                    f"[a_p{i}_in]atrim=start={t0_seg:.3f},asetpts=PTS-STARTPTS[a_p{i}]"
                                )
                    else:
                        for i in range(k_ban + 1):
                            t0_seg = bounds[i]
                            seg_dur = (bounds[i + 1] - t0_seg) if i < k_ban else max(0.05, clip_dur - t0_seg)
                            filter_parts.append(
                                f"anullsrc=r=48000:cl=stereo,atrim=duration={seg_dur:.3f},asetpts=PTS-STARTPTS[a_p{i}]"
                            )

                    if has_ban_audio:
                        ban_norm = "loudnorm=I=-14:TP=-1.5:LRA=11," if self.audio_normalize else ""
                        ban_a_core = (
                            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,{atempo_part}"
                            f"{ban_norm}volume={ban_vol:.2f},apad=whole_dur={ban_dur:.3f},"
                            f"atrim=duration={ban_dur:.3f},asetpts=PTS-STARTPTS"
                        )
                        if k_ban == 1:
                            filter_parts.append(f"{ban_a_core}[a_mid_0]")
                        else:
                            am_lbls = "".join(f"[a_mid_{i}]" for i in range(k_ban))
                            filter_parts.append(f"{ban_a_core},asplit={k_ban}{am_lbls}")
                    else:
                        for i in range(k_ban):
                            filter_parts.append(
                                f"anullsrc=r=48000:cl=stereo,atrim=duration={ban_dur:.3f},asetpts=PTS-STARTPTS[a_mid_{i}]"
                            )

                    concat_inputs = (
                        "".join(f"[v_p{i}][a_p{i}][v_mid_{i}][a_mid_{i}]" for i in range(k_ban))
                        + f"[v_p{k_ban}][a_p{k_ban}]"
                    )
                    if self.audio_normalize:
                        filter_parts.append(f"{concat_inputs}concat=n={2 * k_ban + 1}:v=1:a=1[outv][outa_raw]")
                        filter_parts.append("[outa_raw]loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.95[outa]")
                    else:
                        filter_parts.append(f"{concat_inputs}concat=n={2 * k_ban + 1}:v=1:a=1[outv][outa]")
                    audio_map = "[outa]"
                else:
                    concat_inputs = (
                        "".join(f"[v_p{i}][v_mid_{i}]" for i in range(k_ban))
                        + f"[v_p{k_ban}]"
                    )
                    filter_parts.append(f"{concat_inputs}concat=n={2 * k_ban + 1}:v=1:a=0[outv]")
            else:
                # Режим без паузы (поверх идущего видео)
                raw_placements = compute_banner_placements(
                    clip_dur=clip_dur,
                    position_mode=pos_time,
                    words=words_list,
                    phrases=phrases_list,
                    trim_info=trim_info,
                    pause_video=False,
                    ban_dur=ban_dur,
                )
                placements = []
                for pl in sorted(raw_placements, key=lambda x: x.pause_time):
                    ts = round(max(1.0, min(max(1.0, clip_dur - ban_dur - 0.5), float(pl.pause_time))), 3)
                    if not placements or (ts - placements[-1].pause_time) >= (ban_dur + 2.0):
                        placements.append(
                            BannerPlacementResult(
                                pause_time=ts,
                                reason=pl.reason,
                                gap_sec=pl.gap_sec,
                                lead_before_climax=pl.lead_before_climax,
                                is_phrase_boundary=pl.is_phrase_boundary,
                            )
                        )
                if not placements:
                    placements = [
                        BannerPlacementResult(
                            pause_time=round(max(1.0, clip_dur * 0.50 - ban_dur * 0.5), 3),
                            reason="середина клипа",
                        )
                    ]

                start_times = [pl.pause_time for pl in placements]
                k_ban = len(start_times)
                if k_ban == 1:
                    self.last_banner_pause_info = f"{start_times[0]:.1f}с ({placements[0].reason})"
                else:
                    fmt_ts = [f"{int(round(t)) // 60}:{int(round(t)) % 60:02d}" for t in start_times]
                    self.last_banner_pause_info = f"{', '.join(fmt_ts)} ({k_ban} шт., без паузы)"

                ban_v_core = f"[1:v]{speed_v_prefix}fps={main_fps},{key_chain}trim=duration={ban_dur:.3f}"
                if k_ban == 1:
                    filter_parts.append(f"{ban_v_core},setpts=PTS-STARTPTS+{start_times[0]:.3f}/TB[ban_v_0]")
                else:
                    split_lbls = "".join(f"[ban_raw_{i}]" for i in range(k_ban))
                    filter_parts.append(f"{ban_v_core},split={k_ban}{split_lbls}")
                    for i, t_ban_start in enumerate(start_times):
                        filter_parts.append(f"[ban_raw_{i}]setpts=PTS-STARTPTS+{t_ban_start:.3f}/TB[ban_v_{i}]")

                cur_v = "base_v"
                for i, t_ban_start in enumerate(start_times):
                    t_ban_end = min(clip_dur, t_ban_start + max(0.3, ban_dur))
                    nxt_v = "with_ban" if i == k_ban - 1 else f"with_ban_{i}"
                    filter_parts.append(
                        f"[{cur_v}][ban_v_{i}]overlay=(W-w)/2:(H-h)*{pos_y:.3f}:"
                        f"eof_action=pass:enable='between(t\\,{t_ban_start:.3f}\\,{t_ban_end:.3f})'[{nxt_v}]"
                    )
                    cur_v = nxt_v

                if ass_path is not None:
                    filter_parts.append(f"[with_ban]ass={ass_path.name},setsar=1,format=yuv420p[outv]")
                else:
                    filter_parts.append("[with_ban]setsar=1,format=yuv420p[outv]")

                if ban_info["has_audio"] and main_has_audio and ban_vol > 0.01:
                    filter_parts.append(
                        "[0:a]aresample=48000,aformat=channel_layouts=stereo,"
                        "dynaudnorm=f=150:g=13:p=0.90[main_a]"
                    )
                    ban_a_core = (
                        f"[1:a]aresample=48000,aformat=channel_layouts=stereo,{atempo_part}"
                        f"volume={ban_vol:.2f},atrim=duration={ban_dur:.3f},asetpts=PTS-STARTPTS"
                    )
                    if k_ban == 1:
                        delay_ms = int(round(start_times[0] * 1000))
                        filter_parts.append(f"{ban_a_core},adelay={delay_ms}|{delay_ms}[ban_a_0]")
                    else:
                        am_raw = "".join(f"[ban_araw_{i}]" for i in range(k_ban))
                        filter_parts.append(f"{ban_a_core},asplit={k_ban}{am_raw}")
                        for i, t_ban_start in enumerate(start_times):
                            delay_ms = int(round(t_ban_start * 1000))
                            filter_parts.append(f"[ban_araw_{i}]adelay={delay_ms}|{delay_ms}[ban_a_{i}]")
                    mix_inputs = "[main_a]" + "".join(f"[ban_a_{i}]" for i in range(k_ban))
                    if self.audio_normalize:
                        filter_parts.append(
                            f"{mix_inputs}amix=inputs={1 + k_ban}:duration=first:dropout_transition=0:normalize=0[outa_raw]"
                        )
                        filter_parts.append("[outa_raw]loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.95[outa]")
                    else:
                        filter_parts.append(
                            f"{mix_inputs}amix=inputs={1 + k_ban}:duration=first:dropout_transition=0:normalize=0[outa]"
                        )
                    audio_map = "[outa]"
        else:
            if ass_path is not None:
                filter_parts.append(f"[base_v]ass={ass_path.name},setsar=1,format=yuv420p[outv]")
            else:
                filter_parts.append("[base_v]setsar=1,format=yuv420p[outv]")

        filter_complex = ";".join(filter_parts)

        use_nvenc = self.nvenc_available and not force_cpu
        if use_nvenc:
            video_codec_args = [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "23",
                "-b:v",
                "6M",
                "-maxrate",
                "8M",
            ]
        else:
            video_codec_args = [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
            ]

        seek_args: list[str] = []
        if trim_info is not None and trim_info.trim_end > trim_info.trim_start + 3.0:
            if trim_info.trim_start > 0.05:
                seek_args.extend(["-ss", f"{trim_info.trim_start:.2f}"])
            seek_args.extend(["-to", f"{trim_info.trim_end:.2f}"])

        extra_audio_args: list[str] = []
        if audio_map == "0:a?":
            extra_audio_args = ["-af", self._audio_master_filter()]

        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *seek_args,
            "-i",
            str(raw_mp4_path),
            *extra_inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[outv]",
            "-map",
            audio_map,
            *extra_audio_args,
            *video_codec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-metadata",
            f"creation_time={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            "-movflags",
            "+faststart",
            str(final_mp4_path),
        ]

        try:
            res = subprocess.run(
                cmd,
                cwd=str(self.buffer_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                creationflags=WIN_NO_WINDOW,
            )
        finally:
            if temp_ban_ass_path is not None and temp_ban_ass_path.exists():
                try:
                    temp_ban_ass_path.unlink()
                except OSError:
                    pass
        if res.returncode != 0 and use_nvenc:
            print(f"[clipper] NVENC ошибка, пробую libx264 для этого клипа: {res.stderr.strip()[-300:]}")
            if not check_nvenc_support(self.ffmpeg_exe):
                self.nvenc_available = False
            self._render_final_video(
                raw_mp4_path,
                ass_path,
                final_mp4_path,
                cam_crop=cam_crop,
                trim_info=trim_info,
                use_banner=use_banner,
                force_cpu=True,
            )
        elif res.returncode != 0:
            raise RuntimeError(f"Ошибка рендера FFmpeg: {res.stderr.strip()[-800:]}")
