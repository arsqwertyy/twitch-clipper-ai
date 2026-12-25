import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ffmpeg_utils import WIN_NO_WINDOW, atomic_write_text
from publishing_utils import save_debug_error_screenshot
from youtube_uploader import (
    STREAMER_DISPLAY_NAMES,
    YouTubeShortsUploader,
    build_shorts_metadata,
    game_name_to_hashtags,
    parse_channel_from_filename,
)

VALID_TIKTOK_VISIBILITIES = ("public", "friends", "private")

TIKTOK_LOGIN_URL = "https://www.tiktok.com/login"
TIKTOK_UPLOAD_URL = "https://www.tiktok.com/tiktokstudio/upload?from=webapp"

DEFAULT_TIKTOK_CFG = {
    "enabled": True,
    "auto_upload": True,
    "visibility": "public",
    "min_viral_score": 0,
    "min_interval_minutes": 120,
    "max_per_day": 12,
    "auto_caption": True,
    "extra_hashtags": "",
    "delete_after_upload": True,
}

TIKTOK_SETUP_HELP_TEXT = (
    "Подключение авто-выкладки в TikTok через обычный Google Chrome — без флагов отладки, ключей и квот:\n\n"
    "1. В разделе «Авто-выкладка в TikTok» нажмите «🔑 Войти в TikTok Studio (Chrome)».\n"
    "2. Откроется обычное окно Chrome (без флагов отладки) на странице tiktok.com/login.\n"
    "   Войдите в аккаунт (лучше по QR-коду с телефона; при капче/2FA пройдите вручную),\n"
    "   убедитесь, что открылась ваша лента/профиль, и ЗАКРОЙТЕ окно Chrome.\n"
    "3. Программа автоматически проверит cookies и сохранит сессию в .tt_chrome_profile.\n\n"
    "Важно: если TikTok сбрасывает вход обратно на регистрацию даже в обычном Chrome,\n"
    "попробуйте вход по QR-коду или проверьте VPN/регион (TikTok ограничивает веб-вход для части IP/регионов)."
)

_PRIVACY_OPTION_LABELS: dict[str, tuple[str, ...]] = {
    "public": ("Все", "Everyone", "Public"),
    "friends": ("Друзья", "Friends"),
    "private": ("Только я", "Only you", "Private", "Only me"),
}

_CONFIRM_MODAL_TEXTS = (
    "Опубликовать",
    "Post now",
    "Continue to post",
    "Продолжить",
    "Confirm",
)

_SUCCESS_PHRASES = (
    "ваше видео загружено",
    "видео опубликовано",
    "видео загружается",
    "перейти к публикациям",
    "управление публикациями",
    "загрузить ещё",
    "загрузить еще",
    "your video has been uploaded",
    "your video is being uploaded",
    "manage your posts",
    "upload another video",
)

_CAPTCHA_SELECTORS = (
    "#captcha-verify-container-main-page",
    ".captcha_verify_container",
    '[id*="captcha-verify"]',
    'iframe[src*="captcha"]',
)

_CAPTCHA_TEXT_RE = re.compile(
    r"(?:verify to continue|пройдите проверку|drag the slider|перетащите ползунок|confirm you are human|подтвердите,?\s+что\s+вы\s+человек)",
    re.IGNORECASE,
)

_UPLOAD_ERROR_PHRASES = (
    "не удалось загрузить",
    "ошибка загрузки",
    "couldn't upload",
    "could not upload",
    "upload failed",
    "что-то пошло не так",
    "something went wrong",
)

_RETRY_BUTTON_LABELS = (
    "Повторить попытку",
    "Retry",
    "Try again",
)

_CONTENT_CHECK_MODAL_PHRASES = (
    "проверку контента",
    "автоматическую проверку",
    "content check",
    "copyright check",
)

_DISMISS_MODAL_BUTTON_LABELS = (
    "Отмена",
    "Cancel",
    "Не сейчас",
    "Not now",
    "Понятно",
    "Got it",
)

_MODAL_SELECTORS = (
    'div[role="dialog"], [class*="TUXModal"], [class*="modal-content"], [class*="Modal"]'
)


@dataclass
class TikTokUploadResult:
    ok: bool
    video_url: str = ""
    caption: str = ""
    actual_privacy: str = ""
    warning: str = ""
    error: str = ""
    needs_login: bool = False
    captcha_required: bool = False
    skipped_reason: str = ""
    deleted_local: bool = False


def build_tiktok_caption(
    channel: str,
    moment_tag: str = "",
    transcript_text: str = "",
    extra_hashtags: str = "",
    auto_caption: bool = True,
    game_name: str = "",
) -> str:
    """Генерирует чистое описание TikTok (<= 2200 символов) с хэштегами по стримеру, игре и теме."""
    ch_low = (channel or "twitch").strip().lower()
    if ch_low in STREAMER_DISPLAY_NAMES:
        _disp, ch_tags = STREAMER_DISPLAY_NAMES[ch_low]
    else:
        ch_tags = [f"#{ch_low}"] if re.fullmatch(r"[a-zA-Z0-9_]+", ch_low) else []

    yt_title, yt_desc = build_shorts_metadata(
        channel=ch_low,
        moment_tag=moment_tag,
        transcript_text=transcript_text,
        extra_hashtags="",
        title_hashtags="",
        auto_title=auto_caption,
        game_name=game_name,
    )

    tag_candidates: list[str] = []
    if extra_hashtags and extra_hashtags.strip():
        tag_candidates.extend(re.sub(r"\s+", " ", extra_hashtags.strip()).split())
    tag_candidates.extend(ch_tags[:2])
    if game_name:
        tag_candidates.extend(game_name_to_hashtags(game_name)[:2])
    for tok in yt_desc.split():
        if tok.startswith("#") and tok.lower() != "#shorts":
            tag_candidates.append(tok)
    tag_candidates.extend(("#твич", "#рек", "#tiktok"))

    seen_tags: set[str] = set()
    clean_tags: list[str] = []
    for tok in tag_candidates:
        t = tok.strip()
        if not t:
            continue
        if not t.startswith("#"):
            t = f"#{t}"
        tl = t.lower()
        if tl == "#shorts" or tl in seen_tags:
            continue
        seen_tags.add(tl)
        clean_tags.append(t)

    if auto_caption:
        # Убираем встроенные хэштеги (особенно #shorts) из заголовка Shorts, чтобы добавить чистый набор тегов TikTok
        head = re.sub(r"(?<!\S)#[\wа-яА-ЯёЁ]+", "", yt_title).strip()
        head = re.sub(r"\s+", " ", head).strip(" ,;:—-")
        tags_str = " ".join(clean_tags[:8])
        if head and tags_str:
            return f"{head} {tags_str}".strip()[:2200]
        return (head or tags_str)[:2200]

    manual_raw = re.sub(r"\s+", " ", (extra_hashtags or "").strip())
    if manual_raw:
        return manual_raw[:2200]
    return " ".join(clean_tags[:8])[:2200]


def should_delete_after_multi_upload(
    yt_ok: bool,
    tt_ok: bool,
    yt_delete_cfg: bool,
    tt_delete_cfg: bool,
    needs_retry: bool,
) -> bool:
    """Определяет, можно ли безопасно удалить локальный клип после публикации на YouTube и/или TikTok."""
    if needs_retry:
        return False
    return (yt_ok and yt_delete_cfg) or (tt_ok and tt_delete_cfg)


class TikTokUploader:
    """
    Загрузчик вертикальных клипов в TikTok через реальный Google Chrome / Edge (tiktok.com/tiktokstudio/upload):
    - Использует отдельный постоянный профиль `.tt_chrome_profile`, не мешая основному браузеру и YouTube-профилю.
    - При входе открывает чистый Chrome без флагов автоматизации (пользователь сам проходит 2FA/капчу при необходимости).
    - При фоновой публикации подключается по локальному CDP через Playwright, проверяет капчу,
      дожидается активации кнопки «Опубликовать» и строгого подтверждения публикации.
    """

    def __init__(self, base_dir: Path, tt_cfg: Optional[dict] = None):
        self.base_dir = Path(base_dir).resolve()
        self.cfg: dict = dict(DEFAULT_TIKTOK_CFG)
        if tt_cfg:
            self.cfg.update(tt_cfg)
        self.history_path = self.base_dir / "tiktok_uploads.json"
        self.profile_dir = self.base_dir / ".tt_chrome_profile"
        self._auth_meta_path = self.base_dir / ".tt_studio_session.json"
        self._api_lock = threading.Lock()
        self._history_lock = threading.Lock()

    def update_cfg(self, tt_cfg: Optional[dict]) -> None:
        merged = dict(DEFAULT_TIKTOK_CFG)
        if tt_cfg:
            merged.update(tt_cfg)
        self.cfg = merged

    @staticmethod
    def is_studio_available() -> tuple[bool, str]:
        return YouTubeShortsUploader.is_studio_available()

    def has_saved_profile(self) -> bool:
        return self.profile_dir.exists() and any(self.profile_dir.iterdir())

    def get_auth_info(self) -> dict:
        if not self.profile_dir.exists():
            return {"logged_in": False}
        if self._auth_meta_path.exists():
            try:
                data = json.loads(self._auth_meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "logged_in" in data:
                    return data
            except Exception:
                pass
        return {"logged_in": False}

    def is_logged_in_cached(self) -> bool:
        return self.profile_dir.exists() and bool(self.get_auth_info().get("logged_in"))

    def _save_auth_info(self, logged_in: bool, username: str = "") -> None:
        payload = {
            "logged_in": bool(logged_in),
            "username": (username or "").strip(),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            atomic_write_text(
                self._auth_meta_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # =================== ИСТОРИЯ ЗАГРУЗОК И ЛИМИТЫ ===================

    def _load_history(self) -> dict:
        with self._history_lock:
            if not self.history_path.exists():
                return {"uploads": {}}
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("uploads"), dict):
                    return data
            except Exception:
                pass
            return {"uploads": {}}

    def _save_history(self, data: dict) -> None:
        with self._history_lock:
            atomic_write_text(
                self.history_path,
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def get_all_uploads_history(self) -> dict:
        return self._load_history()

    def get_uploaded_record(self, filename: str) -> Optional[dict]:
        hist = self._load_history()
        return hist["uploads"].get(Path(filename).name)

    def _record_upload(self, video_path: Path, video_url: str, caption: str, visibility: str, auto: bool) -> None:
        hist = self._load_history()
        now_ts = time.time()
        hist["uploads"][video_path.name] = {
            "filename": video_path.name,
            "url": video_url,
            "caption": caption,
            "visibility": visibility,
            "auto": bool(auto),
            "timestamp": now_ts,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_history(hist)

    def get_today_upload_stats(self) -> tuple[int, float]:
        """Возвращает (кол-во заливок сегодня, timestamp последней заливки)."""
        hist = self._load_history()
        today = datetime.now().strftime("%Y-%m-%d")
        today_cnt = 0
        last_ts = 0.0
        for rec in hist["uploads"].values():
            if not isinstance(rec, dict):
                continue
            ts = float(rec.get("timestamp") or 0.0)
            if rec.get("date") == today:
                today_cnt += 1
            if ts > last_ts:
                last_ts = ts
        return today_cnt, last_ts

    def is_daily_limit_reached(self) -> tuple[bool, int, int]:
        """Возвращает (лимит_достигнут, залито_сегодня, макс_в_день)."""
        today_cnt, _ = self.get_today_upload_stats()
        max_per_day = max(1, int(self.cfg.get("max_per_day", 12)))
        return (today_cnt >= max_per_day), today_cnt, max_per_day

    def seconds_until_next_auto_upload(self) -> float:
        """Сколько секунд осталось ждать до следующей авто-заливки (0.0 = можно заливать сразу)."""
        min_interval_sec = max(0.0, float(self.cfg.get("min_interval_minutes", 0)) * 60.0)
        if min_interval_sec <= 0.0:
            return 0.0
        _, last_ts = self.get_today_upload_stats()
        if last_ts <= 0.0:
            return 0.0
        return max(0.0, min_interval_sec - (time.time() - last_ts))

    def check_auto_upload_eligibility(
        self,
        video_path: Path,
        viral_score: float,
        ignore_interval: bool = False,
        ignore_daily_limit: bool = False,
    ) -> tuple[bool, str]:
        """Проверяет, можно ли автоматически залить этот клип в TikTok."""
        if not bool(self.cfg.get("enabled", False)) or not bool(self.cfg.get("auto_upload", True)):
            return False, "авто-выкладка TikTok отключена"
        if not self.is_logged_in_cached():
            return False, "сначала войдите в TikTok Studio (Chrome) в Настройках"
        if self.get_uploaded_record(video_path.name) is not None:
            return False, "клип уже был загружен в TikTok ранее"

        min_viral = float(self.cfg.get("min_viral_score", 0))
        if min_viral > 0 and viral_score < min_viral:
            return False, f"индекс виральности {viral_score:.0f} ниже порога TikTok ({min_viral:.0f})"

        today_cnt, last_ts = self.get_today_upload_stats()
        max_per_day = max(1, int(self.cfg.get("max_per_day", 12)))
        if not ignore_daily_limit and today_cnt >= max_per_day:
            return False, f"достигнут дневной лимит TikTok ({today_cnt}/{max_per_day})"

        if not ignore_interval:
            min_interval_sec = max(0.0, float(self.cfg.get("min_interval_minutes", 0)) * 60.0)
            if min_interval_sec > 0.0 and last_ts > 0 and (time.time() - last_ts) < min_interval_sec:
                rem_min = max(1, int(round((min_interval_sec - (time.time() - last_ts)) / 60.0)))
                return False, f"пауза между публикациями TikTok (осталось ~{rem_min} мин)"

        return True, "ok"

    def delete_clip_and_siblings(self, video_path: Path, cleanup_all_other_clips: bool = False) -> int:
        video_path = Path(video_path).resolve()
        clips_dir = video_path.parent
        stem_name = video_path.name
        for prefix in ("с_баннером_", "без_баннера_", "клип_"):
            if stem_name.startswith(prefix):
                stem_name = stem_name[len(prefix) :]
                break

        targets: set[Path] = {video_path}
        if clips_dir.exists():
            targets.add(clips_dir / f"с_баннером_{stem_name}")
            targets.add(clips_dir / f"без_баннера_{stem_name}")
            targets.add(clips_dir / f"клип_{stem_name}")
            if cleanup_all_other_clips:
                for mp4 in clips_dir.glob("*.mp4"):
                    targets.add(mp4.resolve())

        thumbs_dir = self.base_dir / "buffer" / "_thumbs"
        deleted_cnt = 0
        for t_path in targets:
            for _attempt in range(4):
                try:
                    if t_path.exists():
                        t_path.unlink()
                        deleted_cnt += 1
                    break
                except OSError:
                    time.sleep(0.20)
            if thumbs_dir.exists():
                for th in thumbs_dir.glob(f"{t_path.name}_*.jpg"):
                    try:
                        th.unlink(missing_ok=True)
                    except OSError:
                        pass
        return deleted_cnt

    # =================== УПРАВЛЕНИЕ РЕАЛЬНЫМ CHROME + CDP ===================

    def _launch_chrome_plain(self, start_url: str) -> subprocess.Popen:
        """Открывает обычный Chrome/Edge без флагов отладки и автоматизации для надёжного входа в TikTok."""
        exe = YouTubeShortsUploader._find_browser_executable()
        if exe is None:
            raise RuntimeError("На ПК не найден Google Chrome или Microsoft Edge.")
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(exe),
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--lang=ru-RU",
            "--window-size=1220,860",
            start_url,
        ]
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _launch_chrome_cdp(self, headless_offscreen: bool, start_url: str) -> tuple[subprocess.Popen, int]:
        exe = YouTubeShortsUploader._find_browser_executable()
        if exe is None:
            raise RuntimeError("На ПК не найден Google Chrome или Microsoft Edge.")
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        port = YouTubeShortsUploader._pick_free_port()
        cmd = [
            str(exe),
            f"--user-data-dir={self.profile_dir}",
            f"--remote-debugging-port={port}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--lang=ru-RU",
        ]
        if headless_offscreen:
            cmd.extend(["--window-size=1280,900", "--window-position=-2400,80"])
        else:
            cmd.extend(["--window-size=1220,860"])
        cmd.append(start_url)

        popen_kwargs: dict = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if headless_offscreen and hasattr(subprocess, "STARTUPINFO"):
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 4  # SW_SHOWNOACTIVATE — окно за экраном, фокус у пользователя не крадёт
            popen_kwargs["startupinfo"] = si

        proc = subprocess.Popen(cmd, **popen_kwargs)
        return proc, port

    def _wait_cdp_ready(self, port: int, timeout_sec: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if YouTubeShortsUploader._cdp_get_json(port, "/json/version") is not None:
                return True
            time.sleep(0.25)
        return False

    def _graceful_close_chrome(
        self,
        proc: Optional[subprocess.Popen],
        port: Optional[int] = None,
        browser=None,
    ) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            if browser is not None:
                YouTubeShortsUploader._send_cdp_browser_close(browser)
            elif port is not None and YouTubeShortsUploader._cdp_get_json(port, "/json/version") is not None:
                try:
                    from playwright.sync_api import sync_playwright

                    with sync_playwright() as p:
                        tmp_b = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}", timeout=3000)
                        try:
                            YouTubeShortsUploader._send_cdp_browser_close(tmp_b)
                        finally:
                            try:
                                tmp_b.close()
                            except Exception:
                                pass
                except Exception:
                    pass
            try:
                proc.wait(timeout=8.0)
                return
            except subprocess.TimeoutExpired:
                pass
            if proc.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid)],
                        capture_output=True,
                        creationflags=WIN_NO_WINDOW,
                        timeout=5,
                    )
                    proc.wait(timeout=6.0)
                    return
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        creationflags=WIN_NO_WINDOW,
                        timeout=5,
                    )
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        except Exception:
            pass

    @staticmethod
    def _is_login_url(url: str) -> bool:
        low = (url or "").lower()
        return ("/login" in low) or ("/signup" in low) or ("accounts.tiktok" in low)

    @staticmethod
    def _is_studio_url(url: str) -> bool:
        low = (url or "").lower()
        if TikTokUploader._is_login_url(low):
            return False
        return (
            ("tiktok.com/tiktokstudio" in low)
            or ("tiktok.com/creator-center" in low)
            or ("studio.tiktok.com" in low)
            or ("tiktok.com/upload" in low)
        )

    @staticmethod
    def _has_tiktok_auth_cookies(ctx) -> bool:
        auth_names = {"sessionid", "sessionid_ss", "sid_tt", "uid_tt"}
        try:
            cookies = ctx.cookies(["https://www.tiktok.com"])
            return any(str(c.get("name") or "") in auth_names for c in cookies)
        except Exception:
            return False

    @staticmethod
    def _has_captcha(page) -> bool:
        """Обнаруживает видимую капчу / антибот-проверку TikTok (никогда не пытается её обходить)."""
        scopes = [page]
        try:
            for fr in page.frames:
                if fr is not page.main_frame:
                    scopes.append(fr)
        except Exception:
            pass

        for scope in scopes:
            for sel in _CAPTCHA_SELECTORS:
                try:
                    loc = scope.locator(sel).first
                    if loc.count() > 0 and loc.is_visible(timeout=200):
                        return True
                except Exception:
                    continue
        try:
            body_txt = (page.locator("body").inner_text(timeout=500) or "")[:4000]
            if _CAPTCHA_TEXT_RE.search(body_txt):
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def _extract_username_from_page(page) -> str:
        selectors = (
            'a[href*="/@"]',
            '[data-e2e="nav-profile"] a',
            '[data-e2e="user-handle"]',
            '[class*="unique-id"]',
        )
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    href = str(loc.get_attribute("href", timeout=500) or "")
                    m = re.search(r"/@([a-zA-Z0-9._-]{2,32})", href)
                    if m:
                        return f"@{m.group(1)}"
                    txt = (loc.inner_text(timeout=500) or "").strip()
                    if re.fullmatch(r"@?[a-zA-Z0-9._-]{2,32}", txt):
                        return txt if txt.startswith("@") else f"@{txt}"
            except Exception:
                continue
        return ""

    @staticmethod
    def _iter_scopes(page) -> list:
        scopes = [page]
        try:
            for fr in page.frames:
                if fr is not page.main_frame:
                    scopes.append(fr)
        except Exception:
            pass
        return scopes

    @staticmethod
    def _find_in_page_or_frames(page, selector: str):
        for scope in TikTokUploader._iter_scopes(page):
            try:
                loc = scope.locator(selector).first
                if loc.count() > 0:
                    return loc
            except Exception:
                continue
        return None

    # =================== ВХОД И ПРОВЕРКА СЕССИИ TIKTOK STUDIO ===================

    def authorize_studio_browser(
        self,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        """Открывает обычный Chrome (без CDP/флагов отладки) для входа в TikTok, затем проверяет сессию."""
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return False, why_env

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        with self._api_lock:
            proc: Optional[subprocess.Popen] = None
            try:
                # Сбрасываем старый неотризованный/помеченный профиль, чтобы вход начался начисто
                if not self.is_logged_in_cached() and self.profile_dir.exists():
                    shutil.rmtree(self.profile_dir, ignore_errors=True)

                log("🌐 Открываю обычный Google Chrome (без флагов отладки) для входа в TikTok...")
                proc = self._launch_chrome_plain(TIKTOK_LOGIN_URL)
                log(
                    "👤 Войдите в TikTok (лучше по QR-коду с телефона), убедитесь что вы вошли в аккаунт, "
                    "затем ЗАКРОЙТЕ окно Chrome (ожидание до 5 мин)..."
                )

                try:
                    proc.wait(timeout=300.0)
                except subprocess.TimeoutExpired:
                    self._graceful_close_chrome(proc)
                    return False, "Время ожидания входа истекло (5 мин)."

                time.sleep(1.0)
                log("🔍 Проверяю сохранённую сессию в TikTok Studio...")
                ok, msg = self._verify_session_locked()
                if ok:
                    return True, msg.replace("Сессия TikTok Studio активна", "TikTok Studio подключена")
                return (
                    False,
                    f"{msg} Если даже в обычном окне TikTok сбрасывает вход обратно на регистрацию — "
                    "попробуйте вход по QR-коду или проверьте VPN/регион.",
                )
            except Exception as exc:
                return False, f"Ошибка запуска браузера TikTok Studio: {exc!r}"
            finally:
                self._graceful_close_chrome(proc)

    def _verify_session_locked(self) -> tuple[bool, str]:
        """Внутренняя проверка сессии TikTok Studio (вызывается под self._api_lock)."""
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return False, why_env
        if not self.profile_dir.exists():
            self._save_auth_info(False)
            return False, "Профиль TikTok ещё не создан — нажмите «🔑 Войти в TikTok Studio (Chrome)»."

        proc: Optional[subprocess.Popen] = None
        port: Optional[int] = None
        try:
            proc, port = self._launch_chrome_cdp(headless_offscreen=True, start_url=TIKTOK_UPLOAD_URL)
            if not self._wait_cdp_ready(port, timeout_sec=15.0):
                return False, "Не удалось запустить фоновый Chrome для проверки сессии TikTok."

            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                try:
                    ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
                    deadline = time.monotonic() + 25.0
                    login_since: Optional[float] = None
                    while time.monotonic() < deadline:
                        cur_url = pg.url or ""
                        if self._has_captcha(pg):
                            return False, "TikTok запросил проверку капчи — откройте «🔑 Войти в TikTok Studio (Chrome)»."
                        if self._is_login_url(cur_url):
                            if login_since is None:
                                login_since = time.monotonic()
                            elif (time.monotonic() - login_since) >= 6.0:
                                self._save_auth_info(False)
                                return False, "Сессия TikTok Studio истекла — нажмите «🔑 Войти в TikTok Studio (Chrome)»."
                        else:
                            login_since = None
                            if self._is_studio_url(cur_url) and self._has_tiktok_auth_cookies(ctx):
                                pg.wait_for_timeout(1200)
                                username = self._extract_username_from_page(pg) or str(
                                    self.get_auth_info().get("username") or ""
                                )
                                self._save_auth_info(True, username=username)
                                user_part = f" ({username})" if username else ""
                                return True, f"Сессия TikTok Studio активна{user_part}"
                        time.sleep(0.5)
                    return False, "TikTok Studio не открылась за 25 сек — проверьте вход или интернет."
                finally:
                    YouTubeShortsUploader._send_cdp_browser_close(browser)
                    try:
                        browser.close()
                    except Exception:
                        pass
        except Exception as exc:
            return False, f"Ошибка проверки сессии TikTok: {exc!r}"
        finally:
            self._graceful_close_chrome(proc, port=port)

    def verify_session(self) -> tuple[bool, str]:
        """Проверяет сохранённую сессию Chrome на tiktok.com/tiktokstudio/upload в фоновом окне."""
        with self._api_lock:
            return self._verify_session_locked()

    # =================== ЗАГРУЗКА ВИДЕО ЧЕРЕЗ TIKTOK STUDIO (CHROME CDP) ===================

    def _set_privacy_option(self, page, vis_code: str) -> None:
        labels = _PRIVACY_OPTION_LABELS.get(vis_code, ())
        if not labels:
            return
        try:
            dropdown = self._find_in_page_or_frames(
                page,
                '[data-e2e="privacy-select"], div[class*="select-container"], button[role="combobox"]',
            )
            if dropdown is None or not dropdown.is_visible(timeout=800):
                return
            try:
                cur_txt = (dropdown.inner_text(timeout=500) or "").strip().lower()
                if any(lbl.lower() in cur_txt for lbl in labels):
                    return
            except Exception:
                pass
            dropdown.scroll_into_view_if_needed(timeout=2000)
            dropdown.click(force=True)
            page.wait_for_timeout(450)
            for lbl in labels:
                opt = self._find_in_page_or_frames(
                    page,
                    f'div[role="option"]:has-text("{lbl}"), div[id*="select-item"]:has-text("{lbl}"), li:has-text("{lbl}")',
                )
                if opt is not None and opt.is_visible(timeout=500):
                    opt.click(force=True)
                    page.wait_for_timeout(250)
                    return
            page.keyboard.press("Escape")
        except Exception:
            pass

    def _stage_ascii_upload_file(self, video_path: Path, channel: str = "") -> tuple[Path, Optional[Path]]:
        """Возвращает ASCII-безопасный путь для set_input_files (hardlink/копия в buffer/ при кириллице)."""
        if re.fullmatch(r"[A-Za-z0-9._-]+", video_path.name):
            return video_path, None

        buf_dir = self.base_dir / "buffer"
        buf_dir.mkdir(parents=True, exist_ok=True)
        safe_ch = re.sub(r"[^A-Za-z0-9_]+", "", (channel or "").strip()).strip("_")[:24] or "clip"
        tmp_path = buf_dir / f"tt_{safe_ch}_{int(time.time())}_{os.getpid()}.mp4"
        if tmp_path.exists():
            tmp_path = buf_dir / f"tt_{safe_ch}_{int(time.time() * 1000)}_{os.getpid()}.mp4"

        try:
            os.link(video_path, tmp_path)
        except OSError:
            shutil.copy2(video_path, tmp_path)
        return tmp_path, tmp_path

    def _dismiss_blocking_modals(self, page) -> bool:
        """Закрывает не-ошибочные модалки (например, автопроверку контента), не трогая ошибки загрузки и капчу."""
        dismissed_any = False
        for _ in range(3):
            dismissed_pass = False
            for scope in self._iter_scopes(page):
                try:
                    modals = scope.locator(_MODAL_SELECTORS)
                    m_count = modals.count()
                except Exception:
                    continue
                for i in range(m_count):
                    try:
                        modal = modals.nth(i)
                        if not modal.is_visible(timeout=200):
                            continue
                        raw_txt = (modal.inner_text(timeout=300) or "")
                        low_txt = raw_txt.lower()
                        if any(p in low_txt for p in _UPLOAD_ERROR_PHRASES):
                            continue
                        if _CAPTCHA_TEXT_RE.search(raw_txt):
                            continue
                        is_content_check = any(p in low_txt for p in _CONTENT_CHECK_MODAL_PHRASES)
                        has_dismiss_label = False
                        clicked = False
                        for lbl in _DISMISS_MODAL_BUTTON_LABELS:
                            try:
                                btns = modal.locator(f'button:has-text("{lbl}")')
                                b_count = btns.count()
                            except Exception:
                                continue
                            for j in range(b_count):
                                try:
                                    btn = btns.nth(j)
                                    if not btn.is_visible(timeout=200):
                                        continue
                                    has_dismiss_label = True
                                    try:
                                        btn.click(timeout=1500)
                                    except Exception:
                                        if not self._detect_upload_error(page):
                                            btn.click(force=True, timeout=1500)
                                        else:
                                            raise
                                    page.wait_for_timeout(250)
                                    dismissed_any = True
                                    dismissed_pass = True
                                    clicked = True
                                    break
                                except Exception:
                                    continue
                            if clicked:
                                break
                        if not clicked and is_content_check and not has_dismiss_label:
                            continue
                        if clicked:
                            break
                    except Exception:
                        continue
                if dismissed_pass:
                    break
            if not dismissed_pass:
                break
        return dismissed_any

    def _detect_upload_error(self, page) -> str:
        """Обнаруживает ошибку загрузки в alert, модалках («Не удалось загрузить») и статус-баре."""
        err_keywords = ("ошибка", "error", "failed", "не удалось", "превыш", "limit") + _UPLOAD_ERROR_PHRASES
        for scope in self._iter_scopes(page):
            try:
                errs = scope.locator('[data-e2e="upload-error"], .upload-error, div[role="alert"]')
                cnt = errs.count()
            except Exception:
                continue
            for i in range(cnt):
                try:
                    loc = errs.nth(i)
                    if not loc.is_visible(timeout=200):
                        continue
                    txt = re.sub(r"\s+", " ", (loc.inner_text(timeout=400) or "").strip())
                    if txt and any(k in txt.lower() for k in err_keywords):
                        return txt[:220]
                except Exception:
                    continue

        best_modal_err = ""
        for scope in self._iter_scopes(page):
            try:
                modals = scope.locator(_MODAL_SELECTORS)
                cnt = modals.count()
            except Exception:
                continue
            for i in range(cnt):
                try:
                    modal = modals.nth(i)
                    if not modal.is_visible(timeout=200):
                        continue
                    txt = re.sub(r"\s+", " ", (modal.inner_text(timeout=300) or "").strip())
                    if txt and any(p in txt.lower() for p in _UPLOAD_ERROR_PHRASES):
                        if not best_modal_err or len(txt) < len(best_modal_err):
                            best_modal_err = txt
                except Exception:
                    continue
        if best_modal_err:
            return best_modal_err[:220]

        for banner_txt in ("Ошибка загрузки", "Upload failed"):
            for scope in self._iter_scopes(page):
                try:
                    locs = scope.locator(f'text="{banner_txt}"')
                    cnt = locs.count()
                except Exception:
                    continue
                for i in range(cnt):
                    try:
                        loc = locs.nth(i)
                        if loc.is_visible(timeout=200):
                            txt = re.sub(r"\s+", " ", (loc.inner_text(timeout=300) or banner_txt).strip())
                            return (txt or banner_txt)[:220]
                    except Exception:
                        continue
        return ""

    def _retry_failed_upload(self, page) -> bool:
        """Нажимает «Повторить попытку» / «Retry» в модалке ошибки или шапке загрузки."""
        dialog_prefixes = (
            'div[role="dialog"] button:has-text("{lbl}")',
            '[class*="TUXModal"] button:has-text("{lbl}")',
            '[class*="Modal"] button:has-text("{lbl}")',
        )
        all_patterns = list(dialog_prefixes) + ['button:has-text("{lbl}")']
        for pat in all_patterns:
            for lbl in _RETRY_BUTTON_LABELS:
                sel = pat.format(lbl=lbl)
                for scope in self._iter_scopes(page):
                    try:
                        btns = scope.locator(sel)
                        cnt = btns.count()
                    except Exception:
                        continue
                    for i in range(cnt):
                        try:
                            btn = btns.nth(i)
                            if not btn.is_visible(timeout=250):
                                continue
                            try:
                                btn.click(timeout=2000)
                            except Exception:
                                btn.click(force=True, timeout=2000)
                            page.wait_for_timeout(500)
                            return True
                        except Exception:
                            continue
        return False

    def _fill_caption_box(self, page, cap_box, final_caption: str) -> bool:
        """Безопасно фокусирует Draft.js-поле описания и заменяет текст без глобального page Control+A."""
        if not final_caption:
            return True
        self._dismiss_blocking_modals(page)
        try:
            cap_box.scroll_into_view_if_needed(timeout=4000)
        except Exception:
            pass
        try:
            cap_box.click(timeout=2500)
        except Exception:
            self._dismiss_blocking_modals(page)
            try:
                cap_box.click(timeout=2500)
            except Exception:
                try:
                    cap_box.focus(timeout=1500)
                except Exception:
                    return False

        is_focused = False
        try:
            is_focused = bool(
                cap_box.evaluate("el => el === document.activeElement || el.contains(document.activeElement)")
            )
        except Exception:
            is_focused = False
        if not is_focused:
            try:
                cap_box.focus(timeout=1500)
                is_focused = bool(
                    cap_box.evaluate("el => el === document.activeElement || el.contains(document.activeElement)")
                )
            except Exception:
                is_focused = False
        if not is_focused:
            return False

        try:
            cap_box.press("Control+A")
            cap_box.press("Backspace")
            page.wait_for_timeout(120)
            try:
                leftover = (cap_box.inner_text(timeout=300) or "").strip()
            except Exception:
                leftover = ""
            if leftover:
                cap_box.press("Control+A")
                cap_box.press("Backspace")
                page.wait_for_timeout(120)
            page.keyboard.insert_text(final_caption)
            page.wait_for_timeout(250)
            cap_box.press("Escape")
            page.wait_for_timeout(200)
            return True
        except Exception:
            return False

    def _find_post_button(self, page):
        for sel in (
            'button[data-e2e="post_video_button"]',
            'button:has-text("Опубликовать")',
            'button:has-text("Post")',
        ):
            btn = self._find_in_page_or_frames(page, sel)
            if btn is not None:
                return btn
        return None

    def _detect_publish_confirmed(self, page) -> bool:
        cur_url = (page.url or "").lower()
        if any(p in cur_url for p in ("/tiktokstudio/content", "/creator-center/content", "/manage")):
            return True
        try:
            body_txt = (page.locator("body").inner_text(timeout=500) or "").lower()
            if any(phrase in body_txt for phrase in _SUCCESS_PHRASES):
                return True
        except Exception:
            pass
        return False

    def upload_video(
        self,
        video_path: Path,
        caption: Optional[str] = None,
        channel: str = "",
        moment_tag: str = "",
        transcript_text: str = "",
        visibility: Optional[str] = None,
        is_auto: bool = False,
        delete_local: Optional[bool] = None,
        log_cb: Optional[Callable[[str], None]] = None,
        game_name: str = "",
        ai_enhancer=None,
    ) -> TikTokUploadResult:
        """
        Публикует вертикальный клип в TikTok через реальный фоновый Chrome на tiktok.com/tiktokstudio/upload.
        Никогда не удаляет локальный файл при капче, таймауте или неподтверждённой публикации.
        """
        video_path = Path(video_path).resolve()
        if not video_path.exists():
            return TikTokUploadResult(ok=False, error=f"Файл не найден: {video_path}")
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return TikTokUploadResult(ok=False, error=why_env)

        if not self.is_logged_in_cached():
            return TikTokUploadResult(
                ok=False,
                needs_login=True,
                error="Сначала войдите в TikTok Studio (Chrome) на вкладке «⚙️ Настройки и ИИ».",
            )

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        ch_name = channel or parse_channel_from_filename(video_path.name)
        auto_cap = build_tiktok_caption(
            channel=ch_name,
            moment_tag=moment_tag,
            transcript_text=transcript_text,
            extra_hashtags=str(self.cfg.get("extra_hashtags", DEFAULT_TIKTOK_CFG["extra_hashtags"])),
            auto_caption=bool(self.cfg.get("auto_caption", DEFAULT_TIKTOK_CFG["auto_caption"])),
            game_name=game_name,
        )
        final_caption = (caption if caption is not None else auto_cap).strip()[:2200]
        if ai_enhancer is not None and caption is None:
            try:
                if ai_enhancer.is_configured():
                    ai_res = ai_enhancer.enhance_metadata(
                        channel=ch_name,
                        moment_tag=moment_tag,
                        transcript_text=transcript_text,
                        game_name=game_name,
                        fallback_yt_title="",
                        fallback_yt_desc="",
                        fallback_tt_caption=auto_cap,
                        fallback_comment="",
                    )
                    if ai_res.get("used_ai") and ai_res.get("tt_caption"):
                        final_caption = str(ai_res["tt_caption"]).strip()[:2200]
                        log("✨ Описание TikTok улучшено через ИИ.")
            except Exception:
                pass
        vis_code = str(visibility or self.cfg.get("visibility", "public")).strip().lower()
        if vis_code not in VALID_TIKTOK_VISIBILITIES:
            vis_code = "public"

        with self._api_lock:
            proc: Optional[subprocess.Popen] = None
            port: Optional[int] = None
            staged_tmp_path: Optional[Path] = None
            try:
                log(f"🎵 Загружаю в TikTok Studio: «{final_caption[:70]}» ({video_path.name})...")
                proc, port = self._launch_chrome_cdp(headless_offscreen=True, start_url=TIKTOK_UPLOAD_URL)
                if not self._wait_cdp_ready(port, timeout_sec=16.0):
                    return TikTokUploadResult(ok=False, error="Не удалось запустить фоновый Chrome для загрузки в TikTok.")

                from playwright.sync_api import sync_playwright

                with sync_playwright() as p:
                    browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                    try:
                        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                        page = ctx.pages[0] if ctx.pages else ctx.new_page()

                        def _save_err_shot(msg: str) -> None:
                            shot = save_debug_error_screenshot(page, self.base_dir, prefix="tt_err", error_msg=msg)
                            if shot is not None:
                                log(f"📸 Скриншот ошибки TikTok сохранён: {shot.name}")

                        # 1. Ждём input[type="file"], проверяя редирект на вход и капчу
                        file_deadline = time.monotonic() + 35.0
                        file_input = None
                        login_since: Optional[float] = None
                        while time.monotonic() < file_deadline:
                            if self._has_captcha(page):
                                err_m = "TikTok запросил проверку капчи — пройдите её вручную через «🔑 Войти в TikTok Studio (Chrome)». Файл сохранён."
                                _save_err_shot(err_m)
                                return TikTokUploadResult(
                                    ok=False,
                                    captcha_required=True,
                                    error=err_m,
                                )
                            cur_u = page.url or ""
                            if self._is_login_url(cur_u):
                                if login_since is None:
                                    login_since = time.monotonic()
                                elif (time.monotonic() - login_since) >= 6.0:
                                    self._save_auth_info(False)
                                    return TikTokUploadResult(
                                        ok=False,
                                        needs_login=True,
                                        error="Сессия TikTok Studio устарела — нажмите «🔑 Войти в TikTok Studio (Chrome)» заново.",
                                    )
                            else:
                                login_since = None
                                fi = self._find_in_page_or_frames(page, 'input[type="file"]')
                                if fi is not None:
                                    file_input = fi
                                    break
                            time.sleep(0.5)

                        if file_input is None:
                            err_m = "Не найдено поле загрузки файла в окне TikTok Studio."
                            _save_err_shot(err_m)
                            return TikTokUploadResult(ok=False, error=err_m)

                        upload_src_path, staged_tmp_path = self._stage_ascii_upload_file(video_path, ch_name)
                        file_input.set_input_files(str(upload_src_path))
                        log("📤 Файл передан в TikTok Studio, заполняю описание...")

                        # 2. Ждём редактор описания (Draft.js), закрывая не-ошибочные модалки
                        cap_sel = (
                            '.public-DraftEditor-content[contenteditable="true"], '
                            'div[contenteditable="true"][role="textbox"], '
                            '[data-e2e="caption-editor"] [contenteditable="true"]'
                        )
                        cap_deadline = time.monotonic() + 45.0
                        cap_box = None
                        while time.monotonic() < cap_deadline:
                            if self._has_captcha(page):
                                err_m = "TikTok запросил проверку капчи после выбора файла. Локальный клип сохранён."
                                _save_err_shot(err_m)
                                return TikTokUploadResult(
                                    ok=False,
                                    captcha_required=True,
                                    error=err_m,
                                )
                            if self._detect_upload_error(page):
                                break
                            self._dismiss_blocking_modals(page)
                            loc = self._find_in_page_or_frames(page, cap_sel)
                            if loc is not None:
                                try:
                                    if loc.is_visible(timeout=500):
                                        cap_box = loc
                                        break
                                except Exception:
                                    pass
                            time.sleep(0.5)

                        caption_filled = False
                        if cap_box is not None:
                            caption_filled = self._fill_caption_box(page, cap_box, final_caption)

                        # 3. Устанавливаем видимость (public / friends / private)
                        if vis_code in ("friends", "private"):
                            self._dismiss_blocking_modals(page)
                            self._set_privacy_option(page, vis_code)

                        # 4. Строго ждём завершения обработки видео и активности кнопки «Опубликовать»
                        upload_deadline = time.monotonic() + 240.0
                        upload_ready = False
                        post_btn = None
                        upload_retries = 0
                        max_upload_retries = 2
                        caption_needs_refill = not caption_filled
                        while time.monotonic() < upload_deadline:
                            if self._has_captcha(page):
                                err_m = "TikTok запросил проверку капчи во время загрузки. Локальный клип сохранён."
                                _save_err_shot(err_m)
                                return TikTokUploadResult(
                                    ok=False,
                                    captcha_required=True,
                                    error=err_m,
                                )
                            err_msg = self._detect_upload_error(page)
                            if err_msg:
                                if upload_retries < max_upload_retries and self._retry_failed_upload(page):
                                    upload_retries += 1
                                    caption_needs_refill = True
                                    log(
                                        f"🔄 TikTok вернул ошибку загрузки ({err_msg[:90]}), "
                                        f"пробую «Повторить попытку» ({upload_retries}/{max_upload_retries})..."
                                    )
                                    time.sleep(2.5)
                                    continue
                                err_m = (
                                    f"TikTok Studio: {err_msg[:180]} "
                                    f"(после {upload_retries} повтор.). Проверьте VPN/соединение — локальный клип сохранён."
                                )
                                _save_err_shot(err_m)
                                return TikTokUploadResult(ok=False, error=err_m)

                            self._dismiss_blocking_modals(page)

                            cand_btn = self._find_post_button(page)
                            if cand_btn is not None:
                                try:
                                    if cand_btn.is_visible(timeout=400):
                                        aria_dis = str(cand_btn.get_attribute("aria-disabled") or "").lower()
                                        has_dis = cand_btn.get_attribute("disabled")
                                        if aria_dis != "true" and has_dis is None and not self._detect_upload_error(page):
                                            post_btn = cand_btn
                                            upload_ready = True
                                            break
                                except Exception:
                                    pass
                            time.sleep(0.8)

                        if not upload_ready or post_btn is None:
                            err_m = "Таймаут загрузки видео в TikTok Studio — кнопка «Опубликовать» не стала активной."
                            _save_err_shot(err_m)
                            return TikTokUploadResult(ok=False, error=err_m)

                        self._dismiss_blocking_modals(page)
                        if final_caption:
                            cur_cap_box = self._find_in_page_or_frames(page, cap_sel)
                            if cur_cap_box is not None:
                                try:
                                    cur_cap_txt = (cur_cap_box.inner_text(timeout=300) or "").strip()
                                except Exception:
                                    cur_cap_txt = ""
                                cur_cap_low = cur_cap_txt.lower()
                                expected_probe = re.sub(r"\s+", " ", final_caption).strip()[:12].lower()
                                src_stem = upload_src_path.stem.lower()
                                raw_stem = video_path.stem.lower()
                                if (
                                    caption_needs_refill
                                    or (expected_probe and expected_probe not in cur_cap_low)
                                    or (src_stem and src_stem in cur_cap_low)
                                    or (raw_stem and raw_stem in cur_cap_low)
                                ):
                                    self._fill_caption_box(page, cur_cap_box, final_caption)

                        final_err = self._detect_upload_error(page)
                        if final_err:
                            err_m = f"TikTok Studio: {final_err[:180]}. Проверьте VPN/соединение — локальный клип сохранён."
                            _save_err_shot(err_m)
                            return TikTokUploadResult(ok=False, error=err_m)

                        post_btn.scroll_into_view_if_needed(timeout=4000)
                        try:
                            post_btn.click(timeout=4000)
                        except Exception:
                            self._dismiss_blocking_modals(page)
                            post_btn.click(force=True, timeout=4000)
                        page.wait_for_timeout(800)

                        # 5. Проверяем опциональную модалку подтверждения (например, «Post now» / «Продолжить»)
                        modal_deadline = time.monotonic() + 5.0
                        while time.monotonic() < modal_deadline:
                            if self._detect_publish_confirmed(page):
                                break
                            clicked_modal = False
                            for m_txt in _CONFIRM_MODAL_TEXTS:
                                m_btn = self._find_in_page_or_frames(
                                    page,
                                    f'div[role="dialog"] button:has-text("{m_txt}")',
                                )
                                if m_btn is not None:
                                    try:
                                        if m_btn.is_visible(timeout=200):
                                            m_btn.click(force=True)
                                            clicked_modal = True
                                            page.wait_for_timeout(600)
                                            break
                                    except Exception:
                                        pass
                            if clicked_modal:
                                break
                            time.sleep(0.5)

                        # 6. Строгое ожидание подтверждения публикации
                        confirm_deadline = time.monotonic() + 35.0
                        publish_confirmed = False
                        while time.monotonic() < confirm_deadline:
                            if self._has_captcha(page):
                                err_m = "TikTok запросил проверку капчи при публикации — локальный клип сохранён."
                                _save_err_shot(err_m)
                                return TikTokUploadResult(
                                    ok=False,
                                    captcha_required=True,
                                    error=err_m,
                                )
                            if self._detect_publish_confirmed(page):
                                publish_confirmed = True
                                break
                            time.sleep(0.6)

                        if not publish_confirmed:
                            err_m = "TikTok Studio не подтвердила публикацию видео — локальный файл сохранён."
                            _save_err_shot(err_m)
                            return TikTokUploadResult(ok=False, error=err_m)

                        profile_url = "https://www.tiktok.com/tiktokstudio/content"
                        uname = str(self.get_auth_info().get("username") or "").strip().lstrip("@")
                        if uname:
                            profile_url = f"https://www.tiktok.com/@{uname}"

                        self._record_upload(video_path, profile_url, final_caption, vis_code, auto=is_auto)

                        should_delete = (
                            bool(self.cfg.get("delete_after_upload", True))
                            if delete_local is None
                            else bool(delete_local)
                        )
                        deleted_local = False
                        if should_delete:
                            self.delete_clip_and_siblings(video_path, cleanup_all_other_clips=False)
                            deleted_local = not video_path.exists()

                        return TikTokUploadResult(
                            ok=True,
                            video_url=profile_url,
                            caption=final_caption,
                            actual_privacy=vis_code,
                            deleted_local=deleted_local,
                        )
                    except Exception as inner_exc:
                        try:
                            if "page" in locals() and page is not None:
                                shot = save_debug_error_screenshot(
                                    page,
                                    self.base_dir,
                                    prefix="tt_err",
                                    error_msg=repr(inner_exc),
                                )
                                if shot is not None:
                                    log(f"📸 Скриншот ошибки TikTok сохранён: {shot.name}")
                        except Exception:
                            pass
                        raise
                    finally:
                        YouTubeShortsUploader._send_cdp_browser_close(browser)
                        try:
                            browser.close()
                        except Exception:
                            pass
            except Exception as exc:
                return TikTokUploadResult(ok=False, error=f"Ошибка загрузки через TikTok Studio: {exc!r}")
            finally:
                if staged_tmp_path is not None:
                    try:
                        staged_tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._graceful_close_chrome(proc, port=port)
