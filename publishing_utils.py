import random
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

DEFAULT_SCHEDULE_CFG: dict = {
    "enabled": False,
    "start_hour": 11,
    "end_hour": 23,
    "jitter_min_minutes": 4,
    "jitter_max_minutes": 17,
}

_STOPWORDS = frozenset(
    {
        "это",
        "как",
        "что",
        "там",
        "тут",
        "вот",
        "просто",
        "типа",
        "еще",
        "ещё",
        "уже",
        "если",
        "или",
        "для",
        "при",
        "под",
        "над",
        "все",
        "всё",
        "его",
        "она",
        "они",
        "оно",
        "меня",
        "тебя",
        "него",
        "тебе",
        "мне",
        "так",
        "кто",
        "где",
        "когда",
        "чтобы",
        "потому",
        "очень",
        "даже",
        "нет",
        "был",
        "была",
        "были",
        "будет",
        "есть",
        "только",
        "сейчас",
        "потом",
        "надо",
        "можно",
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "you",
        "are",
        "was",
        "not",
        "but",
    }
)

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]{3,}", re.IGNORECASE)

_STALE_BUFFER_PATTERNS = (
    "render_*.mp4",
    "raw_*.mp4",
    "subs_*.ass",
    "concat_*.txt",
    "tt_*.mp4",
    "probe_*.ts",
    "*.tmp",
)

_SKIP_BUFFER_DIRS = frozenset({"_thumbs", "debug_errors"})


def _normalize_hour(val, fallback: int) -> int:
    try:
        h = int(val)
    except (TypeError, ValueError):
        return fallback
    return max(0, min(23, h))


def seconds_until_publish_window(
    schedule_cfg: Optional[dict],
    now_dt: Optional[datetime] = None,
) -> tuple[float, str]:
    """
    Проверяет, разрешена ли сейчас авто-публикация по прайм-тайм окну [start_hour, end_hour] (включительно).
    Поддерживает переход через полночь (например, 18..2).
    Возвращает (wait_seconds, label).
    """
    cfg = dict(DEFAULT_SCHEDULE_CFG)
    if isinstance(schedule_cfg, dict):
        cfg.update(schedule_cfg)
    if not bool(cfg.get("enabled", False)):
        return 0.0, ""

    start_h = _normalize_hour(cfg.get("start_hour", 11), 11)
    end_h = _normalize_hour(cfg.get("end_hour", 23), 23)
    now = now_dt or datetime.now()
    cur_h = now.hour

    if start_h <= end_h:
        in_window = start_h <= cur_h <= end_h
    else:
        in_window = cur_h >= start_h or cur_h <= end_h

    if in_window:
        return 0.0, ""

    target = now.replace(hour=start_h, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)

    wait_sec = max(1.0, (target - now).total_seconds())
    return wait_sec, f"до {start_h:02d}:00"


def compute_jitter_seconds(schedule_cfg: Optional[dict], interval_sec: float) -> float:
    """Возвращает случайный джиттер (в секундах) для интервала публикаций."""
    if interval_sec <= 0.0:
        return 0.0
    cfg = dict(DEFAULT_SCHEDULE_CFG)
    if isinstance(schedule_cfg, dict):
        cfg.update(schedule_cfg)
    try:
        j_min = float(cfg.get("jitter_min_minutes", 4))
    except (TypeError, ValueError):
        j_min = 4.0
    try:
        j_max = float(cfg.get("jitter_max_minutes", 17))
    except (TypeError, ValueError):
        j_max = 17.0
    j_min = max(0.0, min(60.0, j_min))
    j_max = max(j_min, min(60.0, j_max))
    if j_max <= 0.0:
        return 0.0
    return random.uniform(j_min * 60.0, j_max * 60.0)


def _extract_meaningful_tokens(text: str) -> set[str]:
    low = (text or "").lower().replace("ё", "е")
    return {
        tok
        for tok in _TOKEN_RE.findall(low)
        if tok not in _STOPWORDS and not tok.isdigit()
    }


def compute_transcript_similarity(text_a: str, text_b: str) -> float:
    """Оценивает похожесть двух транскриптов (0.0..1.0) по пересечению слов (Jaccard + containment)."""
    toks_a = _extract_meaningful_tokens(text_a)
    toks_b = _extract_meaningful_tokens(text_b)
    if not toks_a or not toks_b:
        return 0.0
    inter = toks_a & toks_b
    if not inter:
        return 0.0
    union = toks_a | toks_b
    jaccard = len(inter) / float(len(union))
    min_sz = min(len(toks_a), len(toks_b))
    score = jaccard
    if min_sz >= 5:
        containment = len(inter) / float(min_sz)
        score = max(jaccard, containment * 0.9)
    return round(min(1.0, score), 4)


def find_duplicate_clip_in_pool(
    candidate: dict,
    existing_jobs: list[dict],
    max_time_gap_sec: float = 240.0,
    similarity_threshold: float = 0.55,
) -> Optional[dict]:
    """
    Ищет дубликат того же момента в очереди: тот же канал, разница по времени <= max_time_gap_sec,
    оба транскрипта содержат >= 4 значимых слов и похожесть >= similarity_threshold.
    """
    cand_ch = str(candidate.get("channel") or "").strip().lower()
    cand_tr = str(candidate.get("transcript_text") or "")
    cand_toks = _extract_meaningful_tokens(cand_tr)
    if not cand_ch or len(cand_toks) < 4:
        return None
    try:
        cand_ts = float(candidate.get("created_ts", 0.0))
    except (TypeError, ValueError):
        cand_ts = 0.0

    best_match: Optional[dict] = None
    best_sim = 0.0
    for job in existing_jobs:
        if job is candidate:
            continue
        job_ch = str(job.get("channel") or "").strip().lower()
        if job_ch != cand_ch:
            continue
        try:
            job_ts = float(job.get("created_ts", 0.0))
        except (TypeError, ValueError):
            continue
        if abs(cand_ts - job_ts) > max_time_gap_sec:
            continue
        job_tr = str(job.get("transcript_text") or "")
        if len(_extract_meaningful_tokens(job_tr)) < 4:
            continue
        sim = compute_transcript_similarity(cand_tr, job_tr)
        if sim >= similarity_threshold and sim > best_sim:
            best_sim = sim
            best_match = job
    return best_match


def save_debug_error_screenshot(
    page,
    base_dir: Path,
    prefix: str,
    error_msg: str = "",
    max_keep: int = 10,
) -> Optional[Path]:
    """
    Сохраняет скриншот и краткий .txt-контекст ошибки браузерного загрузчика в buffer/debug_errors/.
    Автоматически чистит старые файлы, оставляя не более max_keep последних скриншотов.
    """
    if page is None:
        return None
    try:
        safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", (prefix or "err").strip()).strip("_") or "err"
        err_dir = Path(base_dir) / "buffer" / "debug_errors"
        err_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        ts_str = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        png_path = err_dir / f"{safe_prefix}_{ts_str}.png"
        txt_path = png_path.with_suffix(".txt")

        page.screenshot(path=str(png_path), full_page=False)

        try:
            cur_url = str(getattr(page, "url", "") or "")
        except Exception:
            cur_url = ""
        meta_body = (
            f"timestamp: {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"url: {cur_url}\n"
            f"error: {error_msg}\n"
        )
        try:
            txt_path.write_text(meta_body, encoding="utf-8")
        except Exception:
            pass

        if max_keep > 0:
            pngs = sorted(
                (p for p in err_dir.glob("*.png") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old_png in pngs[max_keep:]:
                try:
                    old_png.unlink(missing_ok=True)
                    old_png.with_suffix(".txt").unlink(missing_ok=True)
                except OSError:
                    pass
        return png_path
    except Exception:
        return None


def cleanup_stale_buffer_files(buffer_dir: Path, max_age_hours: float = 3.0) -> tuple[int, int]:
    """
    Удаляет зависшие временные файлы рендера/загрузки старше max_age_hours из buffer_dir
    и его непосредственных подпапок каналов. Никогда не трогает _top5_pool.json, _clip_meta.json,
    _thumbs/, debug_errors/ и живые seg_*.ts.
    """
    root = Path(buffer_dir)
    if not root.exists():
        return 0, 0

    cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
    scan_dirs: list[Path] = [root]
    try:
        for child in root.iterdir():
            if child.is_dir() and child.name not in _SKIP_BUFFER_DIRS:
                scan_dirs.append(child)
    except OSError:
        pass

    deleted_cnt = 0
    freed_bytes = 0
    for d in scan_dirs:
        for pat in _STALE_BUFFER_PATTERNS:
            try:
                matches = list(d.glob(pat))
            except OSError:
                continue
            for fp in matches:
                try:
                    if not fp.is_file():
                        continue
                    st = fp.stat()
                    if st.st_mtime < cutoff:
                        fp.unlink()
                        deleted_cnt += 1
                        freed_bytes += int(st.st_size)
                except OSError:
                    continue
    return deleted_cnt, freed_bytes


def get_disk_free_gb(path: Path) -> float:
    """Безопасно возвращает свободное место на диске в ГБ (или -1.0 при ошибке)."""
    target = Path(path)
    try:
        while not target.exists() and target.parent != target:
            target = target.parent
        usage = shutil.disk_usage(str(target))
        return round(usage.free / (1024.0**3), 2)
    except Exception:
        return -1.0


def _infer_channel_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    for prefix in ("с_баннером_", "без_баннера_", "клип_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    m = re.match(r"^([a-zA-Z0-9_]+)_\d{8}_\d{6}", stem)
    return m.group(1).lower() if m else ""


def _iter_history_records(history: dict) -> list[tuple[str, dict]]:
    if not isinstance(history, dict):
        return []
    if isinstance(history.get("uploads"), dict):
        return [(str(k), v) for k, v in history["uploads"].items() if isinstance(v, dict)]
    if isinstance(history.get("uploads"), list):
        out: list[tuple[str, dict]] = []
        for idx, rec in enumerate(history["uploads"]):
            if isinstance(rec, dict):
                fname = str(rec.get("filename") or rec.get("file") or f"item_{idx}")
                out.append((fname, rec))
        return out
    return [
        (str(k), v)
        for k, v in history.items()
        if isinstance(v, dict)
    ]


def _is_today_record(rec: dict, today_prefix: str) -> bool:
    for key in ("uploaded_at", "timestamp_str", "date"):
        val = str(rec.get(key) or "").strip()
        if val.startswith(today_prefix):
            return True
    ts_val = rec.get("ts")
    if ts_val is not None:
        try:
            dt = datetime.fromtimestamp(float(ts_val))
            return dt.strftime("%Y-%m-%d") == today_prefix
        except (TypeError, ValueError, OSError):
            pass
    return False


def _record_timestamp_label(rec: dict) -> str:
    for key in ("uploaded_at", "timestamp_str"):
        val = str(rec.get(key) or "").strip()
        if val:
            return val
    ts_val = rec.get("ts")
    if ts_val is not None:
        try:
            return datetime.fromtimestamp(float(ts_val)).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError):
            pass
    return ""


def build_channel_analytics(
    clips_dir: Path,
    channels: list[str],
    yt_history: dict,
    tt_history: dict,
    clip_meta: dict,
) -> dict:
    """Собирает статистику публикаций YouTube/TikTok и локальных клипов по каждому каналу."""
    today_prefix = datetime.now().strftime("%Y-%m-%d")
    meta_map = clip_meta if isinstance(clip_meta, dict) else {}

    rows: dict[str, dict] = {}

    def _ensure_row(ch_name: str) -> dict:
        key = (ch_name or "unknown").strip().lower() or "unknown"
        if key not in rows:
            rows[key] = {
                "channel": key,
                "yt_total": 0,
                "yt_today": 0,
                "tt_total": 0,
                "tt_today": 0,
                "clips_on_disk": 0,
                "last_upload_at": "",
            }
        return rows[key]

    for ch in channels or []:
        _ensure_row(str(ch))

    def _resolve_channel(filename: str, rec: dict) -> str:
        ch = str(rec.get("channel") or "").strip().lower()
        if ch:
            return ch
        m_rec = meta_map.get(Path(filename).name)
        if isinstance(m_rec, dict) and m_rec.get("channel"):
            return str(m_rec["channel"]).strip().lower()
        return _infer_channel_from_filename(filename) or "unknown"

    yt_total_all = 0
    yt_today_all = 0
    for fname, rec in _iter_history_records(yt_history):
        row = _ensure_row(_resolve_channel(fname, rec))
        row["yt_total"] += 1
        yt_total_all += 1
        if _is_today_record(rec, today_prefix):
            row["yt_today"] += 1
            yt_today_all += 1
        ts_lbl = _record_timestamp_label(rec)
        if ts_lbl and ts_lbl > row["last_upload_at"]:
            row["last_upload_at"] = ts_lbl

    tt_total_all = 0
    tt_today_all = 0
    for fname, rec in _iter_history_records(tt_history):
        row = _ensure_row(_resolve_channel(fname, rec))
        row["tt_total"] += 1
        tt_total_all += 1
        if _is_today_record(rec, today_prefix):
            row["tt_today"] += 1
            tt_today_all += 1
        ts_lbl = _record_timestamp_label(rec)
        if ts_lbl and ts_lbl > row["last_upload_at"]:
            row["last_upload_at"] = ts_lbl

    clips_on_disk_all = 0
    c_dir = Path(clips_dir)
    if c_dir.exists():
        try:
            for mp4 in c_dir.glob("*.mp4"):
                if not mp4.is_file():
                    continue
                clips_on_disk_all += 1
                m_rec = meta_map.get(mp4.name)
                ch = (
                    str(m_rec.get("channel") or "").strip().lower()
                    if isinstance(m_rec, dict)
                    else ""
                ) or _infer_channel_from_filename(mp4.name) or "unknown"
                _ensure_row(ch)["clips_on_disk"] += 1
        except OSError:
            pass

    sorted_rows = sorted(
        rows.values(),
        key=lambda r: (-(r["yt_total"] + r["tt_total"]), -r["clips_on_disk"], r["channel"]),
    )
    return {
        "channels": sorted_rows,
        "totals": {
            "yt_total": yt_total_all,
            "yt_today": yt_today_all,
            "tt_total": tt_total_all,
            "tt_today": tt_today_all,
            "clips_on_disk": clips_on_disk_all,
            "disk_free_gb": get_disk_free_gb(c_dir),
        },
    }
