import json
import os
import re
from pathlib import Path
from typing import Optional

import requests

from ffmpeg_utils import atomic_write_text
from subtitle_burner import _mask_profanity_for_subs

AI_SECRETS_FILENAME = ".ai_secrets.json"

DEFAULT_AI_METADATA_CFG: dict = {
    "enabled": False,
    "provider": "gemini",
    "api_key": "",
    "model": "gemini-3.5-flash-lite",
    "base_url": "",
    "timeout_seconds": 8.0,
}


def load_ai_secret_key(base_dir: Optional[Path] = None) -> str:
    """Читает локальный API-ключ ИИ из игнорируемого файла .ai_secrets.json."""
    root = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent
    sec_path = root / AI_SECRETS_FILENAME
    if not sec_path.exists():
        return ""
    try:
        data = json.loads(sec_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return str(data.get("api_key") or "").strip()
    except Exception:
        pass
    return ""


def save_ai_secret_key(api_key: str, base_dir: Optional[Path] = None) -> None:
    """Атомарно сохраняет локальный API-ключ ИИ в игнорируемый файл .ai_secrets.json."""
    root = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent
    sec_path = root / AI_SECRETS_FILENAME
    atomic_write_text(
        sec_path,
        json.dumps({"api_key": (api_key or "").strip()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

_PROFANITY_MASK_RE = re.compile(r"[а-яА-ЯёЁ]+")


def _mask_text_profanity(text: str) -> str:
    if not text:
        return ""
    return _PROFANITY_MASK_RE.sub(lambda m: _mask_profanity_for_subs(m.group(0)), text)


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_hashtags(text: str) -> list[str]:
    return re.findall(r"#[\wа-яА-ЯёЁ]+", text or "")


def _ensure_hashtags(text: str, required_tags: list[str], max_len: int) -> str:
    cur = (text or "").strip()
    low_existing = {t.lower() for t in _extract_hashtags(cur)}
    missing = []
    for tag in required_tags:
        clean = (tag or "").strip()
        if clean and clean.startswith("#") and clean.lower() not in low_existing:
            low_existing.add(clean.lower())
            missing.append(clean)
    if missing:
        suffix = " ".join(missing)
        combined = f"{cur}\n{suffix}" if cur else suffix
        if len(combined) <= max_len:
            cur = combined
        else:
            avail = max(0, max_len - len(suffix) - 1)
            cur = f"{cur[:avail].rstrip()} {suffix}".strip() if avail > 0 else suffix[:max_len]
    return cur[:max_len].strip()


class AIMetadataEnhancer:
    """
    Опционально улучшает заголовки YouTube Shorts, описания TikTok и первый комментарий
    через Gemini API или любой OpenAI-compatible endpoint (включая локальный Ollama).
    При любой ошибке/таймауте бесшумно возвращает эвристические fallback-значения.
    """

    def __init__(self, cfg: Optional[dict] = None, base_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent
        self.cfg: dict = dict(DEFAULT_AI_METADATA_CFG)
        self.update_cfg(cfg)

    def update_cfg(self, cfg: Optional[dict]) -> None:
        merged = dict(DEFAULT_AI_METADATA_CFG)
        if isinstance(cfg, dict):
            merged.update(cfg)
        self.cfg = merged

    def _provider(self) -> str:
        prov = str(self.cfg.get("provider") or "gemini").strip().lower()
        return prov if prov in ("gemini", "openai_compatible") else "gemini"

    def _resolve_api_key(self) -> str:
        cfg_key = str(self.cfg.get("api_key") or "").strip()
        if cfg_key:
            return cfg_key
        local_key = load_ai_secret_key(self.base_dir)
        if local_key:
            return local_key
        if self._provider() == "gemini":
            return os.environ.get("GEMINI_API_KEY", "").strip()
        return os.environ.get("OPENAI_API_KEY", "").strip()

    def is_configured(self) -> bool:
        if not bool(self.cfg.get("enabled", False)):
            return False
        prov = self._provider()
        if self._resolve_api_key():
            return True
        base_url = str(self.cfg.get("base_url") or "").strip()
        return prov == "openai_compatible" and bool(base_url)

    def _build_prompt(
        self,
        channel: str,
        moment_tag: str,
        transcript_text: str,
        game_name: str,
        fallback_yt_title: str,
        fallback_yt_desc: str,
        fallback_tt_caption: str,
        fallback_comment: str,
    ) -> str:
        return (
            "Ты редактор виральных клипов Twitch для YouTube Shorts и TikTok (русский язык).\n"
            "Сгенерируй живые, цепляющие, но честные метаданные БЕЗ мата (если нужно — маскируй звёздочкой) "
            "и БЕЗ выдуманных фактов.\n"
            "Верни СТРОГО JSON-объект с ключами:\n"
            '- "yt_title": заголовок YouTube Shorts (строго до 95 символов, с 1–2 хэштегами в конце)\n'
            '- "yt_desc": короткое описание + хэштеги YouTube Shorts (до 400 символов)\n'
            '- "tt_caption": описание + хэштеги TikTok (до 400 символов, без #shorts)\n'
            '- "first_comment": короткий вовлекающий вопрос для первого комментария (до 180 символов)\n\n'
            f"Стример: {channel}\n"
            f"Игра/категория: {game_name or 'не указана'}\n"
            f"Эмоция чата: {moment_tag or 'хайп'}\n"
            f"Транскрипт клипа: {transcript_text[:900]}\n"
            f"Базовый заголовок YT: {fallback_yt_title}\n"
            f"Базовое описание YT: {fallback_yt_desc}\n"
            f"Базовое описание TikTok: {fallback_tt_caption}\n"
            f"Базовый комментарий: {fallback_comment}\n"
        )

    def _call_gemini(self, prompt: str, api_key: str, model: str, timeout_sec: float) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        return str(parts[0].get("text") or "") if parts else ""

    def _call_openai_compatible(
        self,
        prompt: str,
        api_key: str,
        model: str,
        base_url: str,
        timeout_sec: float,
    ) -> str:
        root = (base_url or "https://api.openai.com/v1").rstrip("/")
        url = root if root.endswith("/chat/completions") else f"{root}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        return str(msg.get("content") or "")

    def enhance_metadata(
        self,
        channel: str,
        moment_tag: str,
        transcript_text: str,
        game_name: str,
        fallback_yt_title: str,
        fallback_yt_desc: str,
        fallback_tt_caption: str,
        fallback_comment: str,
    ) -> dict:
        fallback = {
            "yt_title": fallback_yt_title,
            "yt_desc": fallback_yt_desc,
            "tt_caption": fallback_tt_caption,
            "first_comment": fallback_comment,
            "used_ai": False,
        }
        if not self.is_configured():
            return fallback
        words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]{2,}", transcript_text or "")
        if len(words) < 2:
            return fallback

        prov = self._provider()
        api_key = self._resolve_api_key()
        model = str(self.cfg.get("model") or DEFAULT_AI_METADATA_CFG["model"]).strip() or "gemini-3.5-flash-lite"
        base_url = str(self.cfg.get("base_url") or "").strip()
        try:
            timeout_sec = max(2.0, min(30.0, float(self.cfg.get("timeout_seconds", 8.0))))
        except (TypeError, ValueError):
            timeout_sec = 8.0

        prompt = self._build_prompt(
            channel=channel,
            moment_tag=moment_tag,
            transcript_text=transcript_text,
            game_name=game_name,
            fallback_yt_title=fallback_yt_title,
            fallback_yt_desc=fallback_yt_desc,
            fallback_tt_caption=fallback_tt_caption,
            fallback_comment=fallback_comment,
        )

        try:
            if prov == "gemini":
                raw_text = self._call_gemini(prompt, api_key, model, timeout_sec)
            else:
                raw_text = self._call_openai_compatible(prompt, api_key, model, base_url, timeout_sec)

            parsed = json.loads(_strip_json_fences(raw_text))
            if not isinstance(parsed, dict):
                return fallback

            req_yt_tags = _extract_hashtags(fallback_yt_desc)[:4]
            req_tt_tags = [t for t in _extract_hashtags(fallback_tt_caption) if t.lower() != "#shorts"][:4]

            raw_yt_title = _mask_text_profanity(str(parsed.get("yt_title") or "").strip())
            yt_title = re.sub(r"\s+", " ", raw_yt_title)[:100].strip() or fallback_yt_title

            raw_yt_desc = _mask_text_profanity(str(parsed.get("yt_desc") or "").strip())
            yt_desc = _ensure_hashtags(raw_yt_desc or fallback_yt_desc, req_yt_tags, 4900)

            raw_tt_cap = _mask_text_profanity(str(parsed.get("tt_caption") or "").strip())
            raw_tt_cap = re.sub(r"(?i)#shorts\b", "", raw_tt_cap).strip()
            tt_caption = _ensure_hashtags(raw_tt_cap or fallback_tt_caption, req_tt_tags, 2200)

            raw_comment = _mask_text_profanity(str(parsed.get("first_comment") or "").strip())
            first_comment = re.sub(r"\s+", " ", raw_comment)[:300].strip() or fallback_comment

            return {
                "yt_title": yt_title,
                "yt_desc": yt_desc,
                "tt_caption": tt_caption,
                "first_comment": first_comment,
                "used_ai": True,
            }
        except Exception:
            return fallback
