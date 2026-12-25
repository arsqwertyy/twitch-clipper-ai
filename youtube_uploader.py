import json
import math
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ffmpeg_utils import WIN_NO_WINDOW, atomic_write_text
from publishing_utils import save_debug_error_screenshot


STREAMER_DISPLAY_NAMES: dict[str, tuple[str, list[str]]] = {
    "frametamer666": ("Фреймтамер", ["#фреймтамер", "#frametamer", "#frametamer666"]),
    "stintik": ("Стинт", ["#стинт", "#stintik", "#стинтик"]),
    "recrent": ("Рекрент", ["#рекрент", "#recrent"]),
    "sasavot": ("Сасавот", ["#сасавот", "#sasavot"]),
    "buster": ("Бустер", ["#бустер", "#buster"]),
    "evelone2004": ("Эвелон", ["#эвелон", "#evelone", "#evelone192"]),
    "gensyxa": ("Генсуха", ["#генсуха", "#gensyxa"]),
    "bratishkinoff": ("Братишкин", ["#братишкин", "#bratishkinoff"]),
    "ravshann": ("Равшан", ["#равшан", "#ravshann"]),
    "t2x2": ("T2x2", ["#т2х2", "#t2x2"]),
    "enzzai": ("Enzzai", ["#энзай", "#enzzai"]),
    "whylollycry": ("Лолли", ["#лолли", "#whylollycry"]),
    "korya_mc": ("Коря", ["#коря", "#korya_mc", "#korya"]),
    "zubarefff": ("Зубарев", ["#зубарев", "#zubarefff"]),
    "shadowkekw": ("Шадоукек", ["#шадоукек", "#shadowkekw"]),
    "mokrivskyi": ("Мокривский", ["#мокривский", "#mokrivskyi"]),
    "deepins02": ("Дипинс", ["#дипинс", "#deepins"]),
    "dangerlyoha": ("Лёха", ["#лёха", "#dangerlyoha"]),
    "danila_gorilla": ("Данила Горилла", ["#горилла", "#danilagorilla"]),
    "mazellovvv": ("Мазеллов", ["#мазеллов", "#mazellovvv"]),
    "jesusavgn": ("Хесус", ["#хесус", "#jesusavgn"]),
}

TAG_TO_HOOK: dict[str, tuple[str, str]] = {
    "смех": ("РАЗРЫВНОЙ МОМЕНТ", "😂"),
    "шок": ("ЧТО ПРОИЗОШЛО?!", "😱"),
    "разрыв": ("ПОЛНЫЙ РАЗРЫВ", "😱"),
    "хайп": ("ЛЕГЕНДАРНЫЙ МОМЕНТ", "🔥"),
    "клатч": ("БЕЗУМНЫЙ КЛАТЧ", "🔥"),
    "кринж": ("ЭТО ЧТО БЫЛО", "😬"),
    "фейл": ("ЭПИЧНЫЙ ФЕЙЛ", "😬"),
    "клип": ("ЧАТ ВЗОРВАЛСЯ", "✂️"),
}

VALID_VISIBILITIES = ("public", "unlisted", "private")

DEFAULT_YOUTUBE_CFG = {
    "enabled": True,
    "auto_upload": True,
    "visibility": "public",
    "min_viral_score": 0,
    "min_interval_minutes": 210,
    "max_per_day": 4,
    "top_pool_size": 5,
    "title_hashtags": "",
    "auto_title": True,
    "auto_comment": True,
    "extra_hashtags": "",
    "delete_after_upload": True,
}

SETUP_HELP_TEXT = (
    "Подключение авто-выкладки через реальный Google Chrome (YouTube Studio) — без ключей и квот:\n\n"
    "1. В разделе «Авто-выкладка в YouTube Shorts» нажмите «🔑 Войти в YouTube Studio (Chrome)».\n"
    "2. В открывшемся окне Chrome войдите в свой Google-аккаунт и откройте свой YouTube-канал\n"
    "   (например, «TWITCH CLIPS» на странице studio.youtube.com).\n"
    "3. Подождите 3–4 секунды на главной странице Творческой студии — программа сама запомнит\n"
    "   канал и сохранит сессию в локальный профиль браузера (больше логиниться не придётся).\n\n"
    "Публикация идёт напрямую через живой браузер YouTube Studio: 0 ИИ-токенов и 0 штрафов\n"
    "за программную загрузку — ролики выходят точно так же, как при ручной выкладке."
)


@dataclass
class UploadResult:
    ok: bool
    video_url: str = ""
    video_id: str = ""
    title: str = ""
    actual_privacy: str = ""
    first_comment: str = ""
    warning: str = ""
    error: str = ""
    needs_login: bool = False
    skipped_reason: str = ""
    deleted_local: bool = False


_HARD_SHADOWBAN_AUDIO_RE = re.compile(
    r"\b(?:сперм\w*|минет\w*|оргазм\w*|порн\w*|дроч\w*|педофил\w*|изнасил\w*|суицид\w*|свастик\w*|гитлер\w*|ниггер\w*)\b",
    re.IGNORECASE,
)

_CHAT_BAIT_RE = re.compile(
    r"(?:"
    r"\b(?:напишите|пишите|ставьте|плюс(?:ик|ы)?|минус(?:ы)?|голосу(?:ем|йте)|спамьте)\s+(?:в\s+чат\w*|плюс|балл\w*)\b|"
    r"\b(?:плюс(?:ик|ы)?|минус(?:ы)?|единичк\w*|двоечк\w*|цифр\w+\s+\d)\s+в\s+чат\w*\b|"
    r"\bчат\s*,?\s*(?:напишите|пишите|ставьте|плюс(?:ик|ы)?|голосуем)\b|"
    r"\bкто\s+(?:согласен|за\s+это|тоже\s+так)\s*,?\s*(?:напишите|пишите|ставьте|плюс)\b|"
    r"\b(?:участв\w+\s+в\s+розыгрыш\w*|условия\s+розыгрыш\w*|итоги\s+розыгрыш\w*|подытожим\s+розыгрыш|разыграем)\b|"
    r"\bспасибо\s+(?:большое\s+|огромное\s+)?за\s+(?:сабк\w*|сапк\w*|подписк\w*|прайм|подарочн\w+|подарок|рейд|марафон)\b|"
    r"\bо\s+спасибо\s+большое\b|\bспасибо\s+(?:большое\s+|огромное\s+)?за\s+(?:донат\w*|сто\s+руб\w*|косар\w*|пятихат\w*)\b|"
    r"\b(?:слышите\s+звук|звука\s+не\s+было|донат\s+не\s+слышали|как\s+меня\s+слышно|слышно\s+лучше|звук\s+в\s+игре|качество\s+стрима)\b|"
    r"\b(?:с\s+добрым\s+(?:бобрым\s+)?утром|доброе\s+утро\s+чат|кому\s+рейд\s+даем|миксеру\s+рейд|спасибо\s+большое\s+что\s+пришли)\b|"
    r"\b(?:у\s+меня\s+сегодня\s+день\s+рождения|поздравь\s+пожалуйста|поздравляю\s+тебя\s+с\s+днем\s+рождения)\b|"
    r"\b(?:мобильная\s+ролевая\s+игра|построить\s+свою\s+жизнь\s+с\s+нуля|йота\s+для\s+патриота|по\s+промокоду)\b|"
    r"\b(?:от\s+магнит\w*|стирайте[^.!?]{0,25}подарк\w*|подарк\w*[^.!?]{0,20}получайте|букмекер\w*|фрибет\w*|промокод\w*|ссылк\w*\s+в\s+описан\w*|переходи\w*\s+по\s+ссылк\w*|телеграм\s+канал\w*|подписыва\w*\s+на\s+(?:тг|телеграм|канал)|спонсор\s+(?:стрима|выпуска|ролика)|рекламн\w*\s+интеграц\w*)\b|"
    r"\b(?:бланк\s+ответ\w*|в\s+бланк\s+ответов|запишем\s+ответ|решим\s+задач\w*|егэ\s+по\s+математик\w*)\b"
    r")",
    re.IGNORECASE,
)

_CUTSCENE_GARBAGE_RE = re.compile(
    r"\b(?:твички|твикки|бизнес-тракторе|брофи|донатуфон\w*|донатафон\w*|ты\s+наиболее)\b",
    re.IGNORECASE,
)

_WEAK_GENERIC_QUOTES_RE = re.compile(
    r"^(?:"
    r"что\s+это\s+было|"
    r"или\s+доиграть\s+миссию|"
    r"может\s+просто\s+сядем.*|"
    r"управляемость\s+на\s+асфальте.*|"
    r"у\s+нас\s+что\s*,?\s*осталось.*|"
    r"с\s+добрым\s+.*утром|"
    r"два\s*\.\s*получается.*|"
    r"так\s*,?\s*что\s+ты\s+говорила|"
    r"хорошо\s*,?\s*возьми\s*,?\s*пошли"
    r")[!?.…]*$",
    re.IGNORECASE,
)

_DANGLING_TAIL_WORDS = {
    "в", "на", "с", "со", "к", "ко", "по", "о", "об", "у", "из", "от", "до",
    "за", "под", "над", "при", "про", "и", "а", "но", "или", "что", "как", "ли", "бы", "же", "не", "ни",
}

_SHORT_ALLOWED_TAILS = {"не", "да", "ну", "то", "же", "он", "мы", "вы", "ты", "я", "ок", "гг", "хз"}

_HIGH_EMOTION_MARKERS = (
    "жесть", "капец", "треш", "дичь", "не верю", "офигеть", "нифига", "серьезн", "серьёзн",
    "прикинь", "представляете", "помогите", "бежим", "стой", "куда ты", "вы видели", "что за",
    "да ну", "обосрался", "испугался", "орнул", "ржу", "угар", "сумасшедш", "безумн", "легенд",
)


_MATH_LECTURE_WORDS = frozenset({
    "плюс", "минус", "равно", "равняется", "получается", "рублей", "рубля",
    "процент", "процента", "процентов", "ноль", "тысяч", "тысячи", "ответ",
    "бланк", "уравнение",
})


def evaluate_transcript_hype(transcript_text: str, words_cnt: int = 0) -> tuple[float, str, bool]:
    """
    Глубокая ИИ-оценка смысла, живости и юмора речи стримера (Faster-Whisper) для выбора «👑 Короля часа»:
    - Возвращает (бонус_или_штраф_баллов [-55..+42], краткое_пояснение, это_мусорный_момент).
    """
    txt = re.sub(r"\s+", " ", (transcript_text or "").strip())
    if _HARD_SHADOWBAN_AUDIO_RE.search(txt):
        return -50.0, "⚠️ 18+ / бан-слова для алгоритма Shorts (-50)", True

    raw_words = txt.split()
    tokens = [re.sub(r"[^\wа-яА-ЯёЁ]+", "", w.lower()) for w in raw_words]
    tokens = [w for w in tokens if w]
    eff_words = max(int(words_cnt or 0), len(tokens))

    latin_tokens = [w for w in tokens if re.fullmatch(r"[a-z]+", w) and len(w) >= 2]
    if (len(tokens) >= 6 and (len(latin_tokens) / max(1, len(tokens))) >= 0.24) or _CUTSCENE_GARBAGE_RE.search(txt):
        return -55.0, "⚠️ катсцена игры без речи стримера (-55)", True

    if _CHAT_BAIT_RE.search(txt):
        return -50.0, "⚠️ опрос / реклама / проверка звука (-50)", True

    greet_cnt = sum(1 for w in tokens if w.startswith(("привет", "прет", "даров", "здаров", "ку")))
    if len(tokens) >= 6 and (greet_cnt / len(tokens)) >= 0.25:
        return -45.0, "⚠️ приветствие в начале стрима (-45)", True

    low = txt.lower()
    emo_hits = sum(1 for m in _HIGH_EMOTION_MARKERS if m in low)
    swear_intensity = len(_TITLE_SWEAR_RE.findall(low))
    exclam_cnt = txt.count("!") + txt.count("?")

    math_hits = sum(1 for w in tokens if w.isdigit() or w in _MATH_LECTURE_WORDS)
    if len(tokens) >= 12 and (math_hits / len(tokens)) >= 0.35 and emo_hits == 0 and swear_intensity == 0:
        return -40.0, "⚠️ скучный подсчёт / урок (-40)", True

    meaningful = [w for w in tokens if len(w) >= 3 and w not in _BORING_WORDS and not _LAUGH_ONLY_RE.match(w)]
    unique_meaningful = set(meaningful)

    if eff_words < 6 or len(meaningful) < 4 or len(unique_meaningful) < 3:
        return -28.0, "⚠️ почти нет речи (-28)", True
    if eff_words < 11 and emo_hits == 0 and exclam_cnt == 0 and swear_intensity == 0:
        return -18.0, "сухой короткий коллаут (-18)", False
    if eff_words < 12 or len(meaningful) < 7:
        return -10.0, "мало речи (-10)", False

    bonus = 0.0
    notes: list[str] = []

    if 20 <= eff_words <= 95 and len(unique_meaningful) >= 14:
        bonus += 12.0
        notes.append("богатая речь")
    elif 14 <= eff_words <= 105 and len(unique_meaningful) >= 9:
        bonus += 7.0
        notes.append("живая речь")

    quote = _extract_catchy_quote(txt, max_len=46)
    if quote:
        bonus += 9.0
        notes.append("панчлайн")

    story_hits = sum(1 for r in _INTERESTING_TITLE_ROOTS if r in low)
    if story_hits >= 3:
        bonus += 10.0
        notes.append("сильный сюжет")
    elif story_hits >= 1:
        bonus += 5.5
        notes.append("сюжет")

    if emo_hits >= 2 or (emo_hits >= 1 and exclam_cnt >= 2) or (swear_intensity >= 2 and exclam_cnt >= 1):
        bonus += 10.0
        notes.append("эмоции/юмор")
    elif emo_hits >= 1 or exclam_cnt >= 1 or swear_intensity >= 1:
        bonus += 4.5
        notes.append("эмоции")

    if (
        tokens
        and txt.endswith(("!", "?", "."))
        and (exclam_cnt >= 2 or len(re.findall(r"[.!?]+", txt)) >= 3)
        and tokens[-1] not in _DANGLING_TAIL_WORDS
    ):
        bonus += 4.0
        notes.append("цельная подача")

    bonus = round(min(42.0, bonus), 1)
    summary = ", ".join(notes) if notes else "обычная речь"
    sign = "+" if bonus >= 0 else ""
    return bonus, f"{summary} ({sign}{bonus:.0f})", False


def compute_clip_hype_rank(
    peak_score: float,
    z_score: float,
    viral_score: float,
    transcript_text: str = "",
    words_cnt: int = 0,
    surge_ratio: float = 0.0,
    reaction_ratio: float = 0.0,
    audio_z: float = 0.0,
    sustained_windows: int = 1,
    clip_call_users: int = 0,
) -> float:
    """Единый рейтинг хайпа клипа (нормирован по относительной силе взрыва канала)."""
    z_clamped = max(0.0, float(z_score))
    eff_z = min(9.0, min(z_clamped, 6.0) + max(0.0, z_clamped - 6.0) * 0.30)
    p_sc = max(0.0, float(peak_score))
    surge_bonus = min(26.0, math.log1p(max(0.0, float(surge_ratio) - 1.0)) * 16.0) if surge_ratio > 1.0 else 0.0
    react_bonus = max(0.0, min(1.0, float(reaction_ratio))) * 22.0
    audio_bonus = min(14.0, max(0.0, float(audio_z) - 1.5) * 4.5)
    sustained_bonus = min(12.0, max(0, int(sustained_windows) - 1) * 6.0)
    clip_call_bonus = min(12.0, max(0, int(clip_call_users)) * 3.0)
    chat_rank = (
        max(0.0, float(viral_score)) * 0.90
        + eff_z * 8.0
        + math.log1p(p_sc) * 6.5
        + surge_bonus
        + react_bonus
        + audio_bonus
        + sustained_bonus
        + clip_call_bonus
    )
    speech_delta, _reason, _is_bait = evaluate_transcript_hype(transcript_text, words_cnt=words_cnt)
    return round(max(1.0, chat_rank + speech_delta), 1)


def select_diverse_top_pool(
    candidates: list[dict],
    max_pool: int,
    max_per_channel: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Отбирает ТОП-N клипов по рейтингу, ограничивая доминирование одного канала (не более max_per_channel слотов, с добором из резерва)."""
    ordered = sorted(
        candidates,
        key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
        reverse=True,
    )
    if max_pool < 4 or max_per_channel <= 0:
        return ordered[:max_pool], ordered[max_pool:]

    kept: list[dict] = []
    overflow: list[dict] = []
    per_ch: dict[str, int] = {}
    for job in ordered:
        ch = str(job.get("channel") or "").lower()
        if len(kept) < max_pool and per_ch.get(ch, 0) < max_per_channel:
            kept.append(job)
            per_ch[ch] = per_ch.get(ch, 0) + 1
        else:
            overflow.append(job)

    dropped: list[dict] = []
    if len(kept) < max_pool:
        need = max_pool - len(kept)
        kept.extend(overflow[:need])
        dropped = overflow[need:]
    else:
        dropped = overflow

    kept.sort(
        key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
        reverse=True,
    )
    return kept, dropped


def parse_channel_from_filename(filename: str) -> str:
    """Извлекает логин стримера из имени файла клипа (с_баннером_frametamer666_2026...mp4)."""
    stem = Path(filename).stem
    for prefix in ("с_баннером_", "без_баннера_", "клип_", "test_"):
        if stem.lower().startswith(prefix):
            stem = stem[len(prefix) :]
    if stem.lower().startswith("test_"):
        stem = stem[5:]
    m = re.match(r"^([a-zA-Z0-9_]+?)_\d{8}_\d{6}", stem)
    if m:
        return m.group(1).lower()
    parts = stem.split("_")
    return parts[0].lower() if parts else "twitch"


_TITLE_SWEAR_RE = re.compile(
    r"(?:[а-яА-ЯёЁa-zA-Z]*\*+[а-яА-ЯёЁa-zA-Z]*|\b(?:ёбаный|ебаный)\s+в\s+рот\b|\b(?:ёб|еб)\s+твою\s+мать\b|"
    r"\b(?:бля\w*|пизд\w*|еба\w*|ёба\w*|ебл\w*|ёбл\w*|хуй\w*|хуя\w*|хуе\w*|хуё\w*|наху\w*|поху\w*|обхуя\w*|"
    r"сук\w*|сучк\w*|ахуе\w*|охуе\w*|ниху\w*|долбо\w*|уеб\w*|уёб\w*|пидор\w*|пидр\w*|"
    r"залуп\w*|шлюх\w*|гандон\w*|мудак\w*|ебуч\w*|заеб\w*|заёб\w*|выёб\w*|выеб\w*|"
    r"поеб\w*|поёб\w*|проеб\w*|проёб\w*|доеб\w*|доёб\w*|разъеб\w*|разъёб\w*|вые+бон\w*|вое+бон\w*|"
    r"ху[еий]сос\w*|говн\w*|дерьм\w*|"
    r"член\w*|сперм\w*|секс\w*|сиськ\w*|сисек\w*|трах\w*|сосём\w*|сосат\w*|минет\w*|"
    r"стояк\w*|дроч\w*|порн\w*|оргазм\w*|трусик\w*|стриптиз\w*|письк\w*|жоп\w*)\b)",
    re.IGNORECASE,
)

_TITLE_NSFW_BLOCK_RE = re.compile(
    r"\b(?:член\w*|сперм\w*|секс\w*|сиськ\w*|сисек\w*|трах\w*|сосём\w*|сосат\w*|минет\w*|"
    r"стояк\w*|дроч\w*|порн\w*|оргазм\w*|трусик\w*|стриптиз\w*|письк\w*|шлюх\w*|пидор\w*|"
    r"твар\w*|мраз\w*|ублюд\w*|шалав\w*|ху[еий]сос\w*|даун\w*|дебил\w*)\b",
    re.IGNORECASE,
)

_LEADING_FILLERS = {
    "ну", "короче", "типа", "вот", "блин", "да", "а", "и", "но", "эй",
    "алло", "ага", "угу", "слушай", "слушайте", "погоди", "ладно", "так", "хотя",
}

_BORING_WORDS = {
    "да", "нет", "ну", "вот", "типа", "короче", "блин", "ладно", "ага", "угу",
    "ой", "ай", "эй", "ээ", "мм", "че", "чё", "а", "и", "но", "в", "на", "с",
    "это", "тут", "там", "просто", "вообще", "реально", "короч", "привет", "пока",
}

_LAUGH_ONLY_RE = re.compile(r"^(?:[ахпхвкх]{3,}|ха+|аха+|пха+|лол|кек|ору+)[!?.…]*$", re.IGNORECASE)

_INTERESTING_TITLE_ROOTS = (
    "сломал", "выпал", "убил", "упал", "попал", "выиграл", "проиграл", "слил",
    "задонат", "донат", "испугал", "скример", "шок", "жесть", "легенд", "имба",
    "капец", "треш", "дичь", "не верю", "серьезн", "серьёзн", "видели", "посмотр",
    "как так", "что это", "откуда", "зачем", "почему", "разнес", "разнёс", "снёс",
    "снес", "забанил", "кикнул", "взорвал", "машин", "полиц", "клатч", "хэдшот",
    "миллион", "тысяч", "девушк", "мама", "папа", "друг", "тайна", "секрет",
)

_GARBLED_PARTICLES_RE = re.compile(
    r"\b(?:почему|когда|откуда|куда)\s+(?:ли|бы)\b|"
    r"(?:\b(?:ли|бы|же|все|всё|опять|тут|там|ну|вот)\b\s*){3,}",
    re.IGNORECASE,
)


def _clean_phrase_for_title(raw: str) -> tuple[str, int]:
    """Очищает фразу для заголовка YouTube: убирает нецензурные слова и вводные междометия."""
    swear_hits = _TITLE_SWEAR_RE.findall(raw)
    swear_count = len(swear_hits)
    cleaned = _TITLE_SWEAR_RE.sub(" ", raw) if swear_count > 0 else raw
    cleaned = re.sub(r"\s+([,!?.;:])", r"\1", cleaned)
    cleaned = re.sub(r"[,;:]+\s*([!?.…])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:—\-])\s*([,;:—\-])+", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:—-\"'«»()")

    tokens = cleaned.split()
    while len(tokens) > 2:
        first_norm = re.sub(r"[^\wа-яА-ЯёЁ]+", "", tokens[0].lower())
        if first_norm in _LEADING_FILLERS:
            tokens.pop(0)
        else:
            break
    cleaned = " ".join(tokens).strip(" ,;:—-\"'«»()")
    return cleaned, swear_count


def _trim_on_word_boundary(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    words = text.split()
    out: list[str] = []
    for w in words:
        cand = (" ".join(out + [w])).strip()
        if len(cand) > max_len - 1:
            break
        out.append(w)
    while len(out) > 2:
        last_norm = re.sub(r"[^\wа-яА-ЯёЁ]+", "", out[-1].lower())
        if last_norm in _DANGLING_TAIL_WORDS:
            out.pop()
        else:
            break
    if not out:
        return text[: max(1, max_len - 1)].rstrip(" .,!?:;-") + "…"
    res = " ".join(out).rstrip(" ,;:—-")
    if not res.endswith(("!", "?", ".", "…")):
        res += "…"
    return res


def _extract_catchy_quote(transcript_text: str, max_len: int = 46) -> str:
    """
    Выбирает из расшифровки Whisper цельную, живую и понятную фразу без мата и оборванных обрубков.
    """
    txt = re.sub(r"\s+", " ", (transcript_text or "").strip())
    if len(txt) < 8:
        return ""
    txt = re.sub(r"([а-яё])\s+([А-ЯЁ][а-яё]{3,})", r"\1. \2", txt)

    raw_chunks = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", txt) if s.strip()]
    candidates: list[str] = list(raw_chunks)
    if len(raw_chunks) <= 2 and len(txt) > max_len:
        for ch in raw_chunks:
            sub_parts = [p.strip() for p in re.split(r",\s+", ch) if len(p.strip()) >= 10]
            if len(sub_parts) >= 2:
                candidates.extend(sub_parts)

    best = ""
    best_sc = -1e9

    for raw_s in candidates:
        if _TITLE_NSFW_BLOCK_RE.search(raw_s) or _CHAT_BAIT_RE.search(raw_s):
            continue
        s_clean, swear_count = _clean_phrase_for_title(raw_s)
        if not s_clean or len(s_clean) < 10 or swear_count >= 2:
            continue
        if _GARBLED_PARTICLES_RE.search(s_clean):
            continue

        words = s_clean.split()
        if len(words) < 2:
            continue

        meaningful = [re.sub(r"[^\wа-яА-ЯёЁ]+", "", w.lower()) for w in words]
        meaningful = [w for w in meaningful if len(w) >= 3 and w not in _BORING_WORDS and not _LAUGH_ONLY_RE.match(w)]
        if len(meaningful) < 2:
            continue

        if len(s_clean) > max_len:
            if len(words) > 10:
                continue
            s_final = _trim_on_word_boundary(s_clean, max_len)
        else:
            s_final = s_clean

        if len(s_final) < 11 or len(s_final) > max_len:
            continue
        if _WEAK_GENERIC_QUOTES_RE.match(s_final.strip()):
            continue

        final_words = s_final.split()
        last_tok = re.sub(r"[^\wа-яА-ЯёЁ]+", "", final_words[-1].lower())
        if len(last_tok) <= 2 and last_tok not in _SHORT_ALLOWED_TAILS:
            continue
        if last_tok in _DANGLING_TAIL_WORDS:
            continue

        if any(re.fullmatch(r"[a-zA-Z]{3,}", w) for w in final_words):
            continue

        low = s_final.lower()
        sc = 2.0
        sc += 1.2 if swear_count == 0 else 0.8
        if "!" in s_final:
            sc += 2.4
        if "?" in s_final and len(meaningful) >= 3:
            sc += 1.8
        if 18 <= len(s_final) <= min(42, max_len):
            sc += 1.5
        if len(meaningful) >= 3:
            sc += 1.2
        if any(r in low for r in _INTERESTING_TITLE_ROOTS):
            sc += 2.6
        if any(m in low for m in _HIGH_EMOTION_MARKERS):
            sc += 2.2

        if sc > best_sc:
            best_sc = sc
            best = s_final

    if best and best_sc >= 5.4:
        if best.endswith(".") and not best.endswith("..."):
            best = best[:-1].rstrip()
        return best[0].upper() + best[1:]
    return ""


def _detect_topic_fallback(disp_name: str, moment_tag: str, transcript_text: str) -> tuple[str, str]:
    """Подбирает разнообразный тематический заголовок по смыслу речи и типу реакции."""
    low = (transcript_text or "").lower()
    tag_low = (moment_tag or "").lower()

    topic_rules: list[tuple[tuple[str, ...], list[str], str]] = [
        (
            ("донат", "рублей", "тысяч", "миллион", "косар", "сабк", "подписк"),
            ["в шоке от такого доната", "не поверил донату на стриме", "офигел от дикого доната"],
            "😱",
        ),
        (
            ("скример", "страшн", "испугал", "боюсь", "призрак", "монстр", "хоррор"),
            ["жёстко испугался на стриме", "поймал скример в прямом эфире", "чуть не упал со стула"],
            "😱",
        ),
        (
            ("тачк", "машин", "дрифт", "полиц", "мент", "разбил", "влетел", "авари", "гта", "gta"),
            ["устроил полный хаос на дороге", "выдал безумный момент на скорости", "врезался так, что все в шоке"],
            "🔥",
        ),
        (
            ("убил", "хэдшот", "клатч", "катк", "снайп", "гранат", "выстрел", "урон", "килл", "попал", "раунд"),
            ["выдал нереальный момент в катке", "развалил в самый нужный момент", "затащил безумный клатч"],
            "🔥",
        ),
        (
            ("слил", "упал", "сдох", "сломал", "проиграл", "вылетел", "забанил", "кринж", "позор"),
            ["словил легендарный фейл", "не ожидал такого провала", "словил жесткий фейл на стриме"],
            "😬",
        ),
    ]

    variants: Optional[list[str]] = None
    emoji = "🔥"

    for roots, phrases, em in topic_rules:
        if any(r in low for r in roots):
            variants, emoji = phrases, em
            break

    if variants is None:
        if "смех" in tag_low or any(r in low for r in ("ахах", "хаха", "угар", "смешн", "ржу")):
            variants = [
                "порвался со смеху на стриме",
                "не выдержал и взорвался смехом",
                "до слёз рассмешил весь чат",
            ]
            emoji = "😂"
        elif "шок" in tag_low or "разрыв" in tag_low:
            variants = [
                "в полном шоке от происходящего",
                "не поверил своим глазам на стриме",
                "увидел такое, что дар речи пропал",
            ]
            emoji = "😱"
        elif "кринж" in tag_low or "фейл" in tag_low:
            variants = [
                "словил лютый фейл на стриме",
                "попал в максимально неловкий момент",
                "просто в шоке с этого кринжа",
            ]
            emoji = "😬"
        elif "клип" in tag_low:
            variants = [
                "взорвал весь чат этим моментом",
                "выдал момент, который точно в клипы",
                "подарил лучший момент стрима",
            ]
            emoji = "✂️"
        else:
            variants = [
                "выдал легендарный момент со стрима",
                "устроил момент, который нельзя пропустить",
                "выдал поворот, которого никто не ждал",
            ]
            emoji = "🔥"

    seed = abs(hash((disp_name, low[:80], moment_tag, int(time.time() // 30))))
    chosen = variants[seed % len(variants)]
    return f"{disp_name} {chosen}", emoji


_GAME_TOPIC_RULES: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"(?<![а-яёa-z0-9])(?:кс2?|cs2|csgo|каэс|авп|awp|дигл\w*|калаш\w*|мираж\w*|инферно|даст2|плент\w*|эйс\w*)(?![а-яёa-z0-9])", re.I), ["#cs2", "#кс2"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:дот[ауеы]|dota2?|рошан\w*|аегис\w*|бкб|пудж\w*|инвокер\w*|мидер\w*|керри|саппорт\w*|фарм\w*|ганг\w*|руна)(?![а-яёa-z0-9])", re.I), ["#dota2", "#дота2"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:гта|gta|маджестик\w*|пейнт[-\s]?спре\w*|пэнт[-\s]?спре\w*|пейндтспле\w*|люси[яю]|гтарп|капт\w*|гетто|тачк\w*)(?![а-яёa-z0-9])", re.I), ["#gta", "#гта"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:майнкрафт\w*|minecraft|крипер\w*|алмаз\w*|незер\w*|эндер\w*|верстак\w*)(?![а-яёa-z0-9])", re.I), ["#minecraft", "#майнкрафт"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:валорант\w*|valorant|спайк\w*|вандал\w*|джетт|рейна)(?![а-яёa-z0-9])", re.I), ["#valorant", "#валорант"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:пабг\w*|пубг\w*|pubg)(?![а-яёa-z0-9])", re.I), ["#pubg", "#пабг"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:тарков\w*|tarkov)(?![а-яёa-z0-9])", re.I), ["#tarkov", "#тарков"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:фортнайт\w*|fortnite)(?![а-яёa-z0-9])", re.I), ["#fortnite", "#фортнайт"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:варзон\w*|warzone)(?![а-яёa-z0-9])", re.I), ["#warzone"]),
    (re.compile(r"(?<![а-яёa-z0-9])(?:скример\w*|хоррор\w*|монстр\w*|призрак\w*|испугал\w*|страшн\w*)(?![а-яёa-z0-9])", re.I), ["#хоррор", "#скример"]),
]

_EMOTION_TOPIC_RULES: list[tuple[tuple[str, ...], re.Pattern, list[str]]] = [
    (("фейл", "кринж"), re.compile(r"(?<![а-яёa-z0-9])(?:фейл\w*|кринж\w*|слил\w*|сломал\w*|проиграл\w*|упал\w*|пролил\w*|разбил\w*)(?![а-яёa-z0-9])", re.I), ["#фейл", "#кринж"]),
    (("смех",), re.compile(r"(?<![а-яёa-z0-9])(?:ахах\w*|хаха\w*|рж[уё]\w*|угар\w*|сме[еёю]\w*|смешн\w*|прикол\w*|мем\w*)(?![а-яёa-z0-9])", re.I), ["#смех", "#приколы"]),
    (("шок", "разрыв"), re.compile(r"(?<![а-яёa-z0-9])(?:шок\w*|разрыв\w*|сгорел\w*|бомбит|петард\w*|взрыв\w*)(?![а-яёa-z0-9])", re.I), ["#шок", "#реакция"]),
    (("клатч", "хайп"), re.compile(r"(?<![а-яёa-z0-9])(?:клатч\w*|убил\w*|хэдшот\w*|снайп\w*|попал\w*)(?![а-яёa-z0-9])", re.I), ["#клатч", "#хайлайт"]),
]


_TWITCH_GAME_HASHTAGS: list[tuple[str, list[str]]] = [
    ("counter-strike 2", ["#cs2", "#кс2"]),
    ("counter-strike", ["#cs2", "#кс2"]),
    ("dota 2", ["#dota2", "#дота2"]),
    ("grand theft auto v", ["#gta5", "#гта5"]),
    ("grand theft auto", ["#gta", "#гта"]),
    ("just chatting", ["#общение", "#irl"]),
    ("escape from tarkov", ["#tarkov", "#тарков"]),
    ("league of legends", ["#leagueoflegends", "#лол"]),
    ("world of warcraft", ["#wow", "#варкрафт"]),
    ("apex legends", ["#apexlegends", "#апекс"]),
    ("lethal company", ["#lethalcompany", "#хоррор"]),
    ("call of duty: warzone", ["#warzone", "#варзон"]),
    ("call of duty", ["#cod", "#колда"]),
    ("phasmophobia", ["#phasmophobia", "#хоррор"]),
    ("valorant", ["#valorant", "#валорант"]),
    ("minecraft", ["#minecraft", "#майнкрафт"]),
    ("fortnite", ["#fortnite", "#фортнайт"]),
    ("pubg", ["#pubg", "#пабг"]),
    ("deadlock", ["#deadlock", "#дедлок"]),
    ("jackbox", ["#jackbox", "#джекбокс"]),
    ("warzone", ["#warzone", "#варзон"]),
    ("rust", ["#rust", "#раст"]),
    ("r.e.p.o", ["#repo", "#хоррор"]),
    ("irl", ["#irl", "#ирл"]),
]


def game_name_to_hashtags(game_name: str) -> list[str]:
    """Преобразует категорию/игру Twitch в список аккуратных хэштегов."""
    raw = (game_name or "").strip()
    if not raw:
        return []
    low = raw.lower()
    for key, tags in _TWITCH_GAME_HASHTAGS:
        if key in low:
            return list(tags)
    slug = re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9]+", "", raw).lower()
    if 2 <= len(slug) <= 24:
        return [f"#{slug}"]
    return []


def _detect_video_topic_hashtags(
    moment_tag: str = "",
    transcript_text: str = "",
    game_name: str = "",
) -> list[str]:
    """Подбирает хэштеги строго под содержание конкретного клипа (игра Twitch / тема / эмоция)."""
    low = (transcript_text or "").lower()
    tag_low = (moment_tag or "").lower()
    out: list[str] = []
    seen: set[str] = set()

    def _add_all(tags: list[str]) -> None:
        for t in tags:
            tl = t.lower()
            if tl not in seen:
                seen.add(tl)
                out.append(t)

    if game_name:
        _add_all(game_name_to_hashtags(game_name))

    if low:
        for pat, tags in _GAME_TOPIC_RULES:
            if pat.search(low):
                _add_all(tags)

    for tag_keys, pat, tags in _EMOTION_TOPIC_RULES:
        if any(k in tag_low for k in tag_keys) or (low and pat.search(low)):
            _add_all(tags)

    return out if out else ["#момент", "#нарезка"]


def _build_streamer_search_hashtags(
    ch_tags: list[str],
    extra_hashtags: str = "",
    moment_tag: str = "",
    transcript_text: str = "",
    game_name: str = "",
) -> str:
    """
    Формирует релевантные хэштеги конкретного видео для описания Shorts
    (до 2 тегов стримера + до 2 тегов темы/игры клипа + #твич #shorts; опционально extra_hashtags).
    """
    auto_tags: list[str] = []
    seen: set[str] = set()

    def _push(tok: str) -> bool:
        clean_t = (tok or "").strip()
        tl = clean_t.lower()
        if clean_t and tl not in seen:
            seen.add(tl)
            auto_tags.append(clean_t)
            return True
        return False

    ch_cnt = 0
    for t in ch_tags:
        if _push(t):
            ch_cnt += 1
        if ch_cnt >= 2:
            break

    top_cnt = 0
    for t in _detect_video_topic_hashtags(moment_tag, transcript_text, game_name=game_name):
        if _push(t):
            top_cnt += 1
        if top_cnt >= 2:
            break

    for base_t in ("#твич", "#shorts"):
        if len(auto_tags) >= 6:
            break
        _push(base_t)

    manual = re.sub(r"\s+", " ", (extra_hashtags or "").strip())
    if not manual:
        return " ".join(auto_tags[:6])

    m_seen: set[str] = set()
    merged: list[str] = []
    for tok in manual.split() + auto_tags:
        tl = tok.lower()
        if tl not in m_seen:
            m_seen.add(tl)
            merged.append(tok)
    return " ".join(merged)


def build_shorts_metadata(
    channel: str,
    moment_tag: str = "",
    transcript_text: str = "",
    extra_hashtags: str = "",
    title_hashtags: str = "",
    auto_title: bool = True,
    game_name: str = "",
) -> tuple[str, str]:
    """
    Генерирует заголовок (<=100 символов) с релевантными тегами клипа и компактное описание
    с хэштегами строго по теме видео и стримеру (без обязательных шаблонных тегов).
    """
    req_tags = re.sub(r"\s+", " ", (title_hashtags or "").strip())

    ch_low = (channel or "twitch").strip().lower()
    if ch_low in STREAMER_DISPLAY_NAMES:
        disp_name, ch_tags = STREAMER_DISPLAY_NAMES[ch_low]
    else:
        disp_name = ch_low.capitalize()
        ch_tags = [f"#{ch_low}"] if re.fullmatch(r"[a-zA-Z0-9_]+", ch_low) else []

    topic_tags = _detect_video_topic_hashtags(moment_tag, transcript_text, game_name=game_name)
    description = _build_streamer_search_hashtags(
        ch_tags,
        extra_hashtags=extra_hashtags,
        moment_tag=moment_tag,
        transcript_text=transcript_text,
        game_name=game_name,
    )

    if req_tags:
        suffix = req_tags
    else:
        t_tags: list[str] = []
        for cand in ([ch_tags[0]] if ch_tags else []) + (topic_tags[:1] if topic_tags else []):
            cl = cand.strip().lower()
            if cl and cl not in [x.lower() for x in t_tags]:
                t_tags.append(cand.strip())
        suffix = " ".join(t_tags)

    if not auto_title:
        if req_tags:
            return req_tags[:100], description
        fallback_line, fb_emoji = _detect_topic_fallback(disp_name, moment_tag, transcript_text)
        base_fb = f"{fallback_line} {fb_emoji}"
        if suffix:
            avail = max(14, 100 - len(suffix) - 1)
            return f"{_trim_on_word_boundary(base_fb, avail)} {suffix}".strip()[:100], description
        return _trim_on_word_boundary(base_fb, 100), description

    emoji = "🔥"
    tag_low = (moment_tag or "").lower()
    for key, (_lbl, em) in TAG_TO_HOOK.items():
        if key in tag_low:
            emoji = em
            break

    max_prefix = max(14, 99 - len(suffix) - 1) if suffix else 100

    quote_budget = max(14, max_prefix - len(disp_name) - 4)
    quote = _extract_catchy_quote(transcript_text, max_len=quote_budget)
    if quote:
        prefix = f"{disp_name}: {quote} {emoji}"
    else:
        fallback_line, fb_emoji = _detect_topic_fallback(disp_name, moment_tag, transcript_text)
        prefix = f"{fallback_line} {fb_emoji}"

    if len(prefix) > max_prefix:
        prefix = _trim_on_word_boundary(prefix, max_prefix)

    if suffix:
        title = f"{prefix} {suffix}".strip()
        if len(title) > 100:
            avail = max(1, 100 - len(suffix) - 1)
            title = f"{_trim_on_word_boundary(prefix, avail)} {suffix}".strip()[:100]
    else:
        title = prefix.strip()[:100]

    return title, description


def build_shorts_first_comment(
    channel: str,
    moment_tag: str = "",
    transcript_text: str = "",
    game_name: str = "",
) -> str:
    """Генерирует живой первый комментарий автора под загруженный YouTube Short."""
    ch_low = (channel or "twitch").strip().lower()
    disp_name = STREAMER_DISPLAY_NAMES[ch_low][0] if ch_low in STREAMER_DISPLAY_NAMES else ch_low.capitalize()
    quote = _extract_catchy_quote(transcript_text, max_len=52)
    low = (transcript_text or "").lower()
    tag_low = (moment_tag or "").lower()
    g_clean = (game_name or "").strip()
    game_tail = f" ({g_clean})" if g_clean and g_clean.lower() not in ("just chatting", "irl") else ""

    if quote:
        if any(r in low for r in ("убил", "клатч", "хэдшот", "катк", "снайп", "раунд", "попал")):
            return f"«{quote}» 🔥 На сколько из 10 оцените этот момент со стрима ({disp_name}){game_tail}? Пишите в комменты 👇"
        if "смех" in tag_low or any(r in low for r in ("ахах", "хаха", "ржу", "угар")):
            return f"«{quote}» 😂 Кто тоже орнул на этом моменте ({disp_name}){game_tail}? Пишите в комменты 👇"
        if "шок" in tag_low or "разрыв" in tag_low or any(r in low for r in ("скример", "донат", "шок", "испугал")):
            return f"«{quote}» 😱 Как вам такая реакция на стриме ({disp_name}){game_tail}? Что думаете? 👇"
        if "фейл" in tag_low or "кринж" in tag_low or any(r in low for r in ("слил", "упал", "сломал", "проиграл")):
            return f"«{quote}» 😬 Это главный фейл эфира или бывало жёстче? Пишите в комменты 👇"
        return f"«{quote}» 🔥 Как вам этот момент со стрима ({disp_name}){game_tail}? Чьи нарезки делать чаще — пишите 👇"

    templates = [
        f"Как вам этот момент со стрима ({disp_name}){game_tail}? 🔥 Оцените от 1 до 10 в комментах 👇",
        f"{disp_name} снова выдал эмоции на стриме{game_tail} 😂 Как вам момент? Пишите своё мнение 👇",
        "Кого из стримеров смотрите чаще всего? Пишите в комменты, чьи моменты нарезать ещё! 👇🔥",
    ]
    seed = abs(hash((disp_name, low[:60], moment_tag, int(time.time() // 30))))
    return templates[seed % len(templates)]


def _extract_studio_tags(title: str, description: str, channel: str) -> list[str]:
    """Извлекает теги без '#' для поля тегов в YouTube Studio."""
    found = re.findall(r"#([\wа-яА-ЯёЁ]+)", f"{title} {description}")
    if "shorts" not in [t.lower() for t in found]:
        found.append("shorts")
    ch_low = (channel or "").strip().lower()
    if ch_low and ch_low != "twitch" and ch_low not in [t.lower() for t in found]:
        found.append(ch_low)
    seen: set[str] = set()
    out: list[str] = []
    for t in found:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            out.append(t)
    return out[:12]


class YouTubeShortsUploader:
    """
    Загрузчик вертикальных клипов в YouTube Shorts через реальный браузер Google Chrome (studio.youtube.com):
    - Использует отдельный постоянный профиль `.yt_chrome_profile`, не мешая основному браузеру.
    - При входе запускает чистый chrome.exe без флагов автоматизации.
    - При фоновой авто-публикации подключается по локальному CDP через Playwright,
      загружает видео как обычный человек в YouTube Studio и закрывает окно.
    """

    def __init__(self, base_dir: Path, yt_cfg: Optional[dict] = None):
        self.base_dir = Path(base_dir).resolve()
        self.cfg: dict = dict(DEFAULT_YOUTUBE_CFG)
        if yt_cfg:
            self.cfg.update(yt_cfg)
        self.history_path = self.base_dir / "youtube_uploads.json"
        self.profile_dir = self.base_dir / ".yt_chrome_profile"
        self._auth_meta_path = self.base_dir / ".yt_studio_session.json"
        self._clip_meta_path = self.base_dir / "buffer" / "_clip_meta.json"
        self._api_lock = threading.Lock()
        self._history_lock = threading.Lock()

    def save_clip_meta(
        self,
        filename: str,
        channel: str,
        moment_tag: str,
        transcript_text: str,
        is_manual: bool = False,
        game_name: str = "",
    ) -> None:
        """Сохраняет краткие метаданные клипа (эмоция + текст Whisper + игра Twitch) для умного заголовка."""
        with self._history_lock:
            data: dict = {}
            if self._clip_meta_path.exists():
                try:
                    loaded = json.loads(self._clip_meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}
            data[Path(filename).name] = {
                "channel": channel,
                "moment_tag": moment_tag,
                "transcript": (transcript_text or "")[:1200],
                "game_name": (game_name or "")[:120],
                "is_manual": bool(is_manual),
                "ts": time.time(),
            }
            if len(data) > 200:
                items = sorted(data.items(), key=lambda kv: float((kv[1] or {}).get("ts", 0.0)), reverse=True)[:150]
                data = dict(items)
            try:
                atomic_write_text(
                    self._clip_meta_path,
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def delete_clip_and_siblings(self, video_path: Path, cleanup_all_other_clips: bool = False) -> int:
        """
        Полностью удаляет с ПК видеофайл, превью из buffer/_thumbs/
        и при cleanup_all_other_clips=True — остальные .mp4 в папке клипов.
        """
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

    def get_all_clip_meta(self) -> dict:
        with self._history_lock:
            if not self._clip_meta_path.exists():
                return {}
            try:
                loaded = json.loads(self._clip_meta_path.read_text(encoding="utf-8"))
                return loaded if isinstance(loaded, dict) else {}
            except Exception:
                return {}

    def get_all_uploads_history(self) -> dict:
        return self._load_history()

    def get_clip_meta(self, filename: str) -> dict:
        with self._history_lock:
            if not self._clip_meta_path.exists():
                return {}
            try:
                loaded = json.loads(self._clip_meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    rec = loaded.get(Path(filename).name)
                    if isinstance(rec, dict):
                        return rec
            except Exception:
                pass
            return {}

    def update_cfg(self, yt_cfg: Optional[dict]) -> None:
        merged = dict(DEFAULT_YOUTUBE_CFG)
        if yt_cfg:
            merged.update(yt_cfg)
        self.cfg = merged

    @staticmethod
    def _find_browser_executable() -> Optional[Path]:
        """Ищет установленный на ПК Google Chrome (с резервом на Microsoft Edge)."""
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe" if local_app else None,
            Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        ]
        for cand in candidates:
            if cand is not None and cand.exists() and cand.is_file():
                return cand
        return None

    @staticmethod
    def is_studio_available() -> tuple[bool, str]:
        if YouTubeShortsUploader._find_browser_executable() is None:
            return False, "На ПК не найден Google Chrome или Microsoft Edge."
        try:
            import playwright.sync_api  # noqa: F401
        except Exception:
            return False, "Не установлен пакет playwright в виртуальном окружении .venv."
        return True, "ok"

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

    def _save_auth_info(self, logged_in: bool, channel_id: str = "", channel_name: str = "") -> None:
        payload = {
            "logged_in": bool(logged_in),
            "channel_id": channel_id,
            "channel_name": channel_name,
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

    def get_uploaded_record(self, filename: str) -> Optional[dict]:
        hist = self._load_history()
        return hist["uploads"].get(Path(filename).name)

    def _record_upload(self, video_path: Path, video_url: str, title: str, visibility: str, auto: bool) -> None:
        hist = self._load_history()
        now_ts = time.time()
        hist["uploads"][video_path.name] = {
            "filename": video_path.name,
            "url": video_url,
            "title": title,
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
        max_per_day = max(1, int(self.cfg.get("max_per_day", 4)))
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
        """Проверяет, можно ли автоматически залить этот клип (по фильтрам и дневному лимиту)."""
        if not bool(self.cfg.get("enabled", False)) or not bool(self.cfg.get("auto_upload", True)):
            return False, "авто-выкладка отключена"
        if not self.is_logged_in_cached():
            return False, "сначала войдите в YouTube Studio (Chrome) в Настройках"
        if self.get_uploaded_record(video_path.name) is not None:
            return False, "клип уже был загружен ранее"

        min_viral = float(self.cfg.get("min_viral_score", 0))
        if min_viral > 0 and viral_score < min_viral:
            return False, f"индекс виральности {viral_score:.0f} ниже порога ({min_viral:.0f})"

        today_cnt, last_ts = self.get_today_upload_stats()
        max_per_day = max(1, int(self.cfg.get("max_per_day", 4)))
        if not ignore_daily_limit and today_cnt >= max_per_day:
            return False, f"достигнут дневной лимит загрузок ({today_cnt}/{max_per_day})"

        if not ignore_interval:
            min_interval_sec = max(0.0, float(self.cfg.get("min_interval_minutes", 0)) * 60.0)
            if min_interval_sec > 0.0 and last_ts > 0 and (time.time() - last_ts) < min_interval_sec:
                rem_min = max(1, int(round((min_interval_sec - (time.time() - last_ts)) / 60.0)))
                return False, f"пауза между публикациями (осталось ~{rem_min} мин)"

        return True, "ok"

    # =================== УПРАВЛЕНИЕ РЕАЛЬНЫМ CHROME + CDP ===================

    @staticmethod
    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _launch_chrome_cdp(self, headless_offscreen: bool, start_url: str) -> tuple[subprocess.Popen, int]:
        exe = self._find_browser_executable()
        if exe is None:
            raise RuntimeError("На ПК не найден Google Chrome или Microsoft Edge.")
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        port = self._pick_free_port()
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

    @staticmethod
    def _send_cdp_browser_close(browser) -> None:
        if browser is None:
            return
        try:
            cdp = browser.new_browser_cdp_session()
            cdp.send("Browser.close")
        except Exception:
            pass

    def _graceful_close_chrome(
        self,
        proc: Optional[subprocess.Popen],
        port: Optional[int] = None,
        browser=None,
    ) -> None:
        """
        Мягко закрывает Chrome через CDP `Browser.close` / `WM_CLOSE`, чтобы браузер
        успел записать SQLite cookies и Local State на диск (без потери авторизации).
        """
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return

            if browser is not None:
                self._send_cdp_browser_close(browser)
            elif port is not None and self._cdp_get_json(port, "/json/version") is not None:
                try:
                    from playwright.sync_api import sync_playwright

                    with sync_playwright() as p:
                        tmp_b = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}", timeout=3000)
                        try:
                            self._send_cdp_browser_close(tmp_b)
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

            # Мягкий taskkill БЕЗ /F посылает WM_CLOSE главному окну Chrome для штатного сохранения профиля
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
    def _cdp_get_json(port: int, path: str) -> Optional[object]:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}{path}", timeout=1.5) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None

    def _wait_cdp_ready(self, port: int, timeout_sec: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._cdp_get_json(port, "/json/version") is not None:
                return True
            time.sleep(0.25)
        return False

    @staticmethod
    def _check_passive_login_stuck(page, cur_url: str, login_since: Optional[float]) -> tuple[bool, Optional[float]]:
        """
        Отличает быстрый пассивный редирект Google SSO (1-4 сек) от реального запроса входа.
        Возвращает (нужен_ручной_вход, обновлённый_login_since).
        """
        low_u = (cur_url or "").lower()
        on_login = ("accounts.google." in low_u) or ("/signin" in low_u) or ("servicelogin" in low_u)
        if not on_login:
            return False, None
        now = time.monotonic()
        if login_since is None:
            return False, now
        elapsed = now - login_since
        if elapsed >= 5.0:
            return True, login_since
        if elapsed >= 3.0:
            try:
                form_inp = page.locator('input[type="email"], input[type="password"]').first
                if form_inp.count() > 0 and form_inp.is_visible(timeout=200):
                    return True, login_since
            except Exception:
                pass
        return False, login_since

    @staticmethod
    def _has_google_auth_cookies(ctx) -> bool:
        auth_names = {"SID", "SAPISID", "__Secure-1PSID", "__Secure-3PSID", "LOGIN_INFO"}
        try:
            cookies = ctx.cookies(["https://studio.youtube.com", "https://www.youtube.com", "https://accounts.google.com"])
            return any(str(c.get("name") or "") in auth_names for c in cookies)
        except Exception:
            return False

    @staticmethod
    def _extract_channel_name_from_page(page) -> str:
        try:
            for sel in (
                "ytcp-navigation-drawer #entity-name",
                "#entity-name",
                "ytcp-entity-page #entity-name",
                ".entity-name",
                "#channel-title",
            ):
                loc = page.locator(sel).first
                if loc.count() > 0:
                    txt = re.sub(r"\s+", " ", (loc.inner_text(timeout=1500) or "").strip())
                    if txt:
                        return txt[:80]
        except Exception:
            pass
        try:
            title = (page.title() or "").strip()
            cleaned = re.sub(r"\s*[-–|]\s*YouTube\s*Studio.*$", "", title, flags=re.I).strip()
            if cleaned and "youtube" not in cleaned.lower():
                return cleaned[:80]
        except Exception:
            pass
        return ""

    # =================== ВХОД И ПРОВЕРКА СЕССИИ YOUTUBE STUDIO ===================

    def authorize_studio_browser(
        self,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        """
        Открывает живой Google Chrome с выделенным профилем `.yt_chrome_profile`
        на странице studio.youtube.com без флагов автоматизации, считывает канал и cookies,
        а затем мягко закрывает Chrome через CDP `Browser.close` для надёжного сохранения сессии на диск.
        """
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return False, why_env

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        with self._api_lock:
            proc: Optional[subprocess.Popen] = None
            port: Optional[int] = None
            try:
                log("🌐 Открываю Google Chrome для входа в YouTube Studio...")
                proc, port = self._launch_chrome_cdp(headless_offscreen=False, start_url="https://studio.youtube.com")
                if not self._wait_cdp_ready(port, timeout_sec=15.0):
                    return False, "Не удалось дождаться запуска Chrome с отладочным портом CDP."

                log("👤 Войдите в аккаунт Google и выберите ваш YouTube-канал (ожидание до 5 мин)...")
                studio_re = re.compile(r"https?://studio\.youtube\.com/channel/(UC[\w-]+)", re.I)
                last_seen_ch_id = ""
                stable_since: Optional[float] = None
                deadline = time.monotonic() + 300.0

                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    tabs = self._cdp_get_json(port, "/json/list")
                    matched_id = ""
                    if isinstance(tabs, list):
                        for t in tabs:
                            if not isinstance(t, dict) or t.get("type") != "page":
                                continue
                            m = studio_re.search(str(t.get("url") or ""))
                            if m:
                                matched_id = m.group(1)
                                break
                    if matched_id:
                        last_seen_ch_id = matched_id
                        if stable_since is None:
                            stable_since = time.monotonic()
                            log(f"✅ Обнаружен канал YouTube Studio ({matched_id}), сохраняю cookies и профиль...")
                        elif (time.monotonic() - stable_since) >= 5.0:
                            break
                    else:
                        stable_since = None
                    time.sleep(1.2)

                if not last_seen_ch_id:
                    return False, "Вход в YouTube Studio не завершён (окно закрыто до открытия канала)."

                ch_name = ""
                has_cookies = False
                if proc.poll() is None:
                    try:
                        from playwright.sync_api import sync_playwright

                        with sync_playwright() as p:
                            browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                            try:
                                for ctx in browser.contexts:
                                    if self._has_google_auth_cookies(ctx):
                                        has_cookies = True
                                    for pg in ctx.pages:
                                        if studio_re.search(pg.url or ""):
                                            ch_name = self._extract_channel_name_from_page(pg)
                                            if ch_name:
                                                break
                                    if ch_name and has_cookies:
                                        break
                                self._send_cdp_browser_close(browser)
                            finally:
                                try:
                                    browser.close()
                                except Exception:
                                    pass
                    except Exception:
                        pass

                self._graceful_close_chrome(proc, port=port)
                if not has_cookies:
                    # Если пользователь закрыл окно руками чуть раньше, считаем вход успешным, только если Studio реально открылась
                    has_cookies = (self.profile_dir / "Default" / "Network" / "Cookies").exists()

                self._save_auth_info(True, channel_id=last_seen_ch_id, channel_name=ch_name)
                name_part = f" («{ch_name}»)" if ch_name else ""
                cookie_note = "" if has_cookies else " — рекомендуется нажать «🔍 Проверить сессию»"
                return True, f"YouTube Studio подключена{name_part} (ID: {last_seen_ch_id}){cookie_note}!"
            except Exception as exc:
                return False, f"Ошибка запуска браузера YouTube Studio: {exc!r}"
            finally:
                self._graceful_close_chrome(proc, port=port)

    def verify_session(self) -> tuple[bool, str]:
        """Проверяет сохранённую сессию Chrome на studio.youtube.com в фоновом окне."""
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return False, why_env
        if not self.profile_dir.exists():
            self._save_auth_info(False)
            return False, "Профиль браузера ещё не создан — нажмите «🔑 Войти в YouTube Studio (Chrome)»."

        cached_id = str(self.get_auth_info().get("channel_id") or "").strip()
        start_url = f"https://studio.youtube.com/channel/{cached_id}" if cached_id else "https://studio.youtube.com"
        studio_re = re.compile(r"https?://studio\.youtube\.com/channel/(UC[\w-]+)", re.I)

        with self._api_lock:
            proc: Optional[subprocess.Popen] = None
            port: Optional[int] = None
            try:
                proc, port = self._launch_chrome_cdp(headless_offscreen=True, start_url=start_url)
                if not self._wait_cdp_ready(port, timeout_sec=15.0):
                    return False, "Не удалось запустить фоновый Chrome для проверки сессии."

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
                            m = studio_re.search(cur_url)
                            if m:
                                ch_id = m.group(1)
                                pg.wait_for_timeout(1500)
                                ch_name = self._extract_channel_name_from_page(pg) or str(
                                    self.get_auth_info().get("channel_name") or ""
                                )
                                self._save_auth_info(True, channel_id=ch_id, channel_name=ch_name)
                                if ch_name:
                                    return True, f"Сессия YouTube Studio активна: канал «{ch_name}» ({ch_id})"
                                return True, f"Сессия YouTube Studio активна (ID: {ch_id})"

                            stuck_login, login_since = self._check_passive_login_stuck(pg, cur_url, login_since)
                            if stuck_login:
                                self._save_auth_info(False)
                                return False, "Сессия YouTube Studio истекла — нажмите «🔑 Войти в YouTube Studio (Chrome)»."
                            time.sleep(0.45)
                        return False, "YouTube Studio не открылась за 25 сек — проверьте вход или интернет."
                    finally:
                        self._send_cdp_browser_close(browser)
                        try:
                            browser.close()
                        except Exception:
                            pass
            except Exception as exc:
                return False, f"Ошибка проверки сессии браузера: {exc!r}"
            finally:
                self._graceful_close_chrome(proc, port=port)

    # =================== ЗАГРУЗКА SHORTS ЧЕРЕЗ YOUTUBE STUDIO (CHROME CDP) ===================

    @staticmethod
    def _clear_and_insert_text(page, locator, text: str) -> None:
        locator.scroll_into_view_if_needed(timeout=4000)
        locator.click(force=True, timeout=4000)
        page.wait_for_timeout(120)
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        page.wait_for_timeout(80)
        try:
            rem = (locator.inner_text(timeout=1000) or "").strip()
        except Exception:
            rem = ""
        if rem:
            try:
                locator.evaluate("el => { el.textContent = ''; el.dispatchEvent(new Event('input', {bubbles:true})); }")
            except Exception:
                pass
        if text:
            page.keyboard.insert_text(text)
            page.wait_for_timeout(180)
        try:
            locator.evaluate("el => { el.dispatchEvent(new Event('input', {bubbles:true})); el.dispatchEvent(new Event('change', {bubbles:true})); el.blur(); }")
        except Exception:
            pass

    @staticmethod
    def _extract_video_id_from_studio(page) -> str:
        for sel in (
            'ytcp-video-info a[href*="shorts/"]',
            'ytcp-video-info a[href*="youtu.be/"]',
            'ytcp-video-info a[href*="watch?v="]',
            'ytcp-video-share-dialog a[href*="shorts/"]',
            'ytcp-video-share-dialog a[href*="youtu.be/"]',
            'ytcp-uploads-still-processing-dialog a[href*="youtu"]',
        ):
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    href = str(loc.get_attribute("href", timeout=1000) or "")
                    m = re.search(r"(?:shorts/|youtu\.be/|v=)([a-zA-Z0-9_-]{8,15})", href)
                    if m:
                        return m.group(1)
            except Exception:
                pass
        return ""

    def _post_first_comment_browser(
        self,
        page,
        video_id: str,
        comment_text: str,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, str]:
        if not video_id or not comment_text.strip():
            return "", ""
        txt = comment_text.strip()[:500]
        try:
            page.goto(f"https://www.youtube.com/watch?v={video_id}", wait_until="domcontentloaded", timeout=25000)
            page.wait_for_timeout(1800)
            for _ in range(3):
                page.evaluate("window.scrollBy(0, 500)")
                page.wait_for_timeout(600)
                ph = page.locator("#placeholder-area").first
                if ph.count() > 0:
                    break
            ph = page.locator("#placeholder-area").first
            ph.wait_for(state="visible", timeout=10000)
            ph.click(force=True)
            page.wait_for_timeout(250)
            box = page.locator("#comment-dialog #contenteditable-root, #contenteditable-root").first
            box.wait_for(state="visible", timeout=5000)
            box.click(force=True)
            page.keyboard.insert_text(txt)
            page.wait_for_timeout(250)
            sub_btn = page.locator("#submit-button button, #submit-button").first
            sub_btn.click(force=True)
            page.wait_for_timeout(2500)
            if log_cb:
                log_cb(f"💬 Оставлен первый комментарий автора под Short: «{txt}»")
            return txt, ""
        except Exception:
            return "", "Не удалось оставить первый комментарий в браузере (ролик успешно опубликован)."

    def upload_video(
        self,
        video_path: Path,
        title: Optional[str] = None,
        description: Optional[str] = None,
        channel: str = "",
        moment_tag: str = "",
        transcript_text: str = "",
        visibility: Optional[str] = None,
        is_auto: bool = False,
        delete_local: Optional[bool] = None,
        log_cb: Optional[Callable[[str], None]] = None,
        game_name: str = "",
        ai_enhancer=None,
    ) -> UploadResult:
        """
        Публикует вертикальный клип в YouTube Shorts через реальный фоновый Chrome на studio.youtube.com.
        """
        video_path = Path(video_path).resolve()
        if not video_path.exists():
            return UploadResult(ok=False, error=f"Файл не найден: {video_path}")
        ok_env, why_env = self.is_studio_available()
        if not ok_env:
            return UploadResult(ok=False, error=why_env)

        def log(msg: str) -> None:
            if log_cb:
                log_cb(msg)

        ch_name = channel or parse_channel_from_filename(video_path.name)
        auto_title_str, auto_desc = build_shorts_metadata(
            channel=ch_name,
            moment_tag=moment_tag,
            transcript_text=transcript_text,
            extra_hashtags=str(self.cfg.get("extra_hashtags", DEFAULT_YOUTUBE_CFG["extra_hashtags"])),
            title_hashtags=str(self.cfg.get("title_hashtags", DEFAULT_YOUTUBE_CFG["title_hashtags"])),
            auto_title=bool(self.cfg.get("auto_title", DEFAULT_YOUTUBE_CFG["auto_title"])),
            game_name=game_name,
        )
        final_title = (title or auto_title_str).strip()[:100]
        final_desc = (description if description is not None else auto_desc).strip()[:4900]
        ai_first_comment = ""
        if ai_enhancer is not None and title is None and description is None:
            try:
                if ai_enhancer.is_configured():
                    fb_comment = build_shorts_first_comment(
                        ch_name,
                        moment_tag=moment_tag,
                        transcript_text=transcript_text,
                        game_name=game_name,
                    )
                    ai_res = ai_enhancer.enhance_metadata(
                        channel=ch_name,
                        moment_tag=moment_tag,
                        transcript_text=transcript_text,
                        game_name=game_name,
                        fallback_yt_title=auto_title_str,
                        fallback_yt_desc=auto_desc,
                        fallback_tt_caption="",
                        fallback_comment=fb_comment,
                    )
                    if ai_res.get("used_ai"):
                        final_title = str(ai_res.get("yt_title") or final_title).strip()[:100]
                        final_desc = str(ai_res.get("yt_desc") or final_desc).strip()[:4900]
                        ai_first_comment = str(ai_res.get("first_comment") or "").strip()
                        log("✨ Заголовок и описание YouTube улучшены через ИИ.")
            except Exception:
                pass
        vis_code = str(visibility or self.cfg.get("visibility", "public")).strip().lower()
        if vis_code not in VALID_VISIBILITIES:
            vis_code = "public"
        vis_radio_map = {"public": "PUBLIC", "unlisted": "UNLISTED", "private": "PRIVATE"}
        studio_tags = _extract_studio_tags(final_title, final_desc, ch_name)

        if not self.is_logged_in_cached():
            return UploadResult(
                ok=False,
                needs_login=True,
                error="Сначала войдите в YouTube Studio (Chrome) на вкладке «⚙️ Настройки и ИИ».",
            )

        cached_ch_id = str(self.get_auth_info().get("channel_id") or "").strip()
        upload_url = (
            f"https://studio.youtube.com/channel/{cached_ch_id}/videos/upload?d=ud"
            if cached_ch_id
            else "https://studio.youtube.com"
        )

        with self._api_lock:
            proc: Optional[subprocess.Popen] = None
            port: Optional[int] = None
            try:
                log(f"🌐 Загружаю через браузер YouTube Studio: «{final_title}» ({video_path.name})...")
                proc, port = self._launch_chrome_cdp(headless_offscreen=True, start_url=upload_url)
                if not self._wait_cdp_ready(port, timeout_sec=16.0):
                    return UploadResult(ok=False, error="Не удалось запустить фоновый Chrome для загрузки видео.")

                from playwright.sync_api import sync_playwright

                with sync_playwright() as p:
                    browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                    try:
                        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                        page = ctx.pages[0] if ctx.pages else ctx.new_page()

                        def _save_err_shot(msg: str) -> None:
                            shot = save_debug_error_screenshot(page, self.base_dir, prefix="yt_err", error_msg=msg)
                            if shot is not None:
                                log(f"📸 Скриншот ошибки YouTube сохранён: {shot.name}")

                        # Ждём загрузки Studio и проверяем авторизацию (с учётом пассивного редиректа SSO)
                        auth_deadline = time.monotonic() + 28.0
                        file_input = None
                        login_since: Optional[float] = None
                        while time.monotonic() < auth_deadline:
                            raw_u = page.url or ""
                            cur_u = raw_u.lower()
                            stuck_login, login_since = self._check_passive_login_stuck(page, raw_u, login_since)
                            if stuck_login:
                                self._save_auth_info(False)
                                return UploadResult(
                                    ok=False,
                                    needs_login=True,
                                    error="Сессия YouTube Studio устарела — нажмите «🔑 Войти в YouTube Studio (Chrome)» заново.",
                                )
                            fi = page.locator('input[type="file"]').first
                            if fi.count() > 0:
                                file_input = fi
                                break
                            # Если Studio открыла главную без модалки загрузки — кликаем Создать -> Добавить видео
                            if "studio.youtube.com/channel/" in cur_u:
                                try:
                                    cr_btn = page.locator('#create-icon, ytcp-button#create-icon, button[aria-label*="Создать"], button[aria-label*="Create"]').first
                                    if cr_btn.count() > 0 and cr_btn.is_visible(timeout=500):
                                        cr_btn.click(force=True)
                                        page.wait_for_timeout(450)
                                        item0 = page.locator('#text-item-0').first
                                        if item0.count() > 0 and item0.is_visible(timeout=800):
                                            item0.click(force=True)
                                            page.wait_for_timeout(600)
                                except Exception:
                                    pass
                            time.sleep(0.5)

                        if file_input is None or page.locator('input[type="file"]').count() == 0:
                            err_m = "Не найдено поле загрузки файла в окне YouTube Studio."
                            _save_err_shot(err_m)
                            return UploadResult(ok=False, error=err_m)

                        page.locator('input[type="file"]').first.set_input_files(str(video_path))
                        log("📤 Файл передан в YouTube Studio, заполняю заголовок и теги...")

                        # Ждём появления редактора метаданных (Заголовок + Описание)
                        tb_sel = (
                            "ytcp-video-title #textbox, #title-textarea #textbox, "
                            "ytcp-video-metadata-editor ytcp-social-suggestions-textbox #textbox"
                        )
                        page.locator(tb_sel).first.wait_for(state="visible", timeout=45000)
                        page.wait_for_timeout(900)

                        # Проверяем на ранний бан/лимит загрузки
                        err_box = page.locator("ytcp-uploads-dialog .error-short, ytcp-uploads-dialog .error-message").first
                        if err_box.count() > 0:
                            try:
                                if err_box.is_visible(timeout=300):
                                    err_txt = re.sub(r"\s+", " ", (err_box.inner_text() or "").strip())
                                    if err_txt and ("предел" in err_txt.lower() or "limit" in err_txt.lower() or "ошибка" in err_txt.lower()):
                                        err_m = f"YouTube Studio отклонила загрузку: {err_txt[:220]}"
                                        _save_err_shot(err_m)
                                        return UploadResult(ok=False, error=err_m)
                            except Exception:
                                pass

                        title_box = page.locator("#title-textarea #textbox, ytcp-video-title #textbox").first
                        if title_box.count() == 0:
                            title_box = page.locator("ytcp-video-metadata-editor ytcp-social-suggestions-textbox #textbox").first
                        self._clear_and_insert_text(page, title_box, final_title)

                        if final_desc:
                            desc_box = page.locator("#description-textarea #textbox, ytcp-video-description #textbox").first
                            if desc_box.count() == 0:
                                all_tbs = page.locator("ytcp-video-metadata-editor ytcp-social-suggestions-textbox #textbox")
                                if all_tbs.count() >= 2:
                                    desc_box = all_tbs.nth(1)
                            if desc_box.count() > 0:
                                self._clear_and_insert_text(page, desc_box, final_desc)

                        # Отметка «Видео не для детей»
                        not_kids = page.locator('tp-yt-paper-radio-button[name="VIDEO_MADE_FOR_KIDS_NOT_MFK"]').first
                        not_kids.scroll_into_view_if_needed(timeout=4000)
                        not_kids.click(force=True)
                        page.wait_for_timeout(200)

                        # Разворачиваем доп. параметры и прописываем поисковые теги
                        try:
                            toggle_btn = page.locator("ytcp-video-metadata-editor #toggle-button, #toggle-button").first
                            if toggle_btn.count() > 0 and toggle_btn.is_visible(timeout=800):
                                toggle_btn.scroll_into_view_if_needed()
                                toggle_btn.click(force=True)
                                page.wait_for_timeout(450)
                            alt_no = page.locator('tp-yt-paper-radio-button[name="VIDEO_HAS_ALTERED_CONTENT_NO"]').first
                            if alt_no.count() > 0 and alt_no.is_visible(timeout=600):
                                alt_no.scroll_into_view_if_needed()
                                alt_no.click(force=True)
                            tags_input = page.locator("#tags-container input#text-input, ytcp-form-input-container#tags-container input").first
                            if studio_tags and tags_input.count() > 0 and tags_input.is_visible(timeout=800):
                                tags_input.scroll_into_view_if_needed()
                                tags_input.click(force=True)
                                page.keyboard.insert_text(", ".join(studio_tags))
                                page.keyboard.press("Enter")
                                page.wait_for_timeout(200)
                        except Exception:
                            pass

                        video_id = self._extract_video_id_from_studio(page)

                        # Проходим шаги мастера до экрана видимости (PUBLIC / UNLISTED / PRIVATE)
                        target_vis = page.locator(f'tp-yt-paper-radio-button[name="{vis_radio_map[vis_code]}"]').first
                        for _step in range(5):
                            try:
                                if target_vis.count() > 0 and target_vis.is_visible(timeout=500):
                                    break
                            except Exception:
                                pass
                            nxt = page.locator("#next-button").first
                            nxt.wait_for(state="visible", timeout=8000)
                            nxt.click(force=True)
                            page.wait_for_timeout(900)

                        target_vis.scroll_into_view_if_needed(timeout=4000)
                        target_vis.click(force=True)
                        page.wait_for_timeout(300)

                        if not video_id:
                            video_id = self._extract_video_id_from_studio(page)

                        # Ждём 100% завершения передачи файла на серверы YouTube и активности кнопки «Опубликовать» (#done-button)
                        done_btn = page.locator("#done-button").first
                        upload_deadline = time.monotonic() + 240.0
                        last_prog_log = -1
                        upload_ready = False
                        while time.monotonic() < upload_deadline:
                            try:
                                err_loc = page.locator("ytcp-uploads-dialog .error-short, ytcp-uploads-dialog .error-message").first
                                if err_loc.count() > 0 and err_loc.is_visible(timeout=200):
                                    err_txt = re.sub(r"\s+", " ", (err_loc.inner_text(timeout=400) or "").strip())
                                    if err_txt:
                                        err_m = f"YouTube Studio отклонила загрузку: {err_txt[:220]}"
                                        _save_err_shot(err_m)
                                        return UploadResult(ok=False, error=err_m)
                            except Exception:
                                pass

                            if not video_id:
                                video_id = self._extract_video_id_from_studio(page)

                            prog_txt = ""
                            try:
                                prog_loc = page.locator("ytcp-uploads-dialog .progress-label, ytcp-video-upload-progress .progress-label").first
                                if prog_loc.count() > 0:
                                    prog_txt = re.sub(r"\s+", " ", (prog_loc.inner_text(timeout=500) or "").strip())
                            except Exception:
                                pass

                            still_uploading = False
                            if prog_txt:
                                low_p = prog_txt.lower()
                                m_pct = re.search(r"(\d{1,3})\s*%", prog_txt)
                                pct_val = int(m_pct.group(1)) if m_pct else None
                                if ("загрузк" in low_p or "uploading" in low_p) and (pct_val is None or pct_val < 100):
                                    still_uploading = True
                                    if pct_val is not None and pct_val >= last_prog_log + 25:
                                        log(f"⬆️ Загрузка на YouTube Studio: {pct_val}%...")
                                        last_prog_log = pct_val

                            done_ready = False
                            try:
                                if done_btn.count() > 0 and done_btn.is_visible(timeout=400):
                                    aria_dis = str(done_btn.get_attribute("aria-disabled") or "").lower()
                                    has_dis = done_btn.get_attribute("disabled")
                                    if aria_dis != "true" and has_dis is None:
                                        done_ready = True
                            except Exception:
                                pass

                            if done_ready and not still_uploading:
                                upload_ready = True
                                break
                            time.sleep(0.8)

                        if not upload_ready:
                            err_m = "Таймаут загрузки видео в YouTube Studio — кнопка «Опубликовать» не стала активной."
                            _save_err_shot(err_m)
                            return UploadResult(ok=False, error=err_m)

                        done_btn.click(force=True)

                        # Ждём подтверждения публикации (окно завершения или закрытие диалога)
                        confirm_deadline = time.monotonic() + 25.0
                        publish_confirmed = False
                        while time.monotonic() < confirm_deadline:
                            if not video_id:
                                video_id = self._extract_video_id_from_studio(page)
                            try:
                                err_loc = page.locator("ytcp-uploads-dialog .error-short, ytcp-uploads-dialog .error-message").first
                                if err_loc.count() > 0 and err_loc.is_visible(timeout=200):
                                    err_txt = re.sub(r"\s+", " ", (err_loc.inner_text(timeout=400) or "").strip())
                                    if err_txt:
                                        err_m = f"YouTube Studio отклонила публикацию: {err_txt[:220]}"
                                        _save_err_shot(err_m)
                                        return UploadResult(ok=False, error=err_m)
                                if page.locator("ytcp-video-share-dialog, ytcp-uploads-still-processing-dialog").count() > 0:
                                    publish_confirmed = True
                                    break
                                if page.locator("ytcp-uploads-dialog").count() == 0:
                                    publish_confirmed = True
                                    break
                            except Exception:
                                break
                            time.sleep(0.5)

                        if not publish_confirmed:
                            err_detail = ""
                            try:
                                err_loc = page.locator("ytcp-uploads-dialog .error-short, ytcp-uploads-dialog .error-message").first
                                if err_loc.count() > 0 and err_loc.is_visible(timeout=200):
                                    err_detail = re.sub(r"\s+", " ", (err_loc.inner_text(timeout=400) or "").strip())
                            except Exception:
                                pass
                            msg = (
                                f"YouTube Studio отклонила публикацию: {err_detail[:220]}"
                                if err_detail
                                else "YouTube Studio не подтвердила публикацию видео — локальный файл сохранён."
                            )
                            _save_err_shot(msg)
                            return UploadResult(ok=False, error=msg)
                        page.wait_for_timeout(2500)

                        if not video_id:
                            video_id = self._extract_video_id_from_studio(page)

                        short_url = f"https://youtube.com/shorts/{video_id}" if video_id else ""
                        warning = ""
                        posted_comment = ""
                        if video_id and bool(self.cfg.get("auto_comment", True)) and vis_code in ("public", "unlisted"):
                            comment_txt = ai_first_comment or build_shorts_first_comment(
                                channel=ch_name,
                                moment_tag=moment_tag,
                                transcript_text=transcript_text,
                                game_name=game_name,
                            )
                            posted_comment, comment_warn = self._post_first_comment_browser(
                                page=page,
                                video_id=video_id,
                                comment_text=comment_txt,
                                log_cb=log,
                            )
                            if comment_warn:
                                warning = comment_warn

                        self._record_upload(video_path, short_url, final_title, vis_code, auto=is_auto)

                        deleted_local = False
                        should_delete = (
                            bool(self.cfg.get("delete_after_upload", True))
                            if delete_local is None
                            else bool(delete_local)
                        )
                        if should_delete:
                            self.delete_clip_and_siblings(video_path, cleanup_all_other_clips=False)
                            deleted_local = not video_path.exists()

                        return UploadResult(
                            ok=True,
                            video_url=short_url,
                            video_id=video_id,
                            title=final_title,
                            actual_privacy=vis_code,
                            first_comment=posted_comment,
                            warning=warning,
                            deleted_local=deleted_local,
                        )
                    except Exception as inner_exc:
                        try:
                            if "page" in locals() and page is not None:
                                shot = save_debug_error_screenshot(
                                    page,
                                    self.base_dir,
                                    prefix="yt_err",
                                    error_msg=repr(inner_exc),
                                )
                                if shot is not None:
                                    log(f"📸 Скриншот ошибки YouTube сохранён: {shot.name}")
                        except Exception:
                            pass
                        raise
                    finally:
                        self._send_cdp_browser_close(browser)
                        try:
                            browser.close()
                        except Exception:
                            pass
            except Exception as exc:
                return UploadResult(ok=False, error=f"Ошибка загрузки через YouTube Studio: {exc!r}")
            finally:
                self._graceful_close_chrome(proc, port=port)
