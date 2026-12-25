<div align="center">

# 🎬 Twitch Clipper AI

**Автономная ИИ-система нарезки лучших моментов со стримов Twitch в YouTube Shorts / TikTok (9:16) с субтитрами Faster-Whisper CUDA, поиском вебкамеры YuNet ONNX, поддержкой эмоутов 7TV/BTTV и авто-публикацией лучшего клипа из ТОП-5 через YouTube Studio и TikTok Studio (Chrome/Edge + Playwright CDP)**

[![Python CI Pipeline](https://github.com/arsqwertyy/twitch-clipper-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/arsqwertyy/twitch-clipper-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GPU Acceleration](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%2B%20NVENC-76B900?logo=nvidia&logoColor=white)](video_clipper.py)
[![Speech AI](https://img.shields.io/badge/ASR-Faster--Whisper%20large--v3--turbo-00b894)](subtitle_burner.py)
[![Vision AI](https://img.shields.io/badge/Vision-YuNet%20ONNX-8b44f7)](face_detector.py)
[![YouTube Studio](https://img.shields.io/badge/Upload-YouTube%20Studio%20CDP-FF0000?logo=youtube&logoColor=white)](youtube_uploader.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[🇬🇧 English](README.md)** · **[🇷🇺 Русский](README.ru.md)**

</div>

---

## 📖 О проекте

**Twitch Clipper AI** — это полностью автоматический конвейер поиска хайлайтов, вертикального видеомонтажа и публикации роликов в **YouTube Shorts** и **TikTok (`1080×1920`, 9:16)**. Программа одновременно отслеживает **16 каналов Twitch** без нагрузки на процессор, объединяет взрывы чата **Twitch IRC + эмоуты 7TV / BetterTTV** с анализом громкости голоса стримера, рендерит вертикальные клипы на видеокарте **NVIDIA RTX (`h264_nvenc`)** с атомарной записью итоговых `.mp4`, вшивает динамические караоке-субтитры **Faster-Whisper (`large-v3-turbo`)** и поддерживает **непрерывный диверсифицированный пул ТОП-5** (`max 2` клипа одного канала), публикуя №1 лидера в YouTube Shorts напрямую через реальный **Google Chrome / Edge + Playwright (CDP)** без квот API.

<div align="center">
  <img src="assets/pipeline_overview.svg" alt="Архитектура Twitch Clipper AI и макет 9:16" width="100%"/>
</div>

---

## ✨ Ключевые возможности

- **📡 Мульти-мониторинг эфиров без нагрузки на CPU (`Streamlink` + `FFmpeg`):**
  - Мгновенная пакетная проверка онлайна через **Twitch GQL** с плавным разбросом старта (`0–2.5с`).
  - Кольцевой буфер `.ts`-сегментов на `150 секунд` (`-c copy`) с watchdog-защитой от зависаний и автоматической очисткой диска.
- **🎭 5-сигнальный детектор чата (7TV / BetterTTV + голос стримера):**
  - Автоматическая синхронизация и кэширование локальных эмоутов **7TV и BTTV** для всех отслеживаемых каналов (`buffer/_emotes_cache.json`).
  - Робастный статистический детектор **Медиана + MAD Z-Score** + голосовой детектор смеха и крика (`250–3600 Гц`) с учётом задержки чата (`4–12с`).
  - 5 триггеров: взрыв чата, массовый эмоциональный разрыв (включая волну локальных эмоутов), просьбы «клип / в тикток», комбо крик+чат и резкий 5-секундный панчлайн-всплеск.
  - Фильтрация опросов (`1`, `2`, `+`), приветствий, ботов, копипаст и фоновых танцевальных эмоутов (`catJAM`, `Waiting`).
- **🧠 Пред-стримовое ИИ-обучение по VOD (`AutoTrainer`):**
  - Анализирует записи прошлых стримов через Twitch GraphQL (с фильтрацией URL, `@упоминаний` и случайных ников), подбирает индивидуальную норму чата и находит координаты вебкамеры (с резервом на живой эфир, если VOD закрыты).
  - Ручные рамки вебкамеры (`manual_custom`) всегда сохраняются при переобучении.
- **📷 Нейросетевой поиск вебкамеры и сплит-экран 9:16 (`YuNet ONNX`):**
  - Автоматически добирает больше кадров (`fps=1`) на коротких отрезках при калибровке и в редакторе вебкамеры.
  - Находит лицо и рамку вебкамеры стримера (`1080×624` сверху) и смещает игровой экран (`1080×1290` снизу) от угла с вебкой.
  - Автоматически переключается в полноэкранный режим 9:16 на IRL-стримах и делает зум `+18%` (`Climax Zoom-In`) на вебку в секунду главного пика звука.
- **📝 Караоке-субтитры Faster-Whisper (`large-v3-turbo`) и баннер со стоп-кадром:**
  - Пословные `.ass`-субтитры на GPU с поп-анимацией, двухцветным выделением эмоциональных слов и мягкой цензурой мата (`П*ЗДЕЦ`).
  - **Smart Hook** обрезает пустую тишину и оборванные фразы по краям.
  - Поддержка баннеров с встроенным **HEVC Alpha / RGBA** или авто-хромакеем в режимах `mid_per_minute` (середина клипа ≤1 мин / середина каждой минуты >1 мин) и `smart` (интрига перед кульминацией на паузе между словами).
- **👑 Непрерывный пул ТОП-5 и авто-заливка через YouTube Studio + TikTok Studio (Chrome/Edge CDP):**
  - Отсеивает пустые моменты (`< 18с`, `< 6 слов`), катсцены, рекламу, байты на чат и запрещённые слова ещё до рендера, а также убирает **дубликаты** похожих моментов по транскрипту.
  - Хранит на диске только **ТОП-5** лучших клипов (`buffer/_top5_pool.json`, максимум 2 слота на один канал с добором из резерва) и атомарно записывает все файлы.
  - Публикует лидера №1 в **YouTube Shorts** (`.yt_chrome_profile/`) и **TikTok** (`.tt_chrome_profile/`) с учётом **прайм-тайм расписания** и джиттера, авто-хэштегов текущей **игры Twitch**, опционального улучшения заголовков/описаний через **ИИ** (`Gemini` / `OpenAI-compatible`), **авто-скриншотов ошибок** (`buffer/debug_errors/`), **нормализации звука `-14 LUFS`** + safe-zone субтитров (`Segoe UI Black`), аналитики по каналам в GUI и защиты локального файла при капче или неподтверждённой публикации.

---

## 🚀 Быстрый старт

```bash
git clone https://github.com/arsqwertyy/twitch-clipper-ai.git
cd twitch-clipper-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python gui.py
```

### Полезные команды CLI

```bash
# Полная калибровка всех каналов (эмоуты + VOD чаты + вебкамера/IRL) без тестовых клипов
python main.py --train --no-test-clip

# Одноразовый вход в YouTube Studio через Chrome (сохраняет сессию в .yt_chrome_profile/)
python main.py --youtube-login

# Одноразовый вход в TikTok Studio через Chrome (сохраняет сессию в .tt_chrome_profile/)
python main.py --tiktok-login

# Запуск автотестов
python -m unittest discover -s tests -v
```

*(На Windows также можно запускать через [`TwitchClipperAI.exe`](TwitchClipperAI.exe) — нативный GUI-лаунчер без окна консоли со своей иконкой; [`run.bat`](run.bat), [`run_cli.bat`](run_cli.bat) и [`calibrate_all.bat`](calibrate_all.bat) оставлены как запасной вариант.)*

---

## 📜 Лицензия

Проект распространяется под лицензией **MIT**. Подробности в файле [`LICENSE`](LICENSE).
