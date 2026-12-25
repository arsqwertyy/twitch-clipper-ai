<div align="center">

# 🎬 Twitch Clipper AI

**Autonomous Multi-Channel Twitch-to-YouTube Shorts / TikTok (9:16) Highlight Engine with Faster-Whisper CUDA Subtitles, YuNet ONNX Webcam Tracking, 7TV/BTTV Emote Wave Detection & YouTube Studio + TikTok Studio (Chrome/Edge + Playwright CDP) TOP-5 Publisher**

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

## 📖 Overview

**Twitch Clipper AI** is a full-stack autonomous highlight detection, vertical video rendering, and publishing pipeline built for high-retention **YouTube Shorts** and **TikTok (`1080×1920`, 9:16)**. It monitors **16 live Twitch streams simultaneously** with near-zero CPU overhead, fuses real-time **Twitch IRC + 7TV/BetterTTV emote waves** with **streamer voice dynamics**, renders hardware-accelerated split-screen vertical shorts on **NVIDIA RTX (`h264_nvenc`)** with atomic output writes, burns dynamic **Faster-Whisper (`large-v3-turbo`)** karaoke subtitles, and maintains a **continuous diverse TOP-5 candidate pool** (`max 2` clips per channel) that publishes the `#1` leader directly through **YouTube Studio in real Google Chrome / Edge via Playwright (CDP)** with zero API quotas.

<div align="center">
  <img src="assets/pipeline_overview.svg" alt="Twitch Clipper AI Architecture & 9:16 Layout" width="100%"/>
</div>

---

## ✨ Key Engineering Features

- **📡 Multi-Channel Zero-Transcode Ingestion (`Streamlink` + `FFmpeg`):**
  - Batched online status probing via **Twitch GQL** with a random startup stagger (`0–2.5s`) to avoid burst requests across 16 channels.
  - Maintains a lightweight `150-second` rolling `.ts` ring buffer per live channel (`-c copy`) with stall watchdog recovery and automatic disk cleanup.
- **🎭 5-Signal Chat Detector (7TV/BTTV Emote Waves + Voice Fusion):**
  - Automatically syncs and caches channel-specific and global **7TV / BTTV** emotes (`buffer/_emotes_cache.json`).
  - Uses a **Robust Median + MAD Z-Score** chat analyzer alongside a `250–3600 Hz` bandpass **Voice Peak Tracker** aligned with Twitch chat latency (`4–12s`).
  - 5 independent triggers: chat spike, emotional reaction surge (including local emote waves), viewer "clip / tiktok" calls, streamer shout + chat combo, and sharp 5-second punchline bursts.
  - Filters out polls (`1`, `2`, `+`), greetings, bots, copypasta spam, and ambient idle emotes (`catJAM`, `Waiting`).
- **🧠 Pre-Stream VOD Auto-Calibration (`AutoTrainer`):**
  - Samples historical Twitch VOD chat windows via GraphQL (stripping URLs, `@mentions`, and mixed alphanumeric chatter nicknames) to compute per-streamer baselines, custom slang, and webcam layouts (falling back to the live stream if VODs/clips are unavailable).
  - Preserves manually adjusted webcam crops (`manual_custom`) across recalibrations.
- **📷 Neural Webcam Detection & Split-Screen 9:16 Compositor (`YuNet ONNX`):**
  - Automatically retries frame sampling at `fps=1` on short calibration/editor clips for sharper temporal edge consistency.
  - Locks onto the streamer's webcam box (`1080×624` top panel) while smart-panning the main gameplay feed (`1080×1290` bottom panel) away from the webcam corner.
  - Switches to full-frame 9:16 rendering on IRL / Just Chatting scenes and applies a `+18%` **Climax Zoom-In** at the audio peak.
- **📝 Faster-Whisper (`large-v3-turbo`) Karaoke Subtitles & Banner Freeze-Frame:**
  - GPU-accelerated word-level `.ass` karaoke subtitles (`cuda`, `int8_float16`) with spring pop-animation, dual-color emotional keyword highlights, and soft profanity masking (`П*ЗДЕЦ`).
  - **Smart Hook** trimming removes leading silence, broken starts, and hanging tails while enforcing target clip length.
  - Supports **HEVC Alpha / RGBA** or auto-chromakey voiced banners in `mid_per_minute` (midpoint for ≤1m clips / middle of each minute for >1m) and `smart` (cliffhanger pause before climax) modes.
- **👑 Continuous TOP-5 Pool & Dual-Platform Publisher (YouTube Studio + TikTok Studio via Chrome/Edge CDP):**
  - Pre-render quality guard rejects clips `< 18s`, `< 6` spoken words, cutscenes, ads, chat-poll bait, and unsafe terms, and deduplicates near-identical clips in the queue via transcript similarity.
  - Keeps only the **TOP-5** candidates on disk (`buffer/_top5_pool.json`, capped at 2 clips per channel with overflow backfill) and atomically writes all state/video files.
  - Publishes the `#1` leader to **YouTube Shorts** (`.yt_chrome_profile/`) and/or **TikTok** (`.tt_chrome_profile/`) with per-platform limits, optional **prime-time scheduling** + jitter, live **Twitch game hashtags**, optional **AI metadata enhancement** (`Gemini` / `OpenAI-compatible`), **error debug screenshots** (`buffer/debug_errors/`), **`-14 LUFS` loudness normalization**, TikTok/Shorts **safe-zone subtitles** (`Segoe UI Black`), per-channel GUI analytics, and safe local file retention on CAPTCHA or unconfirmed publish.

---

## ⚙️ System Architecture & Control Flow

```mermaid
flowchart LR
    GQL(["Twitch GQL + IRC SSL"]) --> Buffer["StreamRecorder\n• 150s .ts Ring Buffer\n• 250-3600Hz Voice RMS"]
    GQL --> Monitor["TwitchChatMonitor\n• 7TV/BTTV Emote Waves\n• 5 Triggers + MAD Z-Score"]
    Buffer --> Trigger{"Multi-Signal\nHighlight Spike?"}
    Monitor --> Trigger
    Trigger -- "Yes (≥ 25s segs)" --> Clipper["VideoClipper (Atomic Render)\n• YuNet ONNX + NVENC/CPU\n• Faster-Whisper CUDA"]
    Clipper --> Guard{"Quality Guard\n≥ 18s, ≥ 6 Words,\nNo Bait/Ads/18+?"}
    Guard -- "Pass" --> Pool["Diverse TOP-5 Pool\n(max 2/channel, _top5_pool.json)\nVisible in GUI Gallery"]
    Pool --> Timer{"Interval + Jitter\n& Daily Limit OK"}
    Timer -- "Leader #1" --> YT["YouTube Studio (Chrome CDP)\n• Playwright Upload + Confirm\n• Auto First Comment\n• Delete Local File"]
```

---

## 📊 Candidate Ranking & Quality Scoring Matrix

| Signal Component | Formula / Condition | Weight / Impact | Purpose |
| :--- | :--- | :---: | :--- |
| **Chat Viral Index** | `Z-Score + Reaction Z + 7TV Ratio + Voice Z + Velocity` | `× 0.90` | Measures relative intensity of the live reaction wave |
| **Chat Z-Score** | `(HypeScore - RobustMedian) / EffectiveSTD` (capped) | `× 8.0` | Normalizes explosion magnitude across small & massive streams |
| **Peak Crowd Scale** | `ln(1 + PeakHypeScore)` | `× 6.5` | Rewards high-volume cross-channel moments |
| **Surge / React / Voice / Sustained / Clip Calls** | Relative surge, reaction ratio, voice Z, sustained windows, clip calls | `+0 .. +76 pts` | Balances multi-signal crowd consensus |
| **Whisper Rich Speech** | Rich dialogue, catchy quote, story roots, emotion, clean ending | `+0 .. +42 pts` | Prioritizes clips with clear dialogue, humor, and plot |
| **Chat-Poll / Ad / Cutscene / 18+** | Polls, promos, English cutscenes, shadowban words | **`-55 .. -28 pts`** | Hard-penalizes or rejects low-value / unsafe moments |
| **Silent / Empty Clip** | `< 18s` duration or `< 6` spoken words | **Hard Reject** | Eliminates silent cutscenes, AFK chairs, and broken segments |

---

## 📂 Project Structure

```text
twitch-clipper-ai/
├── .github/workflows/ci.yml       # Python syntax, config validation & unit tests CI
├── assets/pipeline_overview.svg   # Architecture & 9:16 split-screen layout diagram
├── banners/                       # HEVC-alpha & chromakey voiced banner assets
├── tests/test_core.py             # Unit tests (chat, audio, ranking, subs, trainer)
├── gui.py                         # CustomTkinter dark studio GUI
├── main.py                        # Headless CLI runner (--train, --no-test-clip, --test-clip, --youtube-login)
├── chat_monitor.py                # Async Twitch IRC client & 5-signal highlight detector
├── emote_manager.py               # 7TV API v3 & BetterTTV API v3 emote synchronizer
├── stream_recorder.py             # Streamlink + FFmpeg rolling .ts ring buffer & watchdog
├── video_clipper.py               # Atomic NVENC/CPU 9:16 compositor, climax zoom & banner engine
├── subtitle_burner.py             # Faster-Whisper CUDA speech-to-ASS karaoke subtitle generator
├── audio_analyzer.py              # Voice peak tracker, Smart Hook trimmer & banner locator
├── face_detector.py               # YuNet ONNX neural face & webcam border detector
├── webcam_editor.py               # Interactive drag-and-resize webcam crop editor dialog
├── trainer.py                     # Pre-stream Twitch VOD GraphQL chat & webcam auto-trainer
├── youtube_uploader.py            # Chrome/Edge Playwright CDP YouTube Studio uploader & scorer
├── tiktok_uploader.py             # Chrome/Edge Playwright CDP TikTok Studio uploader & caption builder
├── ffmpeg_utils.py                # CUDA DLL loader, NVENC probe & atomic file writer
├── yunet.onnx                     # OpenCV YuNet face detection ONNX model
├── config.yaml                    # Streamer profiles, detector thresholds & YouTube settings
├── requirements.txt               # Python package dependencies
├── run.bat                        # Windows GUI launcher
├── run_cli.bat                    # Windows CLI launcher
├── calibrate_all.bat              # Windows one-click full channel calibration
├── LICENSE                        # MIT License
├── README.md                      # English documentation
└── README.ru.md                   # Russian documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites

- **OS:** Windows 10 / 11 (64-bit) or Linux
- **Python:** `3.11` or `3.12`
- **Browser:** Google Chrome or Microsoft Edge (for YouTube Studio CDP publishing)
- **GPU (Recommended):** NVIDIA RTX / GTX GPU for `Faster-Whisper` (`cuda`, `int8_float16`) and `h264_nvenc` hardware encoding (automatically falls back to CPU `libx264` / `int8` if unavailable)

### 2. Installation

```bash
git clone https://github.com/arsqwertyy/twitch-clipper-ai.git
cd twitch-clipper-ai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launching & Calibration

```bash
# Launch the Studio GUI (or double-click TwitchClipperAI.exe / run.bat)
python gui.py

# Pre-train all channels (7TV/BTTV emotes + VOD chat baselines + webcam/IRL) without test renders
python main.py --train --no-test-clip

# Start multi-channel live monitoring in the terminal
python main.py

# Run unit tests
python -m unittest discover -s tests -v
```

---

## 📺 YouTube Studio & 🎵 TikTok Studio Setup (Chrome / Edge CDP)

1. Open **Twitch Clipper AI → `⚙️ Настройки и ИИ` (Settings)** and click **`🔑 Войти в YouTube Studio (Chrome)`** (or run `python main.py --youtube-login`).
2. To enable TikTok publishing as well, click **`🔑 Войти в TikTok Studio (Chrome)`** (or run `python main.py --tiktok-login`) and sign into your TikTok account (completing any QR/2FA/CAPTCHA manually in the opened Chrome window).
3. Sessions are stored separately in `.yt_chrome_profile/` (`.yt_studio_session.json`) and `.tt_chrome_profile/` (`.tt_studio_session.json`).
   > **Security Note:** `.yt_chrome_profile/`, `.yt_studio_session.json`, `youtube_uploads.json`, `.tt_chrome_profile/`, `.tt_studio_session.json`, `tiktok_uploads.json`, and any legacy `client_secrets.json` are excluded via [`.gitignore`](.gitignore) and never leave your machine.

---

## 📜 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.
