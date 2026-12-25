import os
import subprocess
import sys
from pathlib import Path

# Если gui.py открыли через системный Python («Открыть с помощью -> Python»),
# автоматически запускаемся из виртуального окружения .venv, где стоят все нейросети и библиотеки.
_BASE_DIR = Path(__file__).resolve().parent
_VENV_PYW = _BASE_DIR / ".venv" / "Scripts" / "pythonw.exe"
if _VENV_PYW.exists() and Path(sys.executable).resolve().parent != _VENV_PYW.resolve().parent:
    subprocess.Popen([str(_VENV_PYW), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(_BASE_DIR))
    sys.exit(0)

import asyncio
import json
import queue
import random
import re
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from tkinter import filedialog, messagebox
from typing import Optional

MAX_TOP_CLIPS = 5

import customtkinter as ctk
import yaml
from PIL import Image

from ai_metadata import (
    AIMetadataEnhancer,
    DEFAULT_AI_METADATA_CFG,
    load_ai_secret_key,
    save_ai_secret_key,
)
from chat_monitor import ClipEvent, TwitchChatMonitor, WindowStats, parse_channels_list
from emote_manager import ChannelEmoteManager
from ffmpeg_utils import WIN_NO_WINDOW, atomic_write_text, get_ffmpeg_path, setup_nvidia_dlls
from publishing_utils import (
    DEFAULT_SCHEDULE_CFG,
    build_channel_analytics,
    cleanup_stale_buffer_files,
    compute_jitter_seconds,
    find_duplicate_clip_in_pool,
    get_disk_free_gb,
    seconds_until_publish_window,
)
from stream_recorder import StreamRecorder, check_channels_online_gql
from subtitle_burner import SUBTITLE_FONT_CHOICES, SubtitleGenerator
from trainer import AutoTrainer
from video_clipper import VideoClipper
from webcam_editor import WebcamEditorDialog
from tiktok_uploader import (
    DEFAULT_TIKTOK_CFG,
    TIKTOK_SETUP_HELP_TEXT,
    TikTokUploader,
    build_tiktok_caption,
    should_delete_after_multi_upload,
)
from youtube_uploader import (
    DEFAULT_YOUTUBE_CFG,
    SETUP_HELP_TEXT,
    YouTubeShortsUploader,
    build_shorts_metadata,
    compute_clip_hype_rank,
    evaluate_transcript_hype,
    parse_channel_from_filename,
    select_diverse_top_pool,
)

setup_nvidia_dlls()

if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TwitchClipperAI.Desktop.2")
    except Exception:
        pass

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Современная палитра (Twitch + TikTok Dark Studio)
COLOR_BG = "#0b0b0e"
COLOR_SIDEBAR = "#121217"
COLOR_CARD = "#181820"
COLOR_CARD_HOVER = "#20202b"
COLOR_INPUT = "#23232e"
COLOR_BORDER = "#2a2a38"
COLOR_PURPLE = "#8b44f7"
COLOR_PURPLE_HOVER = "#732ce0"
COLOR_TEAL = "#00b894"
COLOR_TEAL_HOVER = "#00997a"
COLOR_RED = "#e84118"
COLOR_RED_HOVER = "#c23616"
COLOR_GREEN = "#00e676"
COLOR_CYAN = "#00f2fe"
COLOR_YELLOW = "#fbc531"
COLOR_TEXT = "#f5f6fa"
COLOR_MUTED = "#9c9cab"

WEBCAM_LABELS_TO_CODE = {
    "🤖 Авто-поиск ИИ (лицо + рамка)": "auto",
    "↖ Слева сверху": "top_left",
    "⬅ Слева по центру": "middle_left",
    "↙ Слева снизу": "bottom_left",
    "↗ Справа сверху": "top_right",
    "➡ Справа по центру": "middle_right",
    "↘ Справа снизу": "bottom_right",
    "🚫 Без отдельной вебки": "none",
}
WEBCAM_CODE_TO_LABEL = {v: k for k, v in WEBCAM_LABELS_TO_CODE.items()}

BANNER_TIME_LABELS_TO_CODE = {
    "⏱ В середине (≤1 мин) / в середине каждой минуты (>1 мин)": "mid_per_minute",
    "🧠 Умная интрига (перед кульминацией, без обрыва слов)": "smart",
    "🎯 В середине клипа (по паузе в речи)": "middle",
    "▶ В начале клипа (на 3-й сек)": "start",
    "⏹ В конце клипа": "end",
}
BANNER_TIME_CODE_TO_LABEL = {v: k for k, v in BANNER_TIME_LABELS_TO_CODE.items()}

YT_VISIBILITY_LABELS_TO_CODE = {
    "🌍 Открытый доступ (Public)": "public",
    "🔗 Доступ по ссылке (Unlisted)": "unlisted",
    "🔒 Личное (Private)": "private",
}
YT_VISIBILITY_CODE_TO_LABEL = {v: k for k, v in YT_VISIBILITY_LABELS_TO_CODE.items()}

TT_VISIBILITY_LABELS_TO_CODE = {
    "🌍 Все (Public)": "public",
    "👥 Друзья (Friends)": "friends",
    "🔒 Только я (Private)": "private",
}
TT_VISIBILITY_CODE_TO_LABEL = {v: k for k, v in TT_VISIBILITY_LABELS_TO_CODE.items()}


class FastScrollableFrame(ctk.CTkScrollableFrame):
    """
    Ускоренный и плавный CTkScrollableFrame:
    - На Windows стандартный CTkScrollableFrame крутит всего ~20 px за щелчок колеса;
      здесь шаг ~135 px/щелчок с плавной докаткой и ускорением при быстром вращении.
    - Прокрутка работает поверх ползунков, кнопок, переключателей и карточек, не сбивая ползунки.
    """

    def __init__(self, master, *args, scroll_px_per_notch: float = 135.0, **kwargs):
        self._scroll_px_per_notch = float(scroll_px_per_notch)
        self._scroll_rem_px = 0.0
        self._scroll_anim_after_id: Optional[str] = None
        self._last_wheel_ts = 0.0
        self._wheel_streak = 0
        kwargs.setdefault("scrollbar_button_color", "#323246")
        kwargs.setdefault("scrollbar_button_hover_color", COLOR_PURPLE)
        super().__init__(master, *args, **kwargs)

    def _cancel_scroll_anim(self) -> None:
        if self._scroll_anim_after_id is not None:
            try:
                self.after_cancel(self._scroll_anim_after_id)
            except Exception:
                pass
            self._scroll_anim_after_id = None

    def _check_if_valid_scroll(self, widget) -> bool:
        try:
            if not self._parent_canvas.winfo_ismapped():
                return False
            if isinstance(widget, str):
                widget = self.nametowidget(widget)
        except Exception:
            return False

        cur = widget
        while cur is not None:
            if isinstance(cur, (ctk.CTkTextbox, tk.Text)):
                return False
            if isinstance(cur, ctk.CTkScrollableFrame) and cur is not self:
                return False
            if cur is self or cur is self._parent_canvas or cur is self._parent_frame:
                return True
            cur = getattr(cur, "master", None)
        return False

    def _step_scroll_once(self) -> bool:
        try:
            if not self.winfo_exists() or not self._parent_canvas.winfo_ismapped():
                self._scroll_rem_px = 0.0
                return False
        except Exception:
            self._scroll_rem_px = 0.0
            return False

        y0, y1 = self._parent_canvas.yview()
        if (self._scroll_rem_px < 0.0 and y0 <= 0.0) or (self._scroll_rem_px > 0.0 and y1 >= 1.0):
            self._scroll_rem_px = 0.0
            return False

        if abs(self._scroll_rem_px) <= 3.0:
            step = int(round(self._scroll_rem_px))
            self._scroll_rem_px = 0.0
        else:
            step = int(round(self._scroll_rem_px * 0.46))
            if step == 0:
                step = 1 if self._scroll_rem_px > 0.0 else -1
            self._scroll_rem_px -= float(step)

        if step != 0:
            self._parent_canvas.yview("scroll", step, "units")

        if abs(self._scroll_rem_px) >= 1.0:
            if self._scroll_anim_after_id is None:
                self._scroll_anim_after_id = self.after(10, self._tick_smooth_scroll)
            return True
        self._scroll_rem_px = 0.0
        return False

    def _tick_smooth_scroll(self) -> None:
        self._scroll_anim_after_id = None
        self._step_scroll_once()

    def _mouse_wheel_all(self, event) -> None:
        if not self._check_if_valid_scroll(event.widget):
            return

        if sys.platform.startswith("win") or sys.platform == "darwin":
            delta = float(getattr(event, "delta", 0))
            if delta == 0.0:
                return
            notches = -delta / 120.0 if sys.platform.startswith("win") else -delta
        else:
            notches = -1.0 if getattr(event, "num", 5) == 4 else 1.0

        if self._orientation == "horizontal" or (
            self._shift_pressed and self._parent_canvas.xview() != (0.0, 1.0)
        ):
            x0, x1 = self._parent_canvas.xview()
            if not (x0 <= 0.0 and x1 >= 1.0):
                px = int(round(notches * self._scroll_px_per_notch))
                if px == 0:
                    px = 1 if notches > 0 else -1
                self._parent_canvas.xview("scroll", px, "units")
            return

        y0, y1 = self._parent_canvas.yview()
        if y0 <= 0.0 and y1 >= 1.0:
            self._scroll_rem_px = 0.0
            self._cancel_scroll_anim()
            return

        now_ts = time.monotonic()
        if notches * self._scroll_rem_px < 0.0:
            self._scroll_rem_px = 0.0
            self._wheel_streak = 0
            self._cancel_scroll_anim()
        elif (now_ts - self._last_wheel_ts) < 0.14:
            self._wheel_streak = min(6, self._wheel_streak + 1)
        else:
            self._wheel_streak = 0
        self._last_wheel_ts = now_ts

        accel = 1.0 + 0.20 * self._wheel_streak
        self._scroll_rem_px = max(
            -1600.0,
            min(1600.0, self._scroll_rem_px + notches * self._scroll_px_per_notch * accel),
        )
        self._step_scroll_once()

    def scroll_to_top(self) -> None:
        self._scroll_rem_px = 0.0
        self._cancel_scroll_anim()
        self._parent_canvas.yview_moveto(0.0)

    def scroll_to_widget(self, target: tk.Widget) -> None:
        self._scroll_rem_px = 0.0
        self._cancel_scroll_anim()
        self._parent_canvas.update_idletasks()
        bbox = self._parent_canvas.bbox("all")
        if not bbox:
            return
        total_h = max(1, bbox[3] - bbox[1])
        y = 0
        cur: Optional[tk.Misc] = target
        while cur is not None and cur is not self:
            y += cur.winfo_y()
            cur = cur.master
        frac = max(0.0, min(1.0, float(max(0, y - 8)) / float(total_h)))
        self._parent_canvas.yview_moveto(frac)


class TwitchClipperApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Twitch Clipper AI — Авто-нарезка в TikTok 9:16 (RTX + Faster-Whisper)")
        self.geometry("1280x860")
        self.minsize(1060, 700)
        self.configure(fg_color=COLOR_BG)
        self.base_dir = Path(__file__).resolve().parent
        self._apply_window_icon()
        self.after(250, self._apply_window_icon)
        self.config_path = self.base_dir / "config.yaml"
        self.cfg = self._load_config()

        initial_raw = self.cfg.get("channels") or self.cfg.get("channel") or []
        self.channels: list[str] = parse_channels_list(initial_raw)

        # Состояние фонового движка
        self.is_running = False
        self.is_training = False
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.recorders: dict[str, StreamRecorder] = {}
        self.chat_monitors: dict[str, TwitchChatMonitor] = {}
        self.clipper: Optional[VideoClipper] = None
        self.sub_generator: Optional[SubtitleGenerator] = None
        self.clip_queue: Optional[asyncio.Queue[tuple[StreamRecorder, ClipEvent]]] = None

        # История графика и живые метрики по каналам
        self.chart_history_by_channel: dict[str, list[tuple[float, float, bool]]] = {}
        self.selected_chart_channel: str = self.channels[0] if self.channels else ""
        self.channel_live_state: dict[str, str] = {}
        self.channel_game_state: dict[str, str] = {}
        self.channel_chat_state: dict[str, str] = {}
        self.channel_hype_ratio: dict[str, float] = {}
        self._online_check_busy: bool = False
        self._last_online_check_ts: float = 0.0
        self._last_buffer_cleanup_ts: float = 0.0
        self._low_disk_warned: bool = False

        # Кэш превью-картинок для галереи клипов и виджетов карточек
        self._thumb_cache: dict[str, ctk.CTkImage] = {}
        self._pending_thumbs: set[str] = set()
        self._placeholder_thumb = ctk.CTkImage(
            light_image=Image.new("RGB", (76, 135), (20, 20, 28)),
            dark_image=Image.new("RGB", (76, 135), (20, 20, 28)),
            size=(76, 135),
        )
        self._rendered_cards_state: Optional[tuple] = None
        self._card_widgets: dict[str, dict[str, ctk.CTkLabel]] = {}
        self._log_autoscroll: bool = True
        self._log_important_only: bool = False
        self._save_flash_after_id: Optional[str] = None

        # Менеджер эмоутов 7TV / BTTV для всех стримеров
        self.emote_mgr = ChannelEmoteManager(self.base_dir)

        # Авто-загрузчики в YouTube Shorts и TikTok (единый непрерывный ТОП-5 пул)
        self.yt_uploader = YouTubeShortsUploader(self.base_dir, self.cfg.get("youtube"))
        self.tt_uploader = TikTokUploader(self.base_dir, self.cfg.get("tiktok"))
        self.ai_enhancer = AIMetadataEnhancer(self.cfg.get("ai_metadata"), base_dir=self.base_dir)
        self._yt_cond = threading.Condition()
        self._yt_manual_jobs: list[dict] = []
        self._yt_candidates_pool: list[dict] = []
        self._yt_round_deadline_ts: float = 0.0
        self._top_pool_path = self.base_dir / "buffer" / "_top5_pool.json"
        self._yt_busy = False
        self._yt_uploading = False
        self._tt_busy = False
        self._tt_uploading = False
        self._uploading_platform = ""
        self._yt_worker_thread: Optional[threading.Thread] = None
        self._last_global_clip_ts: float = 0.0
        self._load_top_pool_state()

        self._setup_clipboard_bindings()
        self._build_layout()

        self.show_page("dashboard")
        self.refresh_streamers_cards()
        self.refresh_clips_gallery()
        if bool(self.yt_uploader.cfg.get("enabled", False)) and not self.yt_uploader.is_logged_in_cached():
            with self._yt_cond:
                pool_cnt = sum(1 for j in self._yt_candidates_pool if Path(j["video_path"]).exists())
            wait_note = f" (в ТОП-5 уже ждут выгрузки {pool_cnt} клип(ов))" if pool_cnt > 0 else ""
            if self.yt_uploader.has_saved_profile():
                self.append_log(
                    f"⚠️📺 Авто-выкладка YouTube на паузе: требуется повторный вход в YouTube Studio! "
                    f"Откройте «⚙️ Настройки и ИИ» и нажмите «🔑 Войти в YouTube Studio (Chrome)»{wait_note}.",
                    "spike",
                )
            else:
                self.append_log(
                    f"⚠️📺 Сессия YouTube Studio ещё не подключена — откройте «⚙️ Настройки и ИИ» и нажмите "
                    f"«🔑 Войти в YouTube Studio (Chrome)»{wait_note}.",
                    "warn",
                )
        if bool(self.tt_uploader.cfg.get("enabled", False)) and not self.tt_uploader.is_logged_in_cached():
            if self.tt_uploader.has_saved_profile():
                self.append_log(
                    "⚠️🎵 Авто-выкладка TikTok на паузе: требуется повторный вход в TikTok Studio! "
                    "Откройте «⚙️ Настройки и ИИ» и нажмите «🔑 Войти в TikTok Studio (Chrome)».",
                    "warn",
                )
            else:
                self.append_log(
                    "⚠️🎵 Сессия TikTok Studio ещё не подключена — откройте «⚙️ Настройки и ИИ» и нажмите "
                    "«🔑 Войти в TikTok Studio (Chrome)».",
                    "warn",
                )
        # Запускаем фоновые потоки только ПОСЛЕ создания всего UI и старта mainloop()
        self.after(600, self._start_background_workers)
        self.after(2500, self._periodic_ui_tick)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _apply_window_icon(self) -> None:
        icon_path = self.base_dir / "assets" / "app_icon.ico"
        if not icon_path.exists():
            return
        try:
            self.iconbitmap(default=str(icon_path))
        except Exception:
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

    def _ui_call(self, fn) -> None:
        def _safe() -> None:
            try:
                if self.winfo_exists():
                    fn()
            except (RuntimeError, tk.TclError):
                pass

        try:
            self.after(0, _safe)
        except (RuntimeError, tk.TclError):
            pass

    def _bg_buffer_hygiene(self) -> None:
        try:
            buf_dir = self.base_dir / self.cfg.get("paths", {}).get("buffer_dir", "buffer")
            clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
            cleaned_cnt, freed_b = cleanup_stale_buffer_files(buf_dir)
            self._last_buffer_cleanup_ts = time.time()
            if cleaned_cnt > 0:
                self.append_log(
                    f"🧹 Очищены зависшие временные файлы buffer/: {cleaned_cnt} шт. ({freed_b / (1024 * 1024):.1f} МБ).",
                    "muted",
                )
            free_gb = get_disk_free_gb(clips_dir)
            if 0.0 <= free_gb < 5.0 and not self._low_disk_warned:
                self._low_disk_warned = True
                self.append_log(
                    f"⚠️ Мало свободного места на диске: {free_gb:.1f} ГБ! Освободите место для стабильной записи и рендера.",
                    "warn",
                )
        except Exception:
            pass

    def _start_background_workers(self) -> None:
        if self._yt_worker_thread is None or not self._yt_worker_thread.is_alive():
            self._yt_worker_thread = threading.Thread(target=self._yt_worker_loop, daemon=True)
            self._yt_worker_thread.start()
        threading.Thread(target=self._bg_sync_emotes, args=(list(self.channels),), daemon=True).start()
        threading.Thread(target=self._bg_buffer_hygiene, daemon=True).start()
        self._refresh_online_status_async(manual=False)

    def _load_config(self) -> dict:
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _save_config_dict(self, data: dict) -> None:
        dumped = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        atomic_write_text(self.config_path, dumped, encoding="utf-8")

    # =================== БУФЕР ОБМЕНА (РУССКАЯ/АНГЛ РАСКЛАДКА + ПКМ) ===================

    def _setup_clipboard_bindings(self) -> None:
        def _on_ctrl_key(event: tk.Event) -> Optional[str]:
            widget = event.widget
            if event.keycode == 83 or event.keysym.lower() == "s":
                self._quick_save_settings()
                return "break"
            if not isinstance(widget, (tk.Entry, tk.Text)):
                if event.keysym == "1" or event.keycode == 49:
                    self.show_page("dashboard")
                    return "break"
                if event.keysym == "2" or event.keycode == 50:
                    self.show_page("clips")
                    return "break"
                if event.keysym == "3" or event.keycode == 51:
                    self.show_page("settings")
                    return "break"
                return None
            if event.keysym.lower() in ("v", "c", "x", "a"):
                return None
            if event.keycode == 86:
                self._paste_to_tk_widget(widget)
                return "break"
            if event.keycode == 67:
                widget.event_generate("<<Copy>>")
                return "break"
            if event.keycode == 88:
                widget.event_generate("<<Cut>>")
                return "break"
            if event.keycode == 65:
                if isinstance(widget, tk.Text):
                    widget.tag_add("sel", "1.0", "end")
                else:
                    widget.selection_range(0, "end")
                return "break"
            return None

        self.bind_all("<Control-KeyPress>", _on_ctrl_key, add="+")

        self._ctx_menu = tk.Menu(
            self,
            tearoff=0,
            bg=COLOR_CARD,
            fg=COLOR_TEXT,
            activebackground=COLOR_PURPLE,
            activeforeground="#ffffff",
            font=("Segoe UI", 10),
        )

        def _show_ctx_menu(event: tk.Event) -> None:
            widget = event.widget
            if not isinstance(widget, (tk.Entry, tk.Text)):
                return
            widget.focus_set()
            self._ctx_menu.delete(0, "end")
            self._ctx_menu.add_command(
                label="📋 Вставить", command=lambda: self._paste_to_tk_widget(widget)
            )
            self._ctx_menu.add_command(
                label="📄 Копировать", command=lambda: widget.event_generate("<<Copy>>")
            )
            if isinstance(widget, tk.Entry):
                self._ctx_menu.add_command(
                    label="✂️ Вырезать", command=lambda: widget.event_generate("<<Cut>>")
                )
                self._ctx_menu.add_separator()
                self._ctx_menu.add_command(
                    label="🧹 Очистить", command=lambda: widget.delete(0, "end")
                )
            self._ctx_menu.tk_popup(event.x_root, event.y_root)

        self.bind_all("<Button-3>", _show_ctx_menu, add="+")

    def _paste_to_tk_widget(self, widget: tk.Widget) -> None:
        try:
            text = self.clipboard_get().strip()
        except tk.TclError:
            return
        if not text:
            return
        if isinstance(widget, tk.Entry):
            try:
                if widget.selection_present():
                    widget.delete("sel.first", "sel.last")
            except tk.TclError:
                pass
            widget.insert("insert", text)
            if widget is self.channel_entry._entry:
                self.after(80, self.add_channels_from_entry)
        else:
            widget.event_generate("<<Paste>>")

    def paste_and_add_streamer(self) -> None:
        try:
            text = self.clipboard_get().strip()
        except tk.TclError:
            return
        if not text:
            return
        self.channel_entry.delete(0, "end")
        self.channel_entry.insert(0, text)
        self.add_channels_from_entry()

    # =================== ПОСТРОЕНИЕ СОВРЕМЕННОГО ИНТЕРФЕЙСА ===================

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- ЛЕВЫЙ САЙДБАР ----------------
        self.sidebar = ctk.CTkFrame(self, width=265, corner_radius=0, fg_color=COLOR_SIDEBAR)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        # Логотип
        logo_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        logo_frame.pack(fill="x", padx=20, pady=(22, 18))
        ctk.CTkLabel(
            logo_frame,
            text="⚡ TWITCH CLIPPER",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=COLOR_TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            logo_frame,
            text="TikTok 9:16 • ИИ Вебка • Whisper RTX",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", pady=(2, 0))

        # Навигационные кнопки
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("dashboard", "📡  Стримеры и Эфир"),
            ("clips", "🎬  Галерея клипов"),
            ("settings", "⚙️  Настройки и ИИ"),
        ]
        for key, label in nav_items:
            btn = ctk.CTkButton(
                self.sidebar,
                text=label,
                anchor="w",
                height=44,
                corner_radius=10,
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                fg_color="transparent",
                text_color=COLOR_TEXT,
                hover_color=COLOR_CARD_HOVER,
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=14, pady=4)
            self.nav_buttons[key] = btn

        # Разделитель
        ctk.CTkFrame(self.sidebar, height=1, fg_color=COLOR_BORDER).pack(fill="x", padx=18, pady=14)

        # Блок быстрых сводок в сайдбаре
        stats_card = ctk.CTkFrame(self.sidebar, corner_radius=12, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        stats_card.pack(fill="x", padx=14, pady=(0, 14))

        self.sb_streamers_lbl = ctk.CTkLabel(
            stats_card,
            text="Стримеров: 0 (Онлайн: 0)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLOR_TEXT,
        )
        self.sb_streamers_lbl.pack(anchor="w", padx=12, pady=(10, 2))

        self.sb_trained_lbl = ctk.CTkLabel(
            stats_card,
            text="Обучено профилей: 0",
            font=ctk.CTkFont(size=12),
            text_color=COLOR_MUTED,
        )
        self.sb_trained_lbl.pack(anchor="w", padx=12, pady=(0, 4))

        self.sb_yt_lbl = ctk.CTkLabel(
            stats_card,
            text="📺 YouTube: проверка...",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_MUTED,
        )
        self.sb_yt_lbl.pack(anchor="w", padx=12, pady=(0, 2))

        self.sb_tt_lbl = ctk.CTkLabel(
            stats_card,
            text="🎵 TikTok: проверка...",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_MUTED,
        )
        self.sb_tt_lbl.pack(anchor="w", padx=12, pady=(0, 2))

        self.sb_timer_lbl = ctk.CTkLabel(
            stats_card,
            text="⚪ Очередь ТОП-5 пуста",
            font=ctk.CTkFont(size=11),
            text_color=COLOR_MUTED,
        )
        self.sb_timer_lbl.pack(anchor="w", padx=12, pady=(0, 6))

        self.sb_gpu_lbl = ctk.CTkLabel(
            stats_card,
            text="⚡ RTX 4050 CUDA + NVENC",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_CYAN,
        )
        self.sb_gpu_lbl.pack(anchor="w", padx=12, pady=(0, 10))

        # Кнопки главных действий внизу сайдбара
        bottom_box = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        bottom_box.pack(side="bottom", fill="x", padx=14, pady=16)

        self.train_btn = ctk.CTkButton(
            bottom_box,
            text="🧠 Обучить и Тест (до стрима)",
            height=44,
            corner_radius=10,
            fg_color=COLOR_TEAL,
            hover_color=COLOR_TEAL_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_prestream_training,
        )
        self.train_btn.pack(fill="x", pady=(0, 8))

        self.start_btn = ctk.CTkButton(
            bottom_box,
            text="▶ ЗАПУСТИТЬ МОНИТОРИНГ",
            height=48,
            corner_radius=10,
            fg_color=COLOR_PURPLE,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.toggle_monitoring,
        )
        self.start_btn.pack(fill="x", pady=(0, 8))

        self.manual_clip_btn = ctk.CTkButton(
            bottom_box,
            text="✂️ Сделать клип сейчас (30с)",
            height=38,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=13),
            state="disabled",
            command=self.trigger_manual_clip,
        )
        self.manual_clip_btn.pack(fill="x", pady=(0, 6))

        ctk.CTkButton(
            bottom_box,
            text="📂 Открыть папку с клипами",
            height=36,
            corner_radius=10,
            fg_color="transparent",
            border_width=1,
            border_color=COLOR_BORDER,
            hover_color=COLOR_CARD_HOVER,
            font=ctk.CTkFont(size=12),
            command=self.open_clips_folder,
        ).pack(fill="x")

        # ---------------- ПРАВАЯ ОСНОВНАЯ ОБЛАСТЬ ----------------
        self.main_area = ctk.CTkFrame(self, corner_radius=0, fg_color=COLOR_BG)
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=18, pady=16)
        self.main_area.grid_columnconfigure(0, weight=1)
        self.main_area.grid_rowconfigure(0, weight=1)

        self.pages: dict[str, ctk.CTkFrame] = {
            "dashboard": ctk.CTkFrame(self.main_area, fg_color="transparent"),
            "clips": ctk.CTkFrame(self.main_area, fg_color="transparent"),
            "settings": ctk.CTkFrame(self.main_area, fg_color="transparent"),
        }

        self._build_dashboard_page(self.pages["dashboard"])
        self._build_clips_page(self.pages["clips"])
        self._build_settings_page(self.pages["settings"])

    def show_page(self, page_key: str) -> None:
        for k, frame in self.pages.items():
            if k == page_key:
                frame.grid(row=0, column=0, sticky="nsew")
            else:
                frame.grid_forget()

        for k, btn in self.nav_buttons.items():
            if k == page_key:
                btn.configure(fg_color=COLOR_PURPLE, text_color="#ffffff")
            else:
                btn.configure(fg_color="transparent", text_color=COLOR_TEXT)

        if page_key == "clips":
            self.refresh_clips_gallery()

    # =================== СТРАНИЦА 1: СТРИМЕРЫ И ЭФИР ===================

    def _build_dashboard_page(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=3)
        parent.grid_rowconfigure(2, weight=0)
        parent.grid_rowconfigure(3, weight=2)

        # 1. Панель быстрого добавления стримеров
        add_card = ctk.CTkFrame(parent, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        add_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        inner_add = ctk.CTkFrame(add_card, fg_color="transparent")
        inner_add.pack(fill="x", padx=16, pady=10)

        self.channel_entry = ctk.CTkEntry(
            inner_add,
            placeholder_text="Введите ник или ссылку на Twitch (можно несколько через запятую)...",
            height=38,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            font=ctk.CTkFont(size=14),
        )
        self.channel_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.channel_entry._entry.bind("<Return>", lambda _e: self.add_channels_from_entry())
        self.channel_entry._entry.bind("<<Paste>>", lambda _e: self.after(80, self.add_channels_from_entry))

        ctk.CTkButton(
            inner_add,
            text="📋 Вставить из буфера",
            height=38,
            width=165,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.paste_and_add_streamer,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            inner_add,
            text="+ Добавить",
            height=38,
            width=115,
            corner_radius=10,
            fg_color=COLOR_PURPLE,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.add_channels_from_entry,
        ).pack(side="left", padx=(0, 14))

        ctk.CTkLabel(inner_add, text="Качество:", font=ctk.CTkFont(size=13), text_color=COLOR_MUTED).pack(
            side="left", padx=(0, 6)
        )
        self.quality_var = ctk.StringVar(value=str(self.cfg.get("stream", {}).get("quality", "best")))
        self.quality_menu = ctk.CTkOptionMenu(
            inner_add,
            variable=self.quality_var,
            values=["best", "1080p60", "720p60", "720p", "480p"],
            width=110,
            height=38,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
            command=lambda _v: self.save_settings_from_ui(silent=True),
        )
        self.quality_menu.pack(side="left")

        # 2. Секция карточек стримеров
        streamers_card = ctk.CTkFrame(parent, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        streamers_card.grid(row=1, column=0, sticky="nsew", pady=(0, 10))

        s_hdr = ctk.CTkFrame(streamers_card, fg_color="transparent")
        s_hdr.pack(fill="x", padx=16, pady=(8, 4))
        ctk.CTkLabel(
            s_hdr,
            text="🎯 Отслеживаемые стримеры",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_TEXT,
        ).pack(side="left", padx=(0, 10))

        self.streamer_search_entry = ctk.CTkEntry(
            s_hdr,
            placeholder_text="🔍 Поиск канала...",
            width=165,
            height=28,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            font=ctk.CTkFont(size=12),
        )
        self.streamer_search_entry.pack(side="left", padx=(0, 6))
        self.streamer_search_entry._entry.bind("<KeyRelease>", lambda _e: self.refresh_streamers_cards())
        self.streamer_search_entry._entry.bind("<FocusOut>", lambda _e: self.after(20, self.refresh_streamers_cards))
        self.streamer_search_entry._entry.bind("<<Paste>>", lambda _e: self.after(20, self.refresh_streamers_cards))

        self.streamer_filter_seg = ctk.CTkSegmentedButton(
            s_hdr,
            values=["Все", "🟢 Онлайн"],
            height=28,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            selected_color=COLOR_PURPLE,
            selected_hover_color=COLOR_PURPLE_HOVER,
            unselected_color=COLOR_INPUT,
            unselected_hover_color=COLOR_CARD_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_streamer_filter_change,
        )
        self.streamer_filter_seg.set("Все")
        self.streamer_filter_seg.pack(side="left", padx=(0, 6))

        self.refresh_online_btn = ctk.CTkButton(
            s_hdr,
            text="🔄 Онлайн",
            width=88,
            height=28,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            hover_color=COLOR_TEAL_HOVER,
            text_color=COLOR_CYAN,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._refresh_online_status_async(manual=True),
        )
        self.refresh_online_btn.pack(side="left", padx=(0, 8))

        self.make_test_clip_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            s_hdr,
            text="Пробный клип при обучении",
            variable=self.make_test_clip_var,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=12),
        ).pack(side="right")

        self.streamers_scroll = FastScrollableFrame(
            streamers_card, height=240, corner_radius=10, fg_color="#13131a", scroll_px_per_notch=135.0
        )
        self.streamers_scroll.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        # 3. Живой график хайпа выбранного стримера
        chart_card = ctk.CTkFrame(parent, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        chart_card.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        c_hdr = ctk.CTkFrame(chart_card, fg_color="transparent")
        c_hdr.pack(fill="x", padx=16, pady=(8, 2))
        self.chart_title_lbl = ctk.CTkLabel(
            c_hdr,
            text="📈 Живой график скорости чата (столбик = 10 сек, красный = ВЗРЫВ ЧАТА)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLOR_TEXT,
        )
        self.chart_title_lbl.pack(side="left")

        self.top_msg_lbl = ctk.CTkLabel(
            c_hdr,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_YELLOW,
        )
        self.top_msg_lbl.pack(side="right")

        self.chart_canvas = tk.Canvas(chart_card, bg="#121218", height=96, highlightthickness=0)
        self.chart_canvas.pack(fill="x", padx=14, pady=(2, 10))
        self.chart_canvas.bind("<Configure>", lambda _e: self._draw_chart())

        # 4. Журнал событий внизу
        log_card = ctk.CTkFrame(parent, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        log_card.grid(row=3, column=0, sticky="nsew")

        log_hdr = ctk.CTkFrame(log_card, fg_color="transparent")
        log_hdr.pack(fill="x", padx=16, pady=(8, 4))

        ctk.CTkLabel(
            log_hdr,
            text="📋 Журнал работы в реальном времени",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLOR_MUTED,
        ).pack(side="left")

        ctk.CTkButton(
            log_hdr,
            text="🧹 Очистить",
            width=88,
            height=26,
            corner_radius=7,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=11),
            command=self._clear_log,
        ).pack(side="right", padx=(6, 0))

        self.log_autoscroll_btn = ctk.CTkButton(
            log_hdr,
            text="⬇ Автопрокрутка",
            width=128,
            height=26,
            corner_radius=7,
            fg_color=COLOR_INPUT,
            hover_color=COLOR_PURPLE_HOVER,
            text_color=COLOR_CYAN,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._scroll_log_to_bottom,
        )
        self.log_autoscroll_btn.pack(side="right", padx=(6, 0))

        self.log_filter_seg = ctk.CTkSegmentedButton(
            log_hdr,
            values=["Все события", "🔥 Только важное"],
            height=26,
            corner_radius=7,
            fg_color=COLOR_INPUT,
            selected_color=COLOR_PURPLE,
            selected_hover_color=COLOR_PURPLE_HOVER,
            unselected_color=COLOR_INPUT,
            unselected_hover_color=COLOR_CARD_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._on_log_filter_change,
        )
        self.log_filter_seg.set("Все события")
        self.log_filter_seg.pack(side="right")

        log_wrap = ctk.CTkFrame(log_card, fg_color="#121218", corner_radius=8)
        log_wrap.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        log_wrap.grid_columnconfigure(0, weight=1)
        log_wrap.grid_rowconfigure(0, weight=1)

        self._log_inserting = False
        self.log_text = tk.Text(
            log_wrap,
            bg="#121218",
            fg=COLOR_TEXT,
            insertbackground=COLOR_TEXT,
            relief="flat",
            font=("Consolas", 10),
            wrap="word",
            state="disabled",
            padx=10,
            pady=8,
            highlightthickness=0,
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        self.log_scrollbar = ctk.CTkScrollbar(
            log_wrap,
            orientation="vertical",
            command=self.log_text.yview,
            button_color="#323246",
            button_hover_color=COLOR_PURPLE,
        )
        self.log_scrollbar.grid(row=0, column=1, sticky="ns", padx=(2, 2), pady=4)
        self.log_text.configure(yscrollcommand=self._on_log_yscroll)
        self.log_text.bind("<MouseWheel>", self._on_log_mousewheel)
        if "linux" in sys.platform:
            self.log_text.bind("<Button-4>", self._on_log_mousewheel)
            self.log_text.bind("<Button-5>", self._on_log_mousewheel)

        self.log_text.tag_config("info", foreground=COLOR_TEXT)
        self.log_text.tag_config("muted", foreground=COLOR_MUTED, elide=False)
        self.log_text.tag_config("success", foreground=COLOR_GREEN)
        self.log_text.tag_config("warn", foreground=COLOR_YELLOW)
        self.log_text.tag_config("spike", foreground="#ff5252")
        self.log_text.tag_config("cyan", foreground=COLOR_CYAN)

        self.append_log("Готово к работе! Добавьте стримеров сверху или нажмите «🧠 Обучить и Тест (до стрима)».", "cyan")

    # =================== СТРАНИЦА 2: ВИЗУАЛЬНАЯ ГАЛЕРЕЯ КЛИПОВ ===================

    def _build_clips_page(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)

        top_bar = ctk.CTkFrame(parent, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        top_bar.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        t_in = ctk.CTkFrame(top_bar, fg_color="transparent")
        t_in.pack(fill="x", padx=16, pady=12)

        self.gallery_title_lbl = ctk.CTkLabel(
            t_in,
            text="🎬 Готовые вертикальные клипы TikTok 9:16",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=COLOR_TEXT,
        )
        self.gallery_title_lbl.pack(side="left")

        ctk.CTkButton(
            t_in,
            text="📂 Открыть папку clips",
            height=36,
            corner_radius=10,
            fg_color=COLOR_PURPLE,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.open_clips_folder,
        ).pack(side="right", padx=(8, 0))

        self.publish_top1_btn = ctk.CTkButton(
            t_in,
            text="🚀 Выложить №1 сейчас",
            height=36,
            corner_radius=10,
            fg_color="#c4302b",
            hover_color="#e53935",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.publish_top1_now,
        )
        self.publish_top1_btn.pack(side="right", padx=(8, 0))

        ctk.CTkButton(
            t_in,
            text="📊 Статистика",
            height=36,
            corner_radius=10,
            fg_color="#232336",
            hover_color=COLOR_PURPLE,
            text_color=COLOR_CYAN,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._open_channel_analytics_dialog,
        ).pack(side="right", padx=(8, 0))

        ctk.CTkButton(
            t_in,
            text="🔄 Обновить галерею",
            height=36,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=13),
            command=self.refresh_clips_gallery,
        ).pack(side="right")

        self.clips_scroll = FastScrollableFrame(
            parent,
            corner_radius=14,
            fg_color=COLOR_CARD,
            border_width=1,
            border_color=COLOR_BORDER,
            scroll_px_per_notch=145.0,
        )
        self.clips_scroll.grid(row=1, column=0, sticky="nsew")

    # =================== СТРАНИЦА 3: НАСТРОЙКИ С ПОЛЗУНКАМИ ===================

    def _build_settings_page(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=1)

        nav_bar = ctk.CTkFrame(
            parent, corner_radius=12, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER
        )
        nav_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        nav_in = ctk.CTkFrame(nav_bar, fg_color="transparent")
        nav_in.pack(fill="x", padx=12, pady=8)

        self.settings_scroll = FastScrollableFrame(
            parent,
            corner_radius=14,
            fg_color=COLOR_CARD,
            border_width=1,
            border_color=COLOR_BORDER,
            scroll_px_per_notch=145.0,
        )
        self.settings_scroll.grid(row=1, column=0, sticky="nsew")
        scroll = self.settings_scroll
        scroll.grid_columnconfigure(0, weight=1)
        scroll.grid_columnconfigure(1, weight=1)

        det = self.cfg.get("detector", {})
        vid = self.cfg.get("video", {})
        sub = self.cfg.get("subtitles", {})

        # Левая карточка: Детектор чата и тайминги клипа
        left_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=10)

        ctk.CTkLabel(
            left_box,
            text="🔥 Детектор хайпа и длина клипов",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", padx=16, pady=(14, 10))

        self.z_val = float(det.get("z_score_threshold", 3.8))
        self.min_viral_val = float(det.get("min_viral_score", 62.0))
        self.pre_val = float(det.get("pre_roll_seconds", 16))
        self.post_val = float(det.get("post_roll_seconds", 8))
        self.max_clip_val = float(det.get("max_clip_seconds", 60))
        self.cooldown_val = float(det.get("cooldown_seconds", 480))
        self.global_cooldown_val = float(det.get("global_cooldown_seconds", 360))
        self.min_msgs_val = int(det.get("min_messages_in_window", 14))
        self.min_users_val = int(det.get("min_unique_chatters", 11))

        self.slider_z = self._add_slider_control(
            left_box,
            title="Порог взрыва чата (Z-score)",
            subtitle="3.6–4.2 = только самые яркие и разрывные моменты без проходняка",
            from_=2.0,
            to=5.5,
            initial=max(2.0, min(5.5, self.z_val)),
            fmt="{:.2f}",
        )
        self.slider_min_viral = self._add_slider_control(
            left_box,
            title="Мин. рейтинг интересности клипа (фильтр отбора)",
            subtitle="60–75 = резать только действительно сильные моменты (меньше мусора)",
            from_=30.0,
            to=90.0,
            initial=max(30.0, min(90.0, self.min_viral_val)),
            fmt="{:.0f}/100",
        )
        self.slider_pre = self._add_slider_control(
            left_box,
            title="Захват видео ДО реакции чата (Pre-roll)",
            subtitle="Чат реагирует с задержкой — берем секунды перед взрывом чата",
            from_=10.0,
            to=45.0,
            initial=self.pre_val,
            fmt="{:.0f} сек",
        )
        self.slider_post = self._add_slider_control(
            left_box,
            title="Захват видео ПОСЛЕ пика (Post-roll)",
            subtitle="Сколько секунд дописать после спада волны в чате",
            from_=5.0,
            to=30.0,
            initial=self.post_val,
            fmt="{:.0f} сек",
        )
        self.slider_max_clip = self._add_slider_control(
            left_box,
            title="Максимальная длительность клипа",
            subtitle="Если хайп в чате продолжается, клип продлевается до этого лимита",
            from_=20.0,
            to=90.0,
            initial=self.max_clip_val,
            fmt="{:.0f} сек",
        )
        self.slider_cooldown = self._add_slider_control(
            left_box,
            title="Пауза между клипами на одном канале",
            subtitle="480 сек (8 мин) = максимум 1 лучший момент со стрима за 8 минут",
            from_=60.0,
            to=900.0,
            initial=max(60.0, min(900.0, self.cooldown_val)),
            fmt="{:.0f} сек",
        )
        self.slider_global_cooldown = self._add_slider_control(
            left_box,
            title="Общая пауза между клипами (по всем каналам)",
            subtitle="360 сек (6 мин) — чтобы 9 каналов не нарезали по 5 клипов подряд (мега-хайп ≥88 пробивает)",
            from_=0.0,
            to=900.0,
            initial=max(0.0, min(900.0, self.global_cooldown_val)),
            fmt="{:.0f} сек",
        )

        # Правая карточка: Кадр TikTok 9:16, Вебкамера и Субтитры Whisper
        right_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        right_box.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=10)

        ctk.CTkLabel(
            right_box,
            text="🎬 Формат TikTok 9:16, ИИ-Вебка и Субтитры",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", padx=16, pady=(14, 10))

        # Выбор режима вебкамеры
        cam_row = ctk.CTkFrame(right_box, fg_color="transparent")
        cam_row.pack(fill="x", padx=16, pady=(4, 10))
        ctk.CTkLabel(
            cam_row, text="Расположение вебкамеры стримера:", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w")
        ctk.CTkLabel(
            cam_row,
            text="В режиме Авто ИИ сам находит лицо и рамку вебки и ставит ее в верхний блок",
            font=ctk.CTkFont(size=11),
            text_color=COLOR_MUTED,
        ).pack(anchor="w", pady=(0, 6))

        cur_cam_code = str(vid.get("webcam_position", "auto"))
        self.webcam_label_var = ctk.StringVar(
            value=WEBCAM_CODE_TO_LABEL.get(cur_cam_code, "🤖 Авто-поиск ИИ (лицо + рамка)")
        )
        ctk.CTkOptionMenu(
            cam_row,
            variable=self.webcam_label_var,
            values=list(WEBCAM_LABELS_TO_CODE.keys()),
            height=36,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        self.slider_zoom = self._add_slider_control(
            right_box,
            title="Приближение основного экрана (Zoom)",
            subtitle="1.0 = вся ширина стрима целиком, 1.35–1.45 = крупнее центр игры/видео",
            from_=1.0,
            to=1.8,
            initial=float(vid.get("center_zoom", 1.35)),
            fmt="{:.2f}x",
        )

        # Модель Whisper и язык
        w_row = ctk.CTkFrame(right_box, fg_color="transparent")
        w_row.pack(fill="x", padx=16, pady=(4, 8))
        ctk.CTkLabel(w_row, text="Модель нейросети Faster-Whisper:", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", pady=(0, 4)
        )
        self.sub_model_var = ctk.StringVar(value=str(sub.get("model_size", "large-v3-turbo")))
        ctk.CTkOptionMenu(
            w_row,
            variable=self.sub_model_var,
            values=["large-v3-turbo", "large-v3", "medium", "small"],
            height=36,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        ctk.CTkLabel(w_row, text="Шрифт субтитров:", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", pady=(8, 4)
        )
        cur_font = str(sub.get("font_name", "Segoe UI Black"))
        font_vals = list(SUBTITLE_FONT_CHOICES)
        if cur_font not in font_vals:
            font_vals.insert(0, cur_font)
        self.sub_font_var = ctk.StringVar(value=cur_font)
        ctk.CTkOptionMenu(
            w_row,
            variable=self.sub_font_var,
            values=font_vals,
            height=36,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        self.slider_fontsize = self._add_slider_control(
            right_box,
            title="Размер шрифта субтитров TikTok",
            subtitle="Крупный жирный текст с ярко-желтой подсветкой текущего слова",
            from_=48.0,
            to=96.0,
            initial=float(sub.get("font_size", 72)),
            fmt="{:.0f} px",
        )

        self.slider_words = self._add_slider_control(
            right_box,
            title="Слов одновременно на экране",
            subtitle="В стиле TikTok / Shorts лучше всего смотрится 2–4 слова",
            from_=1.0,
            to=6.0,
            initial=float(sub.get("words_per_phrase", 3)),
            fmt="{:.0f} сл.",
        )

        # Переключатели
        sw_box = ctk.CTkFrame(right_box, fg_color="transparent")
        sw_box.pack(fill="x", padx=16, pady=(6, 12))

        self.var_sub_enabled = ctk.BooleanVar(value=bool(sub.get("enabled", True)))
        ctk.CTkSwitch(
            sw_box,
            text="Вшивать динамические субтитры Faster-Whisper",
            variable=self.var_sub_enabled,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_smart_hook = ctk.BooleanVar(value=bool(sub.get("smart_hook", True)))
        ctk.CTkSwitch(
            sw_box,
            text="🎯 Умное начало клипа по фразе (Smart Hook без тишины и обрывков слов)",
            variable=self.var_smart_hook,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_audio_peaks = ctk.BooleanVar(value=bool(det.get("use_audio_peaks", True)))
        ctk.CTkSwitch(
            sw_box,
            text="🔊 Детектор пиков звука (учитывать крик и смех стримера вместе с чатом)",
            variable=self.var_audio_peaks,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_climax_zoom = ctk.BooleanVar(value=bool(vid.get("climax_zoom", True)))
        ctk.CTkSwitch(
            sw_box,
            text="🔍 Эффект приближения (Zoom-In +18%) на вебку в момент кульминации",
            variable=self.var_climax_zoom,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_use_nvenc = ctk.BooleanVar(value=bool(vid.get("use_nvenc", True)))
        ctk.CTkSwitch(
            sw_box,
            text="Ускорение рендера на видеокарте NVIDIA (h264_nvenc)",
            variable=self.var_use_nvenc,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_audio_normalize = ctk.BooleanVar(value=bool(vid.get("audio_normalize", True)))
        ctk.CTkSwitch(
            sw_box,
            text="🔊 Нормализация громкости (-14 LUFS + лимитер)",
            variable=self.var_audio_normalize,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        self.var_safe_zone = ctk.BooleanVar(value=bool(sub.get("safe_zone_margins", True)))
        ctk.CTkSwitch(
            sw_box,
            text="📐 Safe-Zone отступы субтитров (не перекрывать кнопки TikTok/Shorts)",
            variable=self.var_safe_zone,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w", pady=4)

        # Блок баннерной рекламы (на всю ширину под двумя карточками)
        ban_cfg = vid.get("banner", {}) or {}
        ban_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        ban_box.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 10))
        ban_box.grid_columnconfigure(0, weight=1)
        ban_box.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            ban_box,
            text="📢 Баннерная реклама поверх каждого клипа (видео с хромакеем / PNG)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 6))

        ban_sw_row = ctk.CTkFrame(ban_box, fg_color="transparent")
        ban_sw_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))

        self.var_banner_enabled = ctk.BooleanVar(value=bool(ban_cfg.get("enabled", False)))
        ctk.CTkSwitch(
            ban_sw_row,
            text="Вставлять баннерную рекламу в каждый клип",
            variable=self.var_banner_enabled,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(0, 18))

        self.var_banner_pause = ctk.BooleanVar(value=bool(ban_cfg.get("pause_video", True)))
        ctk.CTkSwitch(
            ban_sw_row,
            text="Стоп-кадр + только звук баннера",
            variable=self.var_banner_pause,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=12),
        ).pack(side="left", padx=(0, 14))

        self.var_banner_chromakey = ctk.BooleanVar(value=bool(ban_cfg.get("chromakey", True)))
        ctk.CTkSwitch(
            ban_sw_row,
            text="Авто-хромакей",
            variable=self.var_banner_chromakey,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=12),
        ).pack(side="left")

        ban_file_row = ctk.CTkFrame(ban_box, fg_color="transparent")
        ban_file_row.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))

        self.banner_path_entry = ctk.CTkEntry(
            ban_file_row,
            height=36,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="Путь к видео (.mp4/.mov/.webm) или картинке (.png) баннера...",
            font=ctk.CTkFont(size=12),
        )
        self.banner_path_entry.insert(0, str(ban_cfg.get("path", "")))
        self.banner_path_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            ban_file_row,
            text="📂 Выбрать файл баннера",
            height=36,
            width=185,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.pick_banner_file,
        ).pack(side="left")

        ban_left = ctk.CTkFrame(ban_box, fg_color="transparent")
        ban_left.grid(row=3, column=0, sticky="nsew", pady=(0, 8))

        ban_time_wrap = ctk.CTkFrame(ban_left, fg_color="transparent")
        ban_time_wrap.pack(fill="x", padx=16, pady=(4, 8))
        ctk.CTkLabel(ban_time_wrap, text="Момент появления баннера:", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", pady=(0, 4)
        )
        cur_ban_time = str(ban_cfg.get("position_time", "mid_per_minute"))
        self.banner_time_var = ctk.StringVar(
            value=BANNER_TIME_CODE_TO_LABEL.get(
                cur_ban_time, "⏱ В середине (≤1 мин) / в середине каждой минуты (>1 мин)"
            )
        )
        ctk.CTkOptionMenu(
            ban_time_wrap,
            variable=self.banner_time_var,
            values=list(BANNER_TIME_LABELS_TO_CODE.keys()),
            height=34,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        self.slider_banner_vol = self._add_slider_control(
            ban_left,
            title="Громкость звука баннера",
            subtitle="100% = полный звук баннера (пауза, ничего не перебивает)",
            from_=0.0,
            to=150.0,
            initial=round(float(ban_cfg.get("volume", 1.0)) * 100.0, 0),
            fmt="{:.0f}%",
        )
        self.slider_banner_speed = self._add_slider_control(
            ban_left,
            title="Скорость баннера (макс. x1.10)",
            subtitle="x1.00 = оригинал, максимум x1.10 (+10%)",
            from_=1.00,
            to=1.10,
            initial=round(max(1.0, min(1.10, float(ban_cfg.get("speed", 1.0)))), 2),
            fmt="x{:.2f}",
        )

        ban_right = ctk.CTkFrame(ban_box, fg_color="transparent")
        ban_right.grid(row=3, column=1, sticky="nsew", pady=(0, 8))

        self.slider_banner_scale = self._add_slider_control(
            ban_right,
            title="Размер баннера (ширина от кадра)",
            subtitle="85–90% = крупно по центру как на примере",
            from_=40.0,
            to=100.0,
            initial=round(float(ban_cfg.get("width_ratio", 0.88)) * 100.0, 0),
            fmt="{:.0f}%",
        )
        self.slider_banner_y = self._add_slider_control(
            ban_right,
            title="Позиция баннера по вертикали",
            subtitle="48% = ровно по центру под вебкамерой и над субтитрами",
            from_=10.0,
            to=85.0,
            initial=round(float(ban_cfg.get("pos_y", 0.48)) * 100.0, 0),
            fmt="{:.0f}%",
        )

        # Блок авто-выкладки в YouTube Shorts (через реальный браузер Google Chrome -> YouTube Studio)
        yt_cfg = dict(DEFAULT_YOUTUBE_CFG)
        yt_cfg.update(self.cfg.get("youtube") or {})

        yt_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        yt_box.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 10))
        yt_box.grid_columnconfigure(0, weight=1)
        yt_box.grid_columnconfigure(1, weight=1)

        yt_hdr = ctk.CTkFrame(yt_box, fg_color="transparent")
        yt_hdr.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(12, 6))

        ctk.CTkLabel(
            yt_hdr,
            text="📺 Авто-выкладка в YouTube Shorts (через браузер YouTube Studio)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#ff5252",
        ).pack(side="left")

        self.yt_status_lbl = ctk.CTkLabel(
            yt_hdr,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_MUTED,
        )
        self.yt_status_lbl.pack(side="right")

        yt_auth_row = ctk.CTkFrame(yt_box, fg_color="transparent")
        yt_auth_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))

        self.yt_login_btn = ctk.CTkButton(
            yt_auth_row,
            text="🔑 Войти в YouTube Studio (Chrome)",
            height=36,
            width=265,
            corner_radius=10,
            fg_color="#c4302b",
            hover_color="#e53935",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_youtube_login,
        )
        self.yt_login_btn.pack(side="left", padx=(0, 8))

        self.yt_check_btn = ctk.CTkButton(
            yt_auth_row,
            text="🔍 Проверить сессию",
            height=36,
            width=165,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.check_youtube_session,
        )
        self.yt_check_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            yt_auth_row,
            text="❓ Как подключить",
            height=36,
            width=145,
            corner_radius=10,
            fg_color="#232336",
            hover_color=COLOR_PURPLE,
            text_color=COLOR_CYAN,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.show_youtube_setup_help,
        ).pack(side="left", padx=(0, 14))

        self.var_yt_enabled = ctk.BooleanVar(
            value=bool(yt_cfg.get("enabled", True)) and bool(yt_cfg.get("auto_upload", True))
        )
        ctk.CTkSwitch(
            yt_auth_row,
            text="Авто-выкладка в фоне",
            variable=self.var_yt_enabled,
            progress_color="#c4302b",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(0, 14))

        self.var_yt_delete_after = ctk.BooleanVar(value=bool(yt_cfg.get("delete_after_upload", True)))
        ctk.CTkSwitch(
            yt_auth_row,
            text="🗑 Удалять видео с ПК после публикации",
            variable=self.var_yt_delete_after,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left")

        yt_left = ctk.CTkFrame(yt_box, fg_color="transparent")
        yt_left.grid(row=2, column=0, sticky="nsew", pady=(0, 10))

        yt_vis_wrap = ctk.CTkFrame(yt_left, fg_color="transparent")
        yt_vis_wrap.pack(fill="x", padx=16, pady=(4, 8))
        ctk.CTkLabel(yt_vis_wrap, text="Доступ при публикации:", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", pady=(0, 4)
        )
        self.yt_visibility_var = ctk.StringVar(
            value=YT_VISIBILITY_CODE_TO_LABEL.get(
                str(yt_cfg.get("visibility", "public")),
                "🌍 Открытый доступ (Public)",
            )
        )
        ctk.CTkOptionMenu(
            yt_vis_wrap,
            variable=self.yt_visibility_var,
            values=list(YT_VISIBILITY_LABELS_TO_CODE.keys()),
            height=34,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        yt_title_tags_wrap = ctk.CTkFrame(yt_left, fg_color="transparent")
        yt_title_tags_wrap.pack(fill="x", padx=16, pady=(4, 6))
        ctk.CTkLabel(
            yt_title_tags_wrap, text="Доп. хэштеги в заголовке (необязательно):", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", pady=(0, 4))
        self.yt_title_tags_entry = ctk.CTkEntry(
            yt_title_tags_wrap,
            height=34,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="Пусто = авто по видео (#стример #тема/#игра), обязательные теги отключены",
            font=ctk.CTkFont(size=12),
        )
        self.yt_title_tags_entry.insert(
            0, str(yt_cfg.get("title_hashtags", DEFAULT_YOUTUBE_CFG["title_hashtags"]))
        )
        self.yt_title_tags_entry.pack(fill="x")

        self.var_yt_auto_title = ctk.BooleanVar(value=bool(yt_cfg.get("auto_title", True)))
        ctk.CTkSwitch(
            yt_title_tags_wrap,
            text="Умное название под сюжет видео + хэштеги по теме клипа",
            variable=self.var_yt_auto_title,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(6, 2))

        self.var_yt_auto_comment = ctk.BooleanVar(value=bool(yt_cfg.get("auto_comment", True)))
        ctk.CTkSwitch(
            yt_title_tags_wrap,
            text="💬 Авто-комментарий от автора под каждым Short (для буста алгоритмов)",
            variable=self.var_yt_auto_comment,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(2, 2))

        yt_tags_wrap = ctk.CTkFrame(yt_left, fg_color="transparent")
        yt_tags_wrap.pack(fill="x", padx=16, pady=(2, 4))
        ctk.CTkLabel(
            yt_tags_wrap, text="Описание (доп. хэштеги):", font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", pady=(0, 4))
        self.yt_hashtags_entry = ctk.CTkEntry(
            yt_tags_wrap,
            height=32,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="Пусто = авто по видео (стример + игра/эмоция + #твич #shorts)",
            font=ctk.CTkFont(size=12),
        )
        self.yt_hashtags_entry.insert(0, str(yt_cfg.get("extra_hashtags", DEFAULT_YOUTUBE_CFG["extra_hashtags"])))
        self.yt_hashtags_entry.pack(fill="x")

        yt_right = ctk.CTkFrame(yt_box, fg_color="transparent")
        yt_right.grid(row=2, column=1, sticky="nsew", pady=(0, 10))

        self.slider_yt_viral = self._add_slider_control(
            yt_right,
            title="Мин. рейтинг виральности для авто-заливки",
            subtitle="0 = заливать все найденные клипы, >0 = только самые сильные",
            from_=0.0,
            to=95.0,
            initial=float(yt_cfg.get("min_viral_score", 0)),
            fmt="{:.0f}/100",
        )
        self.slider_yt_interval = self._add_slider_control(
            yt_right,
            title="Интервал публикации лучшего из ТОП-5 (раз в N мин)",
            subtitle="Клипы создаются постоянно (на ПК остаются только ТОП-5, остальные удаляются); №1 выходит раз в N мин",
            from_=0.0,
            to=360.0,
            initial=max(0.0, min(360.0, float(yt_cfg.get("min_interval_minutes", 60)))),
            fmt="{:.0f} мин",
        )
        self.slider_yt_maxday = self._add_slider_control(
            yt_right,
            title="Лимит авто-заливок в день (YouTube Shorts)",
            subtitle="После дневного лимита клипы продолжают создаваться и обновлять ТОП-5, а №1 выйдет завтра",
            from_=1.0,
            to=50.0,
            initial=max(1.0, min(50.0, float(yt_cfg.get("max_per_day", 24)))),
            fmt="{:.0f} шт/день",
        )

        self._refresh_yt_status_label()

        # Блок авто-выкладки в TikTok (через реальный браузер Google Chrome -> TikTok Studio)
        tt_cfg = dict(DEFAULT_TIKTOK_CFG)
        tt_cfg.update(self.cfg.get("tiktok") or {})

        tt_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        tt_box.grid(row=3, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 10))
        tt_box.grid_columnconfigure(0, weight=1)
        tt_box.grid_columnconfigure(1, weight=1)

        tt_hdr = ctk.CTkFrame(tt_box, fg_color="transparent")
        tt_hdr.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(12, 6))

        ctk.CTkLabel(
            tt_hdr,
            text="🎵 Авто-выкладка в TikTok (через браузер TikTok Studio)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(side="left")

        self.tt_status_lbl = ctk.CTkLabel(
            tt_hdr,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_MUTED,
        )
        self.tt_status_lbl.pack(side="right")

        tt_auth_row = ctk.CTkFrame(tt_box, fg_color="transparent")
        tt_auth_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))

        self.tt_login_btn = ctk.CTkButton(
            tt_auth_row,
            text="🔑 Войти в TikTok Studio (Chrome)",
            height=36,
            width=265,
            corner_radius=10,
            fg_color="#00838f",
            hover_color="#0097a7",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_tiktok_login,
        )
        self.tt_login_btn.pack(side="left", padx=(0, 8))

        self.tt_check_btn = ctk.CTkButton(
            tt_auth_row,
            text="🔍 Проверить сессию",
            height=36,
            width=165,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.check_tiktok_session,
        )
        self.tt_check_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            tt_auth_row,
            text="❓ Как подключить",
            height=36,
            width=145,
            corner_radius=10,
            fg_color="#232336",
            hover_color=COLOR_PURPLE,
            text_color=COLOR_CYAN,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.show_tiktok_setup_help,
        ).pack(side="left", padx=(0, 14))

        self.var_tt_enabled = ctk.BooleanVar(
            value=bool(tt_cfg.get("enabled", True)) and bool(tt_cfg.get("auto_upload", True))
        )
        ctk.CTkSwitch(
            tt_auth_row,
            text="Авто-выкладка в фоне",
            variable=self.var_tt_enabled,
            progress_color="#00acc1",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(0, 14))

        self.var_tt_delete_after = ctk.BooleanVar(value=bool(tt_cfg.get("delete_after_upload", True)))
        ctk.CTkSwitch(
            tt_auth_row,
            text="🗑 Удалять видео с ПК после публикации",
            variable=self.var_tt_delete_after,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left")

        tt_left = ctk.CTkFrame(tt_box, fg_color="transparent")
        tt_left.grid(row=2, column=0, sticky="nsew", pady=(0, 10))

        tt_vis_wrap = ctk.CTkFrame(tt_left, fg_color="transparent")
        tt_vis_wrap.pack(fill="x", padx=16, pady=(4, 8))
        ctk.CTkLabel(tt_vis_wrap, text="Кто может смотреть видео:", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", pady=(0, 4)
        )
        self.tt_visibility_var = ctk.StringVar(
            value=TT_VISIBILITY_CODE_TO_LABEL.get(
                str(tt_cfg.get("visibility", "public")),
                "🌍 Все (Public)",
            )
        )
        ctk.CTkOptionMenu(
            tt_vis_wrap,
            variable=self.tt_visibility_var,
            values=list(TT_VISIBILITY_LABELS_TO_CODE.keys()),
            height=34,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x")

        tt_cap_wrap = ctk.CTkFrame(tt_left, fg_color="transparent")
        tt_cap_wrap.pack(fill="x", padx=16, pady=(4, 6))
        self.var_tt_auto_caption = ctk.BooleanVar(value=bool(tt_cfg.get("auto_caption", True)))
        ctk.CTkSwitch(
            tt_cap_wrap,
            text="Умное описание под сюжет видео + хэштеги стримера и темы",
            variable=self.var_tt_auto_caption,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(4, 4))

        tt_tags_wrap = ctk.CTkFrame(tt_left, fg_color="transparent")
        tt_tags_wrap.pack(fill="x", padx=16, pady=(2, 4))
        ctk.CTkLabel(
            tt_tags_wrap, text="Доп. хэштеги TikTok:", font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", pady=(0, 4))
        self.tt_hashtags_entry = ctk.CTkEntry(
            tt_tags_wrap,
            height=32,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="Пусто = авто (#стример #тема/#игра #твич #рек #tiktok)",
            font=ctk.CTkFont(size=12),
        )
        self.tt_hashtags_entry.insert(0, str(tt_cfg.get("extra_hashtags", DEFAULT_TIKTOK_CFG["extra_hashtags"])))
        self.tt_hashtags_entry.pack(fill="x")

        tt_right = ctk.CTkFrame(tt_box, fg_color="transparent")
        tt_right.grid(row=2, column=1, sticky="nsew", pady=(0, 10))

        self.slider_tt_viral = self._add_slider_control(
            tt_right,
            title="Мин. рейтинг виральности для TikTok",
            subtitle="0 = заливать все клипы из ТОП-5, >0 = только самые сильные",
            from_=0.0,
            to=95.0,
            initial=float(tt_cfg.get("min_viral_score", 0)),
            fmt="{:.0f}/100",
        )
        self.slider_tt_interval = self._add_slider_control(
            tt_right,
            title="Интервал публикации в TikTok (раз в N мин)",
            subtitle="Минимальная пауза между авто-публикациями в TikTok Studio",
            from_=0.0,
            to=360.0,
            initial=max(0.0, min(360.0, float(tt_cfg.get("min_interval_minutes", 120)))),
            fmt="{:.0f} мин",
        )
        self.slider_tt_maxday = self._add_slider_control(
            tt_right,
            title="Лимит авто-заливок в день (TikTok)",
            subtitle="После достижения лимита публикации в TikTok ждут следующего дня",
            from_=1.0,
            to=50.0,
            initial=max(1.0, min(50.0, float(tt_cfg.get("max_per_day", 12)))),
            fmt="{:.0f} шт/день",
        )

        self._refresh_tt_status_label()

        # Карточка расписания (прайм-тайм) и опциональных ИИ-заголовков
        sched_cfg = dict(DEFAULT_SCHEDULE_CFG)
        sched_cfg.update(self.cfg.get("schedule") or {})
        ai_cfg = dict(DEFAULT_AI_METADATA_CFG)
        ai_cfg.update(self.cfg.get("ai_metadata") or {})

        auto_ops_box = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        auto_ops_box.grid(row=4, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 10))
        auto_ops_box.grid_columnconfigure(0, weight=1)
        auto_ops_box.grid_columnconfigure(1, weight=1)

        ops_left = ctk.CTkFrame(auto_ops_box, fg_color="transparent")
        ops_left.grid(row=0, column=0, sticky="nsew", padx=(16, 10), pady=12)

        ctk.CTkLabel(
            ops_left,
            text="🕒 Прайм-тайм расписание авто-публикаций",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", pady=(0, 6))

        self.var_sched_enabled = ctk.BooleanVar(value=bool(sched_cfg.get("enabled", False)))
        ctk.CTkSwitch(
            ops_left,
            text="Публиковать только в активное окно (тихие часы ночью)",
            variable=self.var_sched_enabled,
            progress_color=COLOR_TEAL,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 8))

        hours_vals = [f"{h:02d}:00" for h in range(24)]
        h_row = ctk.CTkFrame(ops_left, fg_color="transparent")
        h_row.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(h_row, text="С:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        sh_init = max(0, min(23, int(sched_cfg.get("start_hour", 11))))
        eh_init = max(0, min(23, int(sched_cfg.get("end_hour", 23))))
        self.sched_start_var = ctk.StringVar(value=f"{sh_init:02d}:00")
        ctk.CTkOptionMenu(
            h_row,
            variable=self.sched_start_var,
            values=hours_vals,
            width=96,
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(side="left", padx=(0, 14))
        ctk.CTkLabel(h_row, text="По:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.sched_end_var = ctk.StringVar(value=f"{eh_init:02d}:00")
        ctk.CTkOptionMenu(
            h_row,
            variable=self.sched_end_var,
            values=hours_vals,
            width=96,
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(side="left")

        self.slider_sched_jmin = self._add_slider_control(
            ops_left,
            title="Мин. джиттер к интервалу",
            subtitle="Случайное смещение, чтобы ролики не выходили ровно по секундомеру",
            from_=0.0,
            to=30.0,
            initial=float(sched_cfg.get("jitter_min_minutes", 4)),
            fmt="{:.0f} мин",
        )
        self.slider_sched_jmax = self._add_slider_control(
            ops_left,
            title="Макс. джиттер к интервалу",
            subtitle="Должен быть >= минимального джиттера",
            from_=0.0,
            to=45.0,
            initial=float(sched_cfg.get("jitter_max_minutes", 17)),
            fmt="{:.0f} мин",
        )

        ops_right = ctk.CTkFrame(auto_ops_box, fg_color="transparent")
        ops_right.grid(row=0, column=1, sticky="nsew", padx=(10, 16), pady=12)

        ctk.CTkLabel(
            ops_right,
            text="✨ ИИ-заголовки и описания (опционально)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", pady=(0, 6))

        self.var_ai_enabled = ctk.BooleanVar(value=bool(ai_cfg.get("enabled", False)))
        ctk.CTkSwitch(
            ops_right,
            text="Улучшать заголовки, описания и 1-й коммент через ИИ",
            variable=self.var_ai_enabled,
            progress_color=COLOR_PURPLE,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 8))

        ctk.CTkLabel(ops_right, text="Провайдер:", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", pady=(0, 3))
        self.ai_provider_var = ctk.StringVar(value=str(ai_cfg.get("provider", "gemini")))
        ctk.CTkOptionMenu(
            ops_right,
            variable=self.ai_provider_var,
            values=["gemini", "openai_compatible"],
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(ops_right, text="Модель:", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", pady=(0, 3))
        self.ai_model_entry = ctk.CTkEntry(
            ops_right,
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="gemini-3.5-flash-lite",
            font=ctk.CTkFont(size=12),
        )
        self.ai_model_entry.insert(0, str(ai_cfg.get("model", "gemini-3.5-flash-lite")))
        self.ai_model_entry.pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(
            ops_right,
            text="Base URL (для Ollama / OpenAI-compatible, опционально):",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 3))
        self.ai_base_url_entry = ctk.CTkEntry(
            ops_right,
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="http://127.0.0.1:11434/v1",
            font=ctk.CTkFont(size=12),
        )
        self.ai_base_url_entry.insert(0, str(ai_cfg.get("base_url", "")))
        self.ai_base_url_entry.pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(
            ops_right,
            text="API Key (или env GEMINI_API_KEY / OPENAI_API_KEY):",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 3))
        self.ai_api_key_entry = ctk.CTkEntry(
            ops_right,
            height=32,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            placeholder_text="Необязательно для локального Ollama",
            show="•",
            font=ctk.CTkFont(size=12),
        )
        self.ai_api_key_entry.insert(
            0,
            str(ai_cfg.get("api_key") or "").strip() or load_ai_secret_key(self.base_dir),
        )
        self.ai_api_key_entry.pack(fill="x", pady=(0, 2))

        # Нижний блок: Ключевые слова и кнопки сохранения
        bottom_cfg = ctk.CTkFrame(scroll, corner_radius=12, fg_color="#13131a", border_width=1, border_color=COLOR_BORDER)
        bottom_cfg.grid(row=5, column=0, columnspan=2, sticky="ew", padx=10, pady=(4, 12))

        ctk.CTkLabel(
            bottom_cfg,
            text="💬 Базовые триггерные слова чата (через запятую):",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(12, 4))

        kws = ", ".join(str(x) for x in det.get("hype_keywords", []))
        self.keywords_entry = ctk.CTkEntry(
            bottom_cfg,
            height=38,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            border_color=COLOR_BORDER,
            font=ctk.CTkFont(size=13),
        )
        self.keywords_entry.insert(0, kws)
        self.keywords_entry.pack(fill="x", padx=16, pady=(0, 12))

        b_row = ctk.CTkFrame(bottom_cfg, fg_color="transparent")
        b_row.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkButton(
            b_row,
            text="💾 Сохранить все настройки",
            height=42,
            width=220,
            corner_radius=10,
            fg_color=COLOR_PURPLE,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._quick_save_settings,
        ).pack(side="left", padx=(0, 12))

        ctk.CTkButton(
            b_row,
            text="🧹 Сбросить обученные профили каналов",
            height=42,
            width=260,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#38252a",
            text_color="#ff7675",
            font=ctk.CTkFont(size=13),
            command=self.reset_learned_profiles,
        ).pack(side="left")

        # Закреплённая навигация по разделам и быстрая кнопка сохранения (вверху страницы настроек)
        for sec_title, sec_widget in (
            ("🔥 Детектор", left_box),
            ("🎬 Видео и субтитры", right_box),
            ("📢 Баннер", ban_box),
            ("📺 YouTube Studio", yt_box),
            ("🎵 TikTok Studio", tt_box),
            ("🕒 Расписание и ИИ", auto_ops_box),
            ("💬 Триггеры", bottom_cfg),
        ):
            ctk.CTkButton(
                nav_in,
                text=sec_title,
                height=32,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color=COLOR_CARD_HOVER,
                font=ctk.CTkFont(size=12, weight="bold"),
                command=lambda w=sec_widget: self.settings_scroll.scroll_to_widget(w),
            ).pack(side="left", padx=(0, 6))

        self.top_save_btn = ctk.CTkButton(
            nav_in,
            text="💾 Сохранить настройки (Ctrl+S)",
            height=34,
            corner_radius=8,
            fg_color=COLOR_PURPLE,
            hover_color=COLOR_PURPLE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._quick_save_settings,
        )
        self.top_save_btn.pack(side="right")

    def _quick_save_settings(self) -> None:
        if not self.save_settings_from_ui(silent=False):
            return
        if hasattr(self, "top_save_btn") and self.top_save_btn.winfo_exists():
            if self._save_flash_after_id is not None:
                try:
                    self.after_cancel(self._save_flash_after_id)
                except Exception:
                    pass
                self._save_flash_after_id = None
            self.top_save_btn.configure(
                text="✅ Сохранено!",
                fg_color=COLOR_TEAL,
                hover_color=COLOR_TEAL_HOVER,
            )

            def _restore_btn() -> None:
                self._save_flash_after_id = None
                try:
                    if hasattr(self, "top_save_btn") and self.top_save_btn.winfo_exists():
                        self.top_save_btn.configure(
                            text="💾 Сохранить настройки (Ctrl+S)",
                            fg_color=COLOR_PURPLE,
                            hover_color=COLOR_PURPLE_HOVER,
                        )
                except Exception:
                    pass

            self._save_flash_after_id = self.after(1800, _restore_btn)

    def _add_slider_control(
        self,
        parent: ctk.CTkFrame,
        title: str,
        subtitle: str,
        from_: float,
        to: float,
        initial: float,
        fmt: str,
    ) -> ctk.CTkSlider:
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=16, pady=(4, 8))

        top = ctk.CTkFrame(box, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=title, font=ctk.CTkFont(size=13, weight="bold"), text_color=COLOR_TEXT).pack(side="left")
        val_lbl = ctk.CTkLabel(
            top, text=fmt.format(initial), font=ctk.CTkFont(size=13, weight="bold"), text_color=COLOR_CYAN
        )
        val_lbl.pack(side="right")

        ctk.CTkLabel(box, text=subtitle, font=ctk.CTkFont(size=11), text_color=COLOR_MUTED).pack(
            anchor="w", pady=(0, 4)
        )

        slider = ctk.CTkSlider(
            box,
            from_=from_,
            to=to,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
            progress_color=COLOR_PURPLE,
            command=lambda v: val_lbl.configure(text=fmt.format(float(v))),
        )
        slider.set(initial)
        slider._val_lbl = val_lbl
        slider._fmt = fmt
        # Отключаем перехват колеса мыши ползунками, чтобы прокрутка настроек не тормозила и не сбивала значения
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            try:
                slider._canvas.unbind(seq)
            except Exception:
                pass
        slider.pack(fill="x")
        return slider

    def pick_banner_file(self) -> None:
        initial_dir = self.base_dir / "banners"
        if not initial_dir.exists():
            initial_dir = self.base_dir
        chosen = filedialog.askopenfilename(
            title="Выберите видео или картинку рекламного баннера",
            initialdir=str(initial_dir),
            filetypes=[
                ("Медиафайлы баннера", "*.mp4 *.mov *.webm *.mkv *.gif *.png *.jpg *.jpeg *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if not chosen:
            return
        p = Path(chosen).resolve()
        try:
            rel = p.relative_to(self.base_dir.resolve())
            display_path = str(rel).replace("\\", "/")
        except ValueError:
            display_path = str(p)
        self.banner_path_entry.delete(0, "end")
        self.banner_path_entry.insert(0, display_path)
        self.var_banner_enabled.set(True)
        self.save_settings_from_ui(silent=False)

    def _sync_ui_from_report(self, rep, all_keywords: list[str]) -> None:
        """Обновляет ползунки и поле ключевых слов на вкладке Настройки после завершения обучения."""
        self.slider_z.set(rep.z_score_threshold)
        if hasattr(self.slider_z, "_val_lbl"):
            self.slider_z._val_lbl.configure(text=self.slider_z._fmt.format(rep.z_score_threshold))
        self.keywords_entry.delete(0, "end")
        self.keywords_entry.insert(0, ", ".join(str(x) for x in all_keywords))

    # =================== КАРТОЧКИ СТРИМЕРОВ ===================

    def add_channels_from_entry(self) -> None:
        raw = (self.channel_entry.get() or "").strip()
        if not raw:
            return
        new_chs = parse_channels_list(raw)
        added = []
        for ch in new_chs:
            if ch not in self.channels:
                self.channels.append(ch)
                added.append(ch)
        self.channel_entry.delete(0, "end")
        if not self.selected_chart_channel and self.channels:
            self.selected_chart_channel = self.channels[0]
        self.save_settings_from_ui(silent=True)
        self.refresh_streamers_cards()
        if added:
            self.append_log(f"✅ Добавлены стримеры: {', '.join(added)}", "cyan")
            threading.Thread(target=self._bg_sync_emotes, args=(list(added),), daemon=True).start()
            self._refresh_online_status_async(manual=False)

    def _on_streamer_filter_change(self, val: str) -> None:
        self.refresh_streamers_cards()
        if val == "🟢 Онлайн" and not self.is_running and (time.time() - self._last_online_check_ts) > 20.0:
            self._refresh_online_status_async(manual=False)

    def _refresh_online_status_async(self, manual: bool = False) -> None:
        if not self.channels:
            if manual:
                self.append_log("⚪ Список стримеров пуст.", "muted")
            return
        if self._online_check_busy:
            return
        self._online_check_busy = True
        channels_snapshot = list(self.channels)

        def _set_busy_btn() -> None:
            if hasattr(self, "refresh_online_btn"):
                self.refresh_online_btn.configure(text="⏳...", state="disabled")

        self._ui_call(_set_busy_btn)

        def _worker() -> None:
            try:
                statuses = check_channels_online_gql(channels_snapshot)
                if statuses is None:
                    if manual:
                        self.append_log(
                            "⚠️ Не удалось проверить онлайн на Twitch (нет ответа от gql.twitch.tv — проверьте интернет/VPN).",
                            "warn",
                        )
                    return

                self._last_online_check_ts = time.time()
                live_list: list[str] = []
                for ch in channels_snapshot:
                    info = statuses.get(ch)
                    if info is None:
                        continue
                    if self.is_running and ch in self.recorders and self.recorders[ch].is_live:
                        live_list.append(ch)
                        continue
                    if info.get("is_live"):
                        live_list.append(ch)
                        v = int(info.get("viewers") or 0)
                        g_name = str(info.get("game_name") or "").strip()
                        self.channel_game_state[ch] = g_name
                        g_part = f" • {g_name[:28]}" if g_name else ""
                        if v >= 1000:
                            self.channel_live_state[ch] = f"🟢 ОНЛАЙН • {v / 1000.0:.1f}к зрит.{g_part}"
                        elif v > 0:
                            self.channel_live_state[ch] = f"🟢 ОНЛАЙН • {v} зрит.{g_part}"
                        else:
                            self.channel_live_state[ch] = f"🟢 ОНЛАЙН{g_part}"
                    elif not self.is_running:
                        self.channel_game_state[ch] = ""
                        self.channel_live_state[ch] = "⚪ Оффлайн"

                self._ui_call(self.refresh_streamers_cards)
                if manual:
                    if live_list:
                        self.append_log(
                            f"🟢 Сейчас онлайн ({len(live_list)}): {', '.join('@' + c for c in live_list)}",
                            "success",
                        )
                    else:
                        self.append_log("⚪ Сейчас никто из отслеживаемых стримеров не в эфире.", "muted")
            finally:
                self._online_check_busy = False

                def _restore_btn() -> None:
                    if hasattr(self, "refresh_online_btn"):
                        self.refresh_online_btn.configure(text="🔄 Онлайн", state="normal")

                self._ui_call(_restore_btn)

        threading.Thread(target=_worker, daemon=True).start()

    def _bg_sync_emotes(self, channels: list[str]) -> None:
        if not channels:
            return
        try:
            self.emote_mgr.sync_channels(
                channels,
                force=False,
                log_cb=lambda m: self.append_log(m, "cyan"),
            )
            for mon in list(self.chat_monitors.values()):
                mon.reload_channel_emotes()
            self._ui_call(self.refresh_streamers_cards)
        except Exception:
            pass

    def remove_streamer(self, ch: str) -> None:
        if self.is_running or self.is_training:
            messagebox.showwarning("Остановите мониторинг", "Сначала остановите мониторинг перед удалением канала.")
            return
        if ch in self.channels:
            self.channels.remove(ch)
        if self.selected_chart_channel == ch:
            self.selected_chart_channel = self.channels[0] if self.channels else ""
        self.save_settings_from_ui(silent=True)
        self.refresh_streamers_cards()
        self._draw_chart()

    def open_webcam_editor(self, ch: str) -> None:
        profiles = self.cfg.setdefault("channel_profiles", {})
        cur_prof = profiles.get(ch) or {}
        init_crop = cur_prof.get("webcam_crop")

        def _on_saved(channel_name: str, crop_dict: dict) -> None:
            prof = self.cfg.setdefault("channel_profiles", {}).setdefault(channel_name, {})
            if "baseline_mean" not in prof:
                prof["baseline_mean"] = 8.0
                prof["z_score_threshold"] = float(self.slider_z.get())
                prof["min_messages_in_window"] = 6
            prof["webcam_crop"] = crop_dict
            self._save_config_dict(self.cfg)
            self._rendered_cards_state = None
            self.refresh_streamers_cards()
            self.append_log(
                f"📷 [@{channel_name}] Сохранена индивидуальная рамка вебкамеры: "
                f"x={crop_dict['x']:.2f}, y={crop_dict['y']:.2f}, w={crop_dict['w']:.2f}, h={crop_dict['h']:.2f}",
                "success",
            )

        WebcamEditorDialog(
            parent=self,
            channel=ch,
            base_dir=self.base_dir,
            cfg=self.cfg,
            initial_crop=init_crop,
            on_save_crop=_on_saved,
        )

    def select_streamer_for_chart(self, ch: str) -> None:
        self.selected_chart_channel = ch
        self.chart_title_lbl.configure(
            text=f"📈 Живой график скорости чата [{ch}] (столбик = 10 сек, красный = ВЗРЫВ ЧАТА)"
        )
        self.refresh_streamers_cards()
        self._draw_chart()

    def _format_profile_text(self, ch: str, profiles: dict) -> tuple[str, str]:
        prof = profiles.get(ch)
        active_z = float((self.cfg.get("detector") or {}).get("z_score_threshold", 2.45))
        em_cnt, _, _ = self.emote_mgr.get_channel_emote_stats(ch)
        em_str = f"🎭 7TV/BTTV: {em_cnt}" if em_cnt > 0 else "🎭 7TV: глобальные"
        if prof:
            style = str(prof.get("stream_style") or "")
            cam_d = prof.get("webcam_crop")
            if isinstance(cam_d, dict) and cam_d.get("preset_name") == "manual_custom":
                has_cam = "📷 Вебка: ручная"
            elif style == "irl_nocam":
                has_cam = "🌐 IRL / без вебки (ИИ)"
            elif style == "dynamic":
                has_cam = "📷 Вебка: динамич. + IRL (ИИ)"
            elif cam_d:
                has_cam = "📷 Вебка: ИИ-адаптив"
            else:
                has_cam = "📷 Вебка: ИИ-авто"
            kws = ", ".join(prof.get("custom_keywords", [])[:4]) or "базовые"
            prof_txt = (
                f"✅ ИИ-профиль • порог Z≥{active_z:.2f} • {has_cam} • {em_str} • Сленг: {kws}"
            )
            return prof_txt, COLOR_MUTED
        return f"⚙️ Профиль еще не обучен ({em_str}) — нажмите «🧠 Обучить и Тест (до стрима)» слева внизу", COLOR_YELLOW

    def refresh_streamers_cards(self) -> None:
        profiles = self.cfg.get("channel_profiles", {}) or {}
        trained_cnt = sum(1 for c in self.channels if c in profiles)
        live_cnt = sum(
            1
            for c in self.channels
            if (c in self.recorders and self.recorders[c].is_live) or ("ОНЛАЙН" in self.channel_live_state.get(c, ""))
        )

        self.sb_streamers_lbl.configure(text=f"Стримеров: {len(self.channels)} (Онлайн: {live_cnt})")
        self.sb_trained_lbl.configure(text=f"Обучено ИИ-профилей: {trained_cnt}/{len(self.channels)}")

        q = (self.streamer_search_entry.get() or "").strip().lower() if hasattr(self, "streamer_search_entry") else ""
        only_live = (
            hasattr(self, "streamer_filter_seg") and self.streamer_filter_seg.get() == "🟢 Онлайн"
        )
        base_list = [
            c
            for c in self.channels
            if (not q or q in c.lower())
            and (not only_live or "ОНЛАЙН" in self.channel_live_state.get(c, ""))
        ]
        # Автоматически поднимаем стримеров в эфире наверх списка, сохраняя порядок внутри групп
        visible_channels = [
            c for c in base_list if "ОНЛАЙН" in self.channel_live_state.get(c, "")
        ] + [
            c for c in base_list if "ОНЛАЙН" not in self.channel_live_state.get(c, "")
        ]

        online_tuple = tuple(c for c in visible_channels if "ОНЛАЙН" in self.channel_live_state.get(c, ""))
        desired_state = (tuple(visible_channels), online_tuple, self.selected_chart_channel)
        if self._rendered_cards_state == desired_state and visible_channels:
            # Обновляем текст карточек на месте без пересоздания кнопок (без мерцания и сброса скролла!)
            for ch in visible_channels:
                w_dict = self._card_widgets.get(ch)
                if not w_dict:
                    continue
                live_str = self.channel_live_state.get(ch, "⏹ Ожидание запуска")
                live_col = (
                    COLOR_GREEN
                    if "ОНЛАЙН" in live_str
                    else (COLOR_MUTED if ("Оффлайн" in live_str or "Остановлено" in live_str) else COLOR_YELLOW)
                )
                w_dict["live"].configure(text=live_str, text_color=live_col)

                chat_now = self.channel_chat_state.get(ch, "")
                w_dict["chat"].configure(text=f"💬 {chat_now}" if chat_now else "")

                prof_txt, prof_color = self._format_profile_text(ch, profiles)
                w_dict["prof"].configure(text=prof_txt, text_color=prof_color)
            return

        self._rendered_cards_state = desired_state
        self._card_widgets.clear()
        for child in self.streamers_scroll.winfo_children():
            child.destroy()

        if not self.channels:
            ctk.CTkLabel(
                self.streamers_scroll,
                text="Список пуст. Вставьте ник или ссылку на стримера в поле выше!",
                font=ctk.CTkFont(size=13),
                text_color=COLOR_MUTED,
            ).pack(pady=35)
            return

        if not visible_channels:
            empty_msg = (
                "Сейчас никто из отслеживаемых стримеров не в эфире (переключите фильтр на «Все»)."
                if only_live
                else f"По запросу «{q}» каналы не найдены."
            )
            ctk.CTkLabel(
                self.streamers_scroll,
                text=empty_msg,
                font=ctk.CTkFont(size=13),
                text_color=COLOR_MUTED,
            ).pack(pady=35)
            return

        for ch in visible_channels:
            is_sel = (ch == self.selected_chart_channel)
            is_live = "ОНЛАЙН" in self.channel_live_state.get(ch, "")
            card = ctk.CTkFrame(
                self.streamers_scroll,
                corner_radius=10,
                fg_color="#1d1d28" if is_sel else ("#161b20" if is_live else COLOR_CARD),
                border_width=2 if is_sel else 1,
                border_color=COLOR_PURPLE if is_sel else ("#1f513b" if is_live else COLOR_BORDER),
                cursor="hand2",
            )
            card.pack(fill="x", padx=4, pady=3)

            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=6)

            left_info = ctk.CTkFrame(row, fg_color="transparent", cursor="hand2")
            left_info.pack(side="left", fill="x", expand=True)

            top_line = ctk.CTkFrame(left_info, fg_color="transparent")
            top_line.pack(anchor="w")

            lbl_name = ctk.CTkLabel(
                top_line,
                text=f"@{ch}",
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=COLOR_TEXT,
                cursor="hand2",
            )
            lbl_name.pack(side="left", padx=(0, 10))

            live_str = self.channel_live_state.get(ch, "⏹ Ожидание запуска")
            live_col = (
                COLOR_GREEN
                if is_live
                else (COLOR_MUTED if ("Оффлайн" in live_str or "Остановлено" in live_str) else COLOR_YELLOW)
            )
            lbl_live = ctk.CTkLabel(
                top_line,
                text=live_str,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=live_col,
            )
            lbl_live.pack(side="left", padx=(0, 12))

            chat_now = self.channel_chat_state.get(ch, "")
            lbl_chat = ctk.CTkLabel(
                top_line,
                text=f"💬 {chat_now}" if chat_now else "",
                font=ctk.CTkFont(size=12),
                text_color=COLOR_CYAN,
            )
            lbl_chat.pack(side="left")

            prof_txt, prof_color = self._format_profile_text(ch, profiles)
            lbl_prof = ctk.CTkLabel(
                left_info,
                text=prof_txt,
                font=ctk.CTkFont(size=11),
                text_color=prof_color,
            )
            lbl_prof.pack(anchor="w", pady=(1, 0))

            for click_w in (card, row, left_info, top_line, lbl_name, lbl_live, lbl_chat, lbl_prof):
                click_w.bind("<Button-1>", lambda _e, c=ch: self.select_streamer_for_chart(c))

            self._card_widgets[ch] = {"live": lbl_live, "chat": lbl_chat, "prof": lbl_prof}

            btns = ctk.CTkFrame(row, fg_color="transparent")
            btns.pack(side="right")

            ctk.CTkButton(
                btns,
                text="📷 Вебка",
                width=88,
                height=28,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color=COLOR_TEAL_HOVER,
                text_color=COLOR_CYAN,
                font=ctk.CTkFont(size=12, weight="bold"),
                command=lambda c=ch: self.open_webcam_editor(c),
            ).pack(side="left", padx=3)

            ctk.CTkButton(
                btns,
                text="🧠 ИИ",
                width=58,
                height=28,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color=COLOR_TEAL_HOVER,
                text_color=COLOR_TEAL,
                font=ctk.CTkFont(size=12, weight="bold"),
                command=lambda c=ch: self.train_single_streamer(c),
            ).pack(side="left", padx=3)

            ctk.CTkButton(
                btns,
                text="📈 График",
                width=80,
                height=28,
                corner_radius=8,
                fg_color=COLOR_PURPLE if is_sel else COLOR_INPUT,
                hover_color=COLOR_PURPLE_HOVER,
                font=ctk.CTkFont(size=12),
                command=lambda c=ch: self.select_streamer_for_chart(c),
            ).pack(side="left", padx=3)

            ctk.CTkButton(
                btns,
                text="✕",
                width=32,
                height=28,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color=COLOR_RED,
                text_color="#ff7675",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda c=ch: self.remove_streamer(c),
            ).pack(side="left", padx=(3, 0))

    # =================== ВИЗУАЛЬНАЯ ГАЛЕРЕЯ КЛИПОВ С ПРЕВЬЮ ===================

    def _get_clip_thumbnail(self, mp4_path: Path, on_ready=None) -> tuple[ctk.CTkImage, bool]:
        try:
            key = f"{mp4_path.name}_{int(mp4_path.stat().st_mtime)}"
        except OSError:
            return self._placeholder_thumb, False

        if key in self._thumb_cache:
            return self._thumb_cache[key], True

        thumb_dir = self.base_dir / self.cfg.get("paths", {}).get("buffer_dir", "buffer") / "_thumbs"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        jpg_path = thumb_dir / f"{key}.jpg"

        def _load_cached_jpg() -> Optional[ctk.CTkImage]:
            if not jpg_path.exists():
                return None
            try:
                with Image.open(jpg_path) as im:
                    pil_img = im.convert("RGB")
                ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(76, 135))
                self._thumb_cache[key] = ctk_img
                return ctk_img
            except Exception:
                return None

        ready_img = _load_cached_jpg()
        if ready_img is not None:
            return ready_img, True

        if key not in self._pending_thumbs:
            self._pending_thumbs.add(key)

            def _gen_worker() -> None:
                try:
                    cmd = [
                        get_ffmpeg_path(),
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        "0.5",
                        "-i",
                        str(mp4_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=180:320:force_original_aspect_ratio=decrease",
                        str(jpg_path),
                    ]
                    subprocess.run(cmd, capture_output=True, timeout=10, creationflags=WIN_NO_WINDOW)
                except Exception:
                    pass
                finally:
                    def _finish_ui() -> None:
                        self._pending_thumbs.discard(key)
                        img = _load_cached_jpg()
                        if img is not None and on_ready is not None:
                            try:
                                on_ready(img)
                            except Exception:
                                pass

                    try:
                        self.after(0, _finish_ui)
                    except Exception:
                        self._pending_thumbs.discard(key)

            threading.Thread(target=_gen_worker, daemon=True).start()

        return self._placeholder_thumb, False

    def publish_top1_now(self) -> None:
        if self._yt_uploading or self._tt_uploading:
            messagebox.showinfo("Уже загружается", "Прямо сейчас клип уже отправляется на публикацию.")
            return
        yt_ready = self.yt_uploader.is_logged_in_cached() and not self.yt_uploader.is_daily_limit_reached()[0]
        tt_ready = self.tt_uploader.is_logged_in_cached() and not self.tt_uploader.is_daily_limit_reached()[0]
        if not yt_ready and not tt_ready:
            if not self.yt_uploader.is_logged_in_cached() and not self.tt_uploader.is_logged_in_cached():
                messagebox.showwarning(
                    "Нужен вход в YouTube / TikTok",
                    "Сначала войдите хотя бы в один канал (YouTube Studio или TikTok Studio) на вкладке «⚙️ Настройки и ИИ».",
                )
            else:
                messagebox.showwarning(
                    "Дневной лимит",
                    "Дневные лимиты подключённых площадок уже исчерпаны. Лидер №1 выйдет завтра автоматически.",
                )
            return

        with self._yt_cond:
            self._yt_candidates_pool = [
                j for j in self._yt_candidates_pool if Path(j["video_path"]).exists()
            ]
            if not self._yt_candidates_pool:
                messagebox.showinfo("Очередь пуста", "В пуле ТОП-5 сейчас нет готовых клипов для публикации.")
                return
            self._yt_candidates_pool.sort(
                key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
                reverse=True,
            )
            top_job = self._yt_candidates_pool[0]
            ch_top = str(top_job.get("channel") or "?")
            rank_top = float(top_job.get("hype_rank", 0.0))

        if not messagebox.askyesno(
            "Опубликовать №1 сейчас?",
            f"Досрочно выложить текущего лидера ТОП-5 (@{ch_top}, хайп {rank_top:.0f}) в YouTube Shorts прямо сейчас?",
        ):
            return

        with self._yt_cond:
            if self._yt_candidates_pool:
                self._yt_candidates_pool[0]["force_now"] = True
                self._yt_round_deadline_ts = time.time()
                self._yt_cond.notify_all()
        self.append_log(f"🚀 [@{ch_top}] Запущена досрочная публикация лидера №1 на YouTube Shorts...", "cyan")
        self._refresh_yt_status_label()
        self.refresh_clips_gallery()

    def refresh_clips_gallery(self) -> None:
        for child in self.clips_scroll.winfo_children():
            child.destroy()

        clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
        clips_dir.mkdir(parents=True, exist_ok=True)

        with self._yt_cond:
            self._yt_candidates_pool = [
                j for j in self._yt_candidates_pool if Path(j["video_path"]).exists()
            ]
            self._yt_candidates_pool.sort(
                key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
                reverse=True,
            )
            pool_snapshot = list(self._yt_candidates_pool)
            deadline_ts = self._yt_round_deadline_ts

        rank_by_name: dict[str, tuple[int, int, dict]] = {}
        total_pool = len(pool_snapshot)
        for idx, job_item in enumerate(pool_snapshot, 1):
            rank_by_name[Path(job_item["video_path"]).name] = (idx, total_pool, job_item)

        def _clip_sort_key(p: Path) -> tuple[int, float, float]:
            rec_info = rank_by_name.get(p.name)
            if rec_info is not None:
                # Активные кандидаты ТОП-5 сортируются строго по рейтингу хайпа (№1 лидер сверху!)
                return (1, float(rec_info[2].get("hype_rank", 0.0)), float(rec_info[2].get("created_ts", 0.0)))
            return (0, p.stat().st_mtime if p.exists() else 0.0, 0.0)

        mp4_files = sorted(
            clips_dir.glob("*.mp4"),
            key=_clip_sort_key,
            reverse=True,
        )
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        pool_txt = f" • ТОП-{total_pool}/{max_pool} лучших" if total_pool > 0 else ""
        self.gallery_title_lbl.configure(
            text=f"🎬 Готовые вертикальные клипы TikTok 9:16 ({len(mp4_files)}{pool_txt})"
        )
        if hasattr(self, "publish_top1_btn"):
            self.publish_top1_btn.configure(state="normal" if total_pool > 0 else "disabled")
        self._update_sidebar_live_summary(clips_count=len(mp4_files))

        if not mp4_files:
            ctk.CTkLabel(
                self.clips_scroll,
                text="Пока нет готовых клипов. Нажмите «🧠 Обучить и Тест (до стрима)», чтобы создать первый пробный клип!",
                font=ctk.CTkFont(size=14),
                text_color=COLOR_MUTED,
            ).pack(pady=60)
            return

        for f in mp4_files[:40]:
            try:
                st = f.stat()
            except OSError:
                continue

            card = ctk.CTkFrame(
                self.clips_scroll,
                corner_radius=12,
                fg_color="#13131a",
                border_width=1,
                border_color=COLOR_BORDER,
            )
            card.pack(fill="x", padx=10, pady=6)

            inner = ctk.CTkFrame(card, fg_color="transparent")
            inner.pack(fill="x", padx=12, pady=10)

            lbl_img = ctk.CTkLabel(inner, text="", width=76, height=135)
            lbl_img.pack(side="left", padx=(0, 14))

            def _make_thumb_cb(lbl: ctk.CTkLabel):
                def _apply(img: ctk.CTkImage) -> None:
                    if lbl.winfo_exists():
                        lbl.configure(image=img)
                return _apply

            thumb_img, _is_ready = self._get_clip_thumbnail(f, on_ready=_make_thumb_cb(lbl_img))
            lbl_img.configure(image=thumb_img)

            info = ctk.CTkFrame(inner, fg_color="transparent")
            info.pack(side="left", fill="both", expand=True)

            title_row = ctk.CTkFrame(info, fg_color="transparent")
            title_row.pack(anchor="w", fill="x", pady=(4, 2))

            ctk.CTkLabel(
                title_row,
                text=f.name,
                font=ctk.CTkFont(size=15, weight="bold"),
                text_color=COLOR_TEXT,
            ).pack(side="left", padx=(0, 10))

            low_name = f.name.lower()
            if "без_баннера" in low_name or "no_banner" in low_name:
                ctk.CTkLabel(
                    title_row,
                    text="✨ БЕЗ БАННЕРА",
                    font=ctk.CTkFont(size=11, weight="bold"),
                    fg_color="#11382d",
                    text_color=COLOR_GREEN,
                    corner_radius=6,
                    padx=8,
                    pady=2,
                ).pack(side="left")
            elif "с_баннером" in low_name or "_banner" in low_name:
                ctk.CTkLabel(
                    title_row,
                    text="📢 С БАННЕРОМ",
                    font=ctk.CTkFont(size=11, weight="bold"),
                    fg_color="#35204d",
                    text_color=COLOR_YELLOW,
                    corner_radius=6,
                    padx=8,
                    pady=2,
                ).pack(side="left")

            yt_rec = self.yt_uploader.get_uploaded_record(f.name)
            if yt_rec is not None:
                ctk.CTkLabel(
                    title_row,
                    text="📺 НА YOUTUBE",
                    font=ctk.CTkFont(size=11, weight="bold"),
                    fg_color="#3d1414",
                    text_color="#ff6b6b",
                    corner_radius=6,
                    padx=8,
                    pady=2,
                ).pack(side="left", padx=(8, 0))

            tt_rec = self.tt_uploader.get_uploaded_record(f.name)
            if tt_rec is not None:
                ctk.CTkLabel(
                    title_row,
                    text="🎵 В TIKTOK",
                    font=ctk.CTkFont(size=11, weight="bold"),
                    fg_color="#0e3a40",
                    text_color=COLOR_CYAN,
                    corner_radius=6,
                    padx=8,
                    pady=2,
                ).pack(side="left", padx=(8, 0))

            cand_info = rank_by_name.get(f.name)
            if cand_info is not None:
                c_pos, c_tot, c_job = cand_info
                c_rank = float(c_job.get("hype_rank", 0.0))
                yt_lim_r, yt_lim_c, yt_lim_m = self.yt_uploader.is_daily_limit_reached()
                tt_lim_r, tt_lim_c, tt_lim_m = self.tt_uploader.is_daily_limit_reached()
                yt_on = bool(self.yt_uploader.cfg.get("enabled", False)) and bool(
                    self.yt_uploader.cfg.get("auto_upload", True)
                )
                tt_on = bool(self.tt_uploader.cfg.get("enabled", False)) and bool(
                    self.tt_uploader.cfg.get("auto_upload", True)
                )
                yt_log = self.yt_uploader.is_logged_in_cached()
                tt_log = self.tt_uploader.is_logged_in_cached()
                any_on = yt_on or tt_on
                any_log = (yt_on and yt_log) or (tt_on and tt_log)
                any_free = (yt_on and yt_log and not yt_lim_r) or (tt_on and tt_log and not tt_lim_r)
                api_waits = []
                if yt_on and yt_log and not yt_lim_r and yt_rec is None:
                    api_waits.append(self.yt_uploader.seconds_until_next_auto_upload())
                if tt_on and tt_log and not tt_lim_r and tt_rec is None:
                    api_waits.append(self.tt_uploader.seconds_until_next_auto_upload())
                wait_api = min(api_waits) if api_waits else 0.0
                rem_sec = max(max(0.0, deadline_ts - time.time()), wait_api)
                rem_m = max(1, int(round(rem_sec / 60.0)))
                if c_pos == 1:
                    if self._yt_uploading or self._tt_uploading:
                        sub_txt = "загружается сейчас..."
                    elif not any_on:
                        sub_txt = "авто-заливка выкл."
                    elif not any_log:
                        sub_txt = "нужен вход"
                    elif not any_free:
                        sub_txt = f"лимит дня • ждёт 00:00"
                    else:
                        sub_txt = f"публ. ~{rem_m}м"
                    ctk.CTkLabel(
                        title_row,
                        text=f"👑 ТОП-1 ЛИДЕР (1 из {c_tot}/{max_pool} • хайп {c_rank:.0f} • {sub_txt})",
                        font=ctk.CTkFont(size=11, weight="bold"),
                        fg_color="#4a3700",
                        text_color="#ffd32a",
                        corner_radius=6,
                        padx=8,
                        pady=2,
                    ).pack(side="left", padx=(8, 0))
                else:
                    top_rank = float(pool_snapshot[0].get("hype_rank", 0.0)) if pool_snapshot else c_rank
                    ctk.CTkLabel(
                        title_row,
                        text=f"🏆 ТОП-{c_pos} из {max_pool} (хайп {c_rank:.0f} • у лидера {top_rank:.0f})",
                        font=ctk.CTkFont(size=11, weight="bold"),
                        fg_color="#1e2738",
                        text_color=COLOR_CYAN,
                        corner_radius=6,
                        padx=8,
                        pady=2,
                    ).pack(side="left", padx=(8, 0))

            meta = self.yt_uploader.get_clip_meta(f.name)
            ch_m = str(meta.get("channel") or "") or parse_channel_from_filename(f.name)
            m_tag = str(meta.get("moment_tag") or "")
            tr_txt = str(meta.get("transcript") or "").strip()
            smart_title, smart_desc = build_shorts_metadata(
                channel=ch_m,
                moment_tag=m_tag,
                transcript_text=tr_txt,
                extra_hashtags=str(self.yt_uploader.cfg.get("extra_hashtags", DEFAULT_YOUTUBE_CFG["extra_hashtags"])),
                title_hashtags=str(self.yt_uploader.cfg.get("title_hashtags", DEFAULT_YOUTUBE_CFG["title_hashtags"])),
                auto_title=bool(self.yt_uploader.cfg.get("auto_title", True)),
            )
            if smart_title:
                ctk.CTkLabel(
                    info,
                    text=f"📝 Заголовок Shorts: «{smart_title}»",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    text_color=COLOR_CYAN,
                ).pack(anchor="w", pady=(1, 1))
            if smart_desc:
                ctk.CTkLabel(
                    info,
                    text=f"🏷 Хэштеги описания: {smart_desc}",
                    font=ctk.CTkFont(size=11),
                    text_color="#a29bfe",
                ).pack(anchor="w", pady=(0, 1))
            if tr_txt:
                q_preview = tr_txt[:95].rstrip() + ("..." if len(tr_txt) > 95 else "")
                ctk.CTkLabel(
                    info,
                    text=f"💬 Речь: «{q_preview}»",
                    font=ctk.CTkFont(size=11),
                    text_color=COLOR_MUTED,
                ).pack(anchor="w", pady=(0, 2))

            dt_str = datetime.fromtimestamp(st.st_mtime).strftime("%d.%m.%Y в %H:%M:%S")
            size_mb = st.st_size / (1024 * 1024)
            ctk.CTkLabel(
                info,
                text=f"📅 Создан: {dt_str}   •   📦 Размер: {size_mb:.1f} МБ   •   📱 Формат: TikTok 9:16 (1080x1920)",
                font=ctk.CTkFont(size=12),
                text_color=COLOR_MUTED,
            ).pack(anchor="w", pady=(0, 8))

            btn_row = ctk.CTkFrame(info, fg_color="transparent")
            btn_row.pack(anchor="w")

            ctk.CTkButton(
                btn_row,
                text="▶ Смотреть клип",
                width=145,
                height=34,
                corner_radius=8,
                fg_color=COLOR_PURPLE,
                hover_color=COLOR_PURPLE_HOVER,
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda p=f: os.startfile(str(p.resolve())),
            ).pack(side="left", padx=(0, 8))

            if yt_rec is not None and yt_rec.get("url"):
                ctk.CTkButton(
                    btn_row,
                    text="🔗 Открыть Short",
                    width=148,
                    height=34,
                    corner_radius=8,
                    fg_color="#1d3b2a",
                    hover_color="#26543a",
                    text_color=COLOR_GREEN,
                    font=ctk.CTkFont(size=12, weight="bold"),
                    command=lambda u=str(yt_rec["url"]): webbrowser.open(u),
                ).pack(side="left", padx=(0, 8))
            else:
                ctk.CTkButton(
                    btn_row,
                    text="📺 На YouTube",
                    width=132,
                    height=34,
                    corner_radius=8,
                    fg_color="#c4302b",
                    hover_color="#e53935",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    command=lambda p=f: self._open_youtube_upload_dialog(p),
                ).pack(side="left", padx=(0, 8))

            if tt_rec is not None and tt_rec.get("url"):
                ctk.CTkButton(
                    btn_row,
                    text="🔗 Открыть TikTok",
                    width=142,
                    height=34,
                    corner_radius=8,
                    fg_color="#0e3a40",
                    hover_color="#14565e",
                    text_color=COLOR_CYAN,
                    font=ctk.CTkFont(size=12, weight="bold"),
                    command=lambda u=str(tt_rec["url"]): webbrowser.open(u),
                ).pack(side="left", padx=(0, 8))
            else:
                ctk.CTkButton(
                    btn_row,
                    text="🎵 На TikTok",
                    width=122,
                    height=34,
                    corner_radius=8,
                    fg_color="#00838f",
                    hover_color="#0097a7",
                    font=ctk.CTkFont(size=12, weight="bold"),
                    command=lambda p=f: self._open_tiktok_upload_dialog(p),
                ).pack(side="left", padx=(0, 8))

            ctk.CTkButton(
                btn_row,
                text="📂 Показать в папке",
                width=150,
                height=34,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color="#323242",
                font=ctk.CTkFont(size=12),
                command=lambda p=f: subprocess.Popen(["explorer", "/select,", str(p.resolve())]),
            ).pack(side="left", padx=(0, 8))

            ctk.CTkButton(
                btn_row,
                text="🗑 Удалить",
                width=100,
                height=34,
                corner_radius=8,
                fg_color=COLOR_INPUT,
                hover_color=COLOR_RED,
                text_color="#ff7675",
                font=ctk.CTkFont(size=12),
                command=lambda p=f: self._delete_clip_file(p),
            ).pack(side="left")

    def _delete_clip_file(self, path: Path) -> None:
        if path.exists() and messagebox.askyesno("Удалить клип?", f"Удалить файл {path.name}?"):
            try:
                path.unlink()
            except OSError:
                pass
            with self._yt_cond:
                self._yt_candidates_pool = [
                    j for j in self._yt_candidates_pool if Path(j["video_path"]).exists()
                ]
                self._save_top_pool_locked()
            self.refresh_clips_gallery()
            self._refresh_yt_status_label()

    # =================== YOUTUBE SHORTS (CHROME STUDIO, ОЧЕРЕДЬ, ДИАЛОГ) ===================

    def show_youtube_setup_help(self) -> None:
        dlg = ctk.CTkToplevel(self)
        dlg.title("❓ Как подключить авто-выкладку через Chrome (YouTube Studio)")
        dlg.geometry("660x430")
        dlg.configure(fg_color=COLOR_BG)
        dlg.transient(self)
        dlg.grab_set()

        wrap = ctk.CTkFrame(dlg, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        wrap.pack(fill="both", expand=True, padx=14, pady=14)

        ctk.CTkLabel(
            wrap,
            text="📘 Подключение авто-выкладки через Google Chrome (YouTube Studio)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", padx=16, pady=(14, 8))

        box = ctk.CTkTextbox(
            wrap, corner_radius=10, fg_color="#121218", border_width=1, border_color=COLOR_BORDER,
            font=ctk.CTkFont(size=13), wrap="word"
        )
        box.insert("1.0", SETUP_HELP_TEXT)
        box.configure(state="disabled")
        box.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        btns = ctk.CTkFrame(wrap, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            btns,
            text="🔑 Войти в YouTube Studio (Chrome)",
            height=38,
            corner_radius=10,
            fg_color="#c4302b",
            hover_color="#e53935",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=lambda: (dlg.destroy(), self.start_youtube_login()),
        ).pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            btns,
            text="Закрыть",
            height=38,
            width=100,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            command=dlg.destroy,
        ).pack(side="right")

    def _update_sidebar_live_summary(self, clips_count: Optional[int] = None) -> None:
        if not hasattr(self, "sb_yt_lbl") or not hasattr(self, "sb_timer_lbl"):
            return
        if clips_count is None:
            clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
            try:
                clips_count = len(list(clips_dir.glob("*.mp4"))) if clips_dir.exists() else 0
            except OSError:
                clips_count = 0

        if "clips" in self.nav_buttons:
            self.nav_buttons["clips"].configure(text=f"🎬  Галерея клипов ({clips_count})")

        info = self.yt_uploader.get_auth_info()
        today_cnt, _ = self.yt_uploader.get_today_upload_stats()
        max_day = max(1, int(self.yt_uploader.cfg.get("max_per_day", 4)))
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        yt_auto_on = bool(self.yt_uploader.cfg.get("enabled", False)) and bool(
            self.yt_uploader.cfg.get("auto_upload", True)
        )
        tt_info = self.tt_uploader.get_auth_info()
        tt_today_cnt, _ = self.tt_uploader.get_today_upload_stats()
        tt_max_day = max(1, int(self.tt_uploader.cfg.get("max_per_day", 12)))
        tt_auto_on = bool(self.tt_uploader.cfg.get("enabled", False)) and bool(
            self.tt_uploader.cfg.get("auto_upload", True)
        )
        with self._yt_cond:
            pool_cnt = sum(1 for j in self._yt_candidates_pool if Path(j["video_path"]).exists())
            deadline_ts = self._yt_round_deadline_ts

        if info.get("logged_in"):
            if today_cnt >= max_day:
                self.sb_yt_lbl.configure(
                    text=f"📺 YouTube: 🟡 {today_cnt}/{max_day} • ТОП-{max_pool}: {pool_cnt}/{max_pool}",
                    text_color=COLOR_YELLOW,
                )
            else:
                self.sb_yt_lbl.configure(
                    text=f"📺 YouTube: 🟢 {today_cnt}/{max_day} • ТОП-{max_pool}: {pool_cnt}/{max_pool}",
                    text_color=COLOR_GREEN,
                )
        elif self.yt_uploader.has_saved_profile():
            self.sb_yt_lbl.configure(
                text=f"📺 YouTube: 🔴 сессия истекла • {pool_cnt}/{max_pool}",
                text_color="#ff6b6b",
            )
        else:
            self.sb_yt_lbl.configure(
                text=f"📺 YouTube: ⚪ нужен вход • {pool_cnt}/{max_pool}",
                text_color=COLOR_YELLOW,
            )

        if hasattr(self, "sb_tt_lbl"):
            if not tt_auto_on:
                self.sb_tt_lbl.configure(text=f"🎵 TikTok: ⏸ выкл. • {tt_today_cnt}/{tt_max_day}", text_color=COLOR_MUTED)
            elif tt_info.get("logged_in"):
                if tt_today_cnt >= tt_max_day:
                    self.sb_tt_lbl.configure(text=f"🎵 TikTok: 🟡 {tt_today_cnt}/{tt_max_day} (лимит)", text_color=COLOR_YELLOW)
                else:
                    self.sb_tt_lbl.configure(text=f"🎵 TikTok: 🟢 {tt_today_cnt}/{tt_max_day}", text_color=COLOR_GREEN)
            elif self.tt_uploader.has_saved_profile():
                self.sb_tt_lbl.configure(text="🎵 TikTok: 🔴 сессия истекла", text_color="#ff6b6b")
            else:
                self.sb_tt_lbl.configure(text="🎵 TikTok: ⚪ нужен вход", text_color=COLOR_YELLOW)

        yt_active = yt_auto_on and bool(info.get("logged_in"))
        tt_active = tt_auto_on and bool(tt_info.get("logged_in"))
        yt_free = yt_active and today_cnt < max_day
        tt_free = tt_active and tt_today_cnt < tt_max_day

        if self._yt_uploading:
            self.sb_timer_lbl.configure(text="⏳ Загрузка в YouTube Studio...", text_color=COLOR_CYAN)
        elif self._tt_uploading:
            self.sb_timer_lbl.configure(text="⏳ Загрузка в TikTok Studio...", text_color=COLOR_CYAN)
        elif pool_cnt == 0:
            self.sb_timer_lbl.configure(text=f"⚪ Очередь ТОП-{max_pool} пуста", text_color=COLOR_MUTED)
        elif not yt_auto_on and not tt_auto_on:
            self.sb_timer_lbl.configure(text="⏸ Авто-выкладка выключена", text_color=COLOR_MUTED)
        elif not yt_active and not tt_active:
            self.sb_timer_lbl.configure(text="🔑 Войдите в YouTube / TikTok", text_color=COLOR_YELLOW)
        elif not yt_free and not tt_free:
            self.sb_timer_lbl.configure(text=f"🌙 Лимит дня — копим ТОП-{max_pool}", text_color=COLOR_YELLOW)
        else:
            win_wait, win_lbl = seconds_until_publish_window(self.cfg.get("schedule"))
            if win_wait > 0.5:
                self.sb_timer_lbl.configure(text=f"🌙 Тихий час — публикация {win_lbl}", text_color=COLOR_YELLOW)
            else:
                api_waits = []
                if yt_free:
                    api_waits.append(self.yt_uploader.seconds_until_next_auto_upload())
                if tt_free:
                    api_waits.append(self.tt_uploader.seconds_until_next_auto_upload())
                wait_api = min(api_waits) if api_waits else 0.0
                rem_sec = max(max(0.0, deadline_ts - time.time()), wait_api)
                rem_m = max(1, int(round(rem_sec / 60.0))) if rem_sec >= 30.0 else 0
                t_txt = f"⏱ Выгрузка №1: ~{rem_m} мин" if rem_m > 0 else "🚀 Выгрузка №1: скоро..."
                self.sb_timer_lbl.configure(text=t_txt, text_color=COLOR_CYAN)

    def _refresh_yt_status_label(self) -> None:
        self._update_sidebar_live_summary()
        if not hasattr(self, "yt_status_lbl"):
            return
        info = self.yt_uploader.get_auth_info()
        today_cnt, _ = self.yt_uploader.get_today_upload_stats()
        max_day = max(1, int(self.yt_uploader.cfg.get("max_per_day", 4)))
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        with self._yt_cond:
            pool_cnt = sum(1 for j in self._yt_candidates_pool if Path(j["video_path"]).exists())
        if info.get("logged_in"):
            ch = str(info.get("channel_name") or "").strip()
            ch_txt = f" («{ch}»)" if ch else ""
            if today_cnt >= max_day:
                self.yt_status_lbl.configure(
                    text=(
                        f"🟡 Chrome Studio подключён{ch_txt} • Лимит дня: {today_cnt}/{max_day} "
                        f"• ТОП-{max_pool}: {pool_cnt}/{max_pool} (копим лучшие на завтра)"
                    ),
                    text_color=COLOR_YELLOW,
                )
            else:
                self.yt_status_lbl.configure(
                    text=f"🟢 Chrome Studio подключён{ch_txt} • Сегодня залито: {today_cnt}/{max_day} • ТОП-{max_pool}: {pool_cnt}/{max_pool}",
                    text_color=COLOR_GREEN,
                )
        elif self.yt_uploader.has_saved_profile():
            self.yt_status_lbl.configure(
                text=f"🔴 Сессия YouTube Studio истекла — нажмите «🔑 Войти в YouTube Studio (Chrome)» • ТОП-{max_pool}: {pool_cnt}/{max_pool} ждут",
                text_color="#ff6b6b",
            )
        else:
            self.yt_status_lbl.configure(
                text=f"⚪ Нужен 1-разовый вход — нажмите «🔑 Войти в YouTube Studio (Chrome)» • ТОП-{max_pool}: {pool_cnt}/{max_pool}",
                text_color=COLOR_YELLOW,
            )

    def start_youtube_login(self) -> None:
        if self._yt_busy:
            messagebox.showinfo("Подождите", "Сейчас уже выполняется операция с браузером YouTube Studio.")
            return
        ok_env, why_env = self.yt_uploader.is_studio_available()
        if not ok_env:
            messagebox.showwarning("Браузер не готов", why_env)
            return
        self.save_settings_from_ui(silent=True)
        self._yt_busy = True
        self.yt_login_btn.configure(text="⏳ Войдите в открывшемся Chrome...", state="disabled")

        def _worker() -> None:
            try:
                ok, msg = self.yt_uploader.authorize_studio_browser(log_cb=lambda m: self.append_log(m, "cyan"))
                self.append_log(f"📺 {msg}", "success" if ok else "warn")
                if ok:
                    with self._yt_cond:
                        if self._yt_candidates_pool and self.yt_uploader.seconds_until_next_auto_upload() <= 0.0:
                            now_ts = time.time()
                            self._yt_round_deadline_ts = (
                                min(self._yt_round_deadline_ts, now_ts)
                                if self._yt_round_deadline_ts > 0.0
                                else now_ts
                            )
                            self._save_top_pool_locked()
                        self._yt_cond.notify_all()

                def _done() -> None:
                    self._refresh_yt_status_label()
                    self.refresh_clips_gallery()
                    if ok:
                        messagebox.showinfo("YouTube Studio подключён!", msg)
                    else:
                        messagebox.showwarning("Вход не завершён", msg)

                self.after(0, _done)
            finally:
                self._yt_busy = False
                self.after(0, lambda: self.yt_login_btn.configure(text="🔑 Войти в YouTube Studio (Chrome)", state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    def check_youtube_session(self) -> None:
        if self._yt_busy:
            messagebox.showinfo("Подождите", "Сейчас уже выполняется операция с браузером YouTube Studio.")
            return
        self.save_settings_from_ui(silent=True)
        self._yt_busy = True
        self.yt_check_btn.configure(text="⏳ Проверка...", state="disabled")

        def _worker() -> None:
            try:
                ok, msg = self.yt_uploader.verify_session()
                self.append_log(f"📺 Проверка YouTube Studio: {msg}", "success" if ok else "warn")
                with self._yt_cond:
                    self._yt_cond.notify_all()
                self.after(0, self._refresh_yt_status_label)
                self.after(0, self.refresh_clips_gallery)
                self.after(0, lambda: messagebox.showinfo("Статус YouTube Studio", f"{'✅' if ok else '⚠️'} {msg}"))
            finally:
                self._yt_busy = False
                self.after(0, lambda: self.yt_check_btn.configure(text="🔍 Проверить сессию", state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    # =================== TIKTOK STUDIO (CHROME, СТАТУС, ДИАЛОГ) ===================

    def show_tiktok_setup_help(self) -> None:
        dlg = ctk.CTkToplevel(self)
        dlg.title("❓ Как подключить авто-выкладку в TikTok (Chrome)")
        dlg.geometry("660x400")
        dlg.configure(fg_color=COLOR_BG)
        dlg.transient(self)
        dlg.grab_set()

        wrap = ctk.CTkFrame(dlg, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        wrap.pack(fill="both", expand=True, padx=14, pady=14)
        ctk.CTkLabel(
            wrap,
            text="🎵 Подключение TikTok Studio (Chrome CDP)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", padx=16, pady=(14, 8))
        tb = ctk.CTkTextbox(wrap, fg_color=COLOR_INPUT, font=ctk.CTkFont(size=13), wrap="word")
        tb.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        tb.insert("1.0", TIKTOK_SETUP_HELP_TEXT)
        tb.configure(state="disabled")
        ctk.CTkButton(wrap, text="Понятно", height=36, corner_radius=10, command=dlg.destroy).pack(pady=(0, 12))

    def _refresh_tt_status_label(self) -> None:
        self._update_sidebar_live_summary()
        if not hasattr(self, "tt_status_lbl"):
            return
        info = self.tt_uploader.get_auth_info()
        today_cnt, _ = self.tt_uploader.get_today_upload_stats()
        max_day = max(1, int(self.tt_uploader.cfg.get("max_per_day", 12)))
        if info.get("logged_in"):
            uname = str(info.get("username") or "").strip()
            u_txt = f" ({uname})" if uname else ""
            if today_cnt >= max_day:
                self.tt_status_lbl.configure(
                    text=f"🟡 TikTok Studio подключён{u_txt} • Лимит дня: {today_cnt}/{max_day}",
                    text_color=COLOR_YELLOW,
                )
            else:
                self.tt_status_lbl.configure(
                    text=f"🟢 TikTok Studio подключён{u_txt} • Сегодня залито: {today_cnt}/{max_day}",
                    text_color=COLOR_GREEN,
                )
        elif self.tt_uploader.has_saved_profile():
            self.tt_status_lbl.configure(
                text="🔴 Сессия TikTok Studio истекла — нажмите «🔑 Войти в TikTok Studio (Chrome)»",
                text_color="#ff6b6b",
            )
        else:
            self.tt_status_lbl.configure(
                text="⚪ Нужен 1-разовый вход — нажмите «🔑 Войти в TikTok Studio (Chrome)»",
                text_color=COLOR_YELLOW,
            )

    def start_tiktok_login(self) -> None:
        if self._tt_busy:
            messagebox.showinfo("Подождите", "Сейчас уже выполняется операция с браузером TikTok Studio.")
            return
        ok_env, why_env = self.tt_uploader.is_studio_available()
        if not ok_env:
            messagebox.showwarning("Браузер не готов", why_env)
            return
        self.save_settings_from_ui(silent=True)
        self._tt_busy = True
        self.tt_login_btn.configure(text="⏳ Войдите в Chrome и закройте окно...", state="disabled")

        def _worker() -> None:
            try:
                ok, msg = self.tt_uploader.authorize_studio_browser(log_cb=lambda m: self.append_log(m, "cyan"))
                self.append_log(f"🎵 {msg}", "success" if ok else "warn")
                if ok:
                    with self._yt_cond:
                        if self._yt_candidates_pool and self.tt_uploader.seconds_until_next_auto_upload() <= 0.0:
                            now_ts = time.time()
                            self._yt_round_deadline_ts = (
                                min(self._yt_round_deadline_ts, now_ts)
                                if self._yt_round_deadline_ts > 0.0
                                else now_ts
                            )
                            self._save_top_pool_locked()
                        self._yt_cond.notify_all()

                def _done() -> None:
                    self._refresh_tt_status_label()
                    self.refresh_clips_gallery()
                    if ok:
                        messagebox.showinfo("TikTok Studio подключён!", msg)
                    else:
                        messagebox.showwarning("Вход не завершён", msg)

                self.after(0, _done)
            finally:
                self._tt_busy = False
                self.after(0, lambda: self.tt_login_btn.configure(text="🔑 Войти в TikTok Studio (Chrome)", state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    def check_tiktok_session(self) -> None:
        if self._tt_busy:
            messagebox.showinfo("Подождите", "Сейчас уже выполняется операция с браузером TikTok Studio.")
            return
        self.save_settings_from_ui(silent=True)
        self._tt_busy = True
        self.tt_check_btn.configure(text="⏳ Проверка...", state="disabled")

        def _worker() -> None:
            try:
                ok, msg = self.tt_uploader.verify_session()
                self.append_log(f"🎵 Проверка TikTok Studio: {msg}", "success" if ok else "warn")
                with self._yt_cond:
                    self._yt_cond.notify_all()
                self.after(0, self._refresh_tt_status_label)
                self.after(0, self.refresh_clips_gallery)
                self.after(0, lambda: messagebox.showinfo("Статус TikTok Studio", f"{'✅' if ok else '⚠️'} {msg}"))
            finally:
                self._tt_busy = False
                self.after(0, lambda: self.tt_check_btn.configure(text="🔍 Проверить сессию", state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    def _open_channel_analytics_dialog(self) -> None:
        clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
        stats = build_channel_analytics(
            clips_dir=clips_dir,
            channels=self.channels,
            yt_history=self.yt_uploader.get_all_uploads_history(),
            tt_history=self.tt_uploader.get_all_uploads_history(),
            clip_meta=self.yt_uploader.get_all_clip_meta(),
        )
        totals = stats["totals"]
        rows = stats["channels"]

        dlg = ctk.CTkToplevel(self)
        dlg.title("📊 Статистика по каналам")
        dlg.geometry("760x520")
        dlg.configure(fg_color=COLOR_BG)
        dlg.transient(self)
        dlg.grab_set()

        wrap = ctk.CTkFrame(dlg, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        wrap.pack(fill="both", expand=True, padx=14, pady=14)

        disk_str = f"{totals['disk_free_gb']:.1f} ГБ" if totals["disk_free_gb"] >= 0 else "—"
        ctk.CTkLabel(
            wrap,
            text="📊 Статистика публикаций и клипов по каналам",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=COLOR_TEXT,
        ).pack(anchor="w", padx=16, pady=(14, 6))

        ctk.CTkLabel(
            wrap,
            text=(
                f"📺 YouTube: {totals['yt_total']} (сегодня: {totals['yt_today']})   •   "
                f"🎵 TikTok: {totals['tt_total']} (сегодня: {totals['tt_today']})   •   "
                f"🎬 Клипов на диске: {totals['clips_on_disk']}   •   "
                f"💾 Свободно: {disk_str}"
            ),
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_CYAN,
        ).pack(anchor="w", padx=16, pady=(0, 10))

        hdr = ctk.CTkFrame(wrap, corner_radius=8, fg_color=COLOR_INPUT)
        hdr.pack(fill="x", padx=16, pady=(0, 4))
        for col_w, txt in ((180, "Канал"), (130, "YT (всего / сег.)"), (130, "TT (всего / сег.)"), (90, "На диске"), (150, "Последняя выгрузка")):
            ctk.CTkLabel(
                hdr,
                text=txt,
                width=col_w,
                anchor="w",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COLOR_MUTED,
            ).pack(side="left", padx=6, pady=6)

        tbl = ctk.CTkScrollableFrame(wrap, corner_radius=8, fg_color="#13131a")
        tbl.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        for r in rows:
            line = ctk.CTkFrame(tbl, fg_color="transparent")
            line.pack(fill="x", pady=2)
            last_lbl = r["last_upload_at"][:16] if r["last_upload_at"] else "—"
            vals = (
                (180, f"@{r['channel']}", COLOR_TEXT),
                (130, f"{r['yt_total']} / {r['yt_today']}", COLOR_GREEN if r["yt_total"] > 0 else COLOR_MUTED),
                (130, f"{r['tt_total']} / {r['tt_today']}", COLOR_CYAN if r["tt_total"] > 0 else COLOR_MUTED),
                (90, str(r["clips_on_disk"]), COLOR_YELLOW if r["clips_on_disk"] > 0 else COLOR_MUTED),
                (150, last_lbl, COLOR_MUTED),
            )
            for col_w, txt, col in vals:
                ctk.CTkLabel(
                    line,
                    text=txt,
                    width=col_w,
                    anchor="w",
                    font=ctk.CTkFont(size=12),
                    text_color=col,
                ).pack(side="left", padx=6, pady=2)

        ctk.CTkButton(
            wrap,
            text="Закрыть",
            height=36,
            width=120,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            command=dlg.destroy,
        ).pack(pady=(0, 12))

    def _enqueue_tiktok_manual_upload(
        self,
        video_path: Path,
        channel: str,
        caption: str,
        visibility: str,
        game_name: str = "",
    ) -> None:
        job = {
            "platform": "tiktok",
            "video_path": Path(video_path),
            "channel": channel,
            "caption": caption,
            "visibility": visibility,
            "game_name": game_name,
            "is_auto": False,
            "moment_tag": "",
            "transcript_text": "",
            "title": None,
            "description": None,
            "created_ts": time.time(),
        }
        with self._yt_cond:
            self._yt_manual_jobs.append(job)
            self._yt_cond.notify_all()
        self.append_log(f"🎵 [ручная заливка] Добавлен в очередь TikTok: {Path(video_path).name}", "cyan")

    def _open_tiktok_upload_dialog(self, video_path: Path) -> None:
        if not self.tt_uploader.is_logged_in_cached():
            if messagebox.askyesno(
                "Нужен вход в TikTok Studio",
                "Вы ещё не вошли в TikTok в Chrome.\nОткрыть Chrome для входа в TikTok Studio сейчас?",
            ):
                self.start_tiktok_login()
            return

        self.save_settings_from_ui(silent=True)
        meta = self.yt_uploader.get_clip_meta(video_path.name)
        ch = str(meta.get("channel") or "") or parse_channel_from_filename(video_path.name)
        m_tag = str(meta.get("moment_tag") or "")
        tr_txt = str(meta.get("transcript") or "")
        game_name = str(meta.get("game_name") or "")
        auto_caption = build_tiktok_caption(
            channel=ch,
            moment_tag=m_tag,
            transcript_text=tr_txt,
            extra_hashtags=str(self.tt_uploader.cfg.get("extra_hashtags", DEFAULT_TIKTOK_CFG["extra_hashtags"])),
            auto_caption=bool(self.tt_uploader.cfg.get("auto_caption", True)),
            game_name=game_name,
        )

        dlg = ctk.CTkToplevel(self)
        dlg.title("🎵 Публикация в TikTok")
        dlg.geometry("560x390")
        dlg.configure(fg_color=COLOR_BG)
        dlg.transient(self)
        dlg.grab_set()

        wrap = ctk.CTkFrame(dlg, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        wrap.pack(fill="both", expand=True, padx=14, pady=14)

        ctk.CTkLabel(
            wrap,
            text=f"🎵 Загрузка клипа в TikTok: {video_path.name}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_TEXT,
        ).pack(anchor="w", padx=16, pady=(14, 8))

        ctk.CTkLabel(wrap, text="Описание и хэштеги (до 2200 символов):", font=ctk.CTkFont(size=12, weight="bold")).pack(
            anchor="w", padx=16
        )
        cap_box = ctk.CTkTextbox(
            wrap, height=130, corner_radius=8, fg_color=COLOR_INPUT, border_width=1, border_color=COLOR_BORDER, font=ctk.CTkFont(size=12)
        )
        cap_box.insert("1.0", auto_caption)
        cap_box.pack(fill="x", padx=16, pady=(4, 10))

        ctk.CTkLabel(wrap, text="Кто может смотреть видео:", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=16)
        vis_var = ctk.StringVar(
            value=TT_VISIBILITY_CODE_TO_LABEL.get(
                str(self.tt_uploader.cfg.get("visibility", "public")),
                "🌍 Все (Public)",
            )
        )
        ctk.CTkOptionMenu(
            wrap,
            variable=vis_var,
            values=list(TT_VISIBILITY_LABELS_TO_CODE.keys()),
            height=34,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x", padx=16, pady=(4, 14))

        def _submit() -> None:
            c_val = (cap_box.get("1.0", "end") or "").strip()[:2200]
            v_code = TT_VISIBILITY_LABELS_TO_CODE.get(vis_var.get(), "public")
            dlg.destroy()
            self._enqueue_tiktok_manual_upload(
                video_path=video_path,
                channel=ch,
                caption=c_val,
                visibility=v_code,
                game_name=game_name,
            )

        btn_bar = ctk.CTkFrame(wrap, fg_color="transparent")
        btn_bar.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            btn_bar,
            text="🚀 Опубликовать в TikTok",
            height=40,
            corner_radius=10,
            fg_color="#00838f",
            hover_color="#0097a7",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=_submit,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            btn_bar,
            text="Отмена",
            height=40,
            width=100,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            command=dlg.destroy,
        ).pack(side="right")

    def _open_youtube_upload_dialog(self, video_path: Path) -> None:
        if not self.yt_uploader.is_logged_in_cached():
            if messagebox.askyesno(
                "Нужен вход в YouTube Studio",
                "Вы ещё не вошли в канал в Chrome.\nОткрыть Chrome для входа в YouTube Studio сейчас?",
            ):
                self.start_youtube_login()
            return

        self.save_settings_from_ui(silent=True)
        meta = self.yt_uploader.get_clip_meta(video_path.name)
        ch = str(meta.get("channel") or "") or parse_channel_from_filename(video_path.name)
        m_tag = str(meta.get("moment_tag") or "")
        tr_txt = str(meta.get("transcript") or "")
        game_name = str(meta.get("game_name") or "")
        auto_title, auto_desc = build_shorts_metadata(
            channel=ch,
            moment_tag=m_tag,
            transcript_text=tr_txt,
            extra_hashtags=str(self.yt_uploader.cfg.get("extra_hashtags", DEFAULT_YOUTUBE_CFG["extra_hashtags"])),
            title_hashtags=str(self.yt_uploader.cfg.get("title_hashtags", DEFAULT_YOUTUBE_CFG["title_hashtags"])),
            auto_title=bool(self.yt_uploader.cfg.get("auto_title", True)),
            game_name=game_name,
        )

        dlg = ctk.CTkToplevel(self)
        dlg.title("📺 Публикация в YouTube Shorts")
        dlg.geometry("560x440")
        dlg.configure(fg_color=COLOR_BG)
        dlg.transient(self)
        dlg.grab_set()

        wrap = ctk.CTkFrame(dlg, corner_radius=14, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER)
        wrap.pack(fill="both", expand=True, padx=14, pady=14)

        ctk.CTkLabel(
            wrap,
            text=f"📺 Загрузка клипа: {video_path.name}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_TEXT,
        ).pack(anchor="w", padx=16, pady=(14, 8))

        ctk.CTkLabel(wrap, text="Заголовок Shorts (до 100 символов):", font=ctk.CTkFont(size=12, weight="bold")).pack(
            anchor="w", padx=16
        )
        title_entry = ctk.CTkEntry(
            wrap, height=36, corner_radius=8, fg_color=COLOR_INPUT, border_color=COLOR_BORDER, font=ctk.CTkFont(size=13)
        )
        title_entry.insert(0, auto_title)
        title_entry.pack(fill="x", padx=16, pady=(4, 10))

        ctk.CTkLabel(wrap, text="Описание и хэштеги:", font=ctk.CTkFont(size=12, weight="bold")).pack(
            anchor="w", padx=16
        )
        desc_box = ctk.CTkTextbox(
            wrap, height=110, corner_radius=8, fg_color=COLOR_INPUT, border_width=1, border_color=COLOR_BORDER, font=ctk.CTkFont(size=12)
        )
        desc_box.insert("1.0", auto_desc)
        desc_box.pack(fill="x", padx=16, pady=(4, 10))

        ctk.CTkLabel(wrap, text="Уровень доступа:", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=16)
        vis_var = ctk.StringVar(
            value=YT_VISIBILITY_CODE_TO_LABEL.get(
                str(self.yt_uploader.cfg.get("visibility", "public")),
                "🌍 Открытый доступ (Public)",
            )
        )
        ctk.CTkOptionMenu(
            wrap,
            variable=vis_var,
            values=list(YT_VISIBILITY_LABELS_TO_CODE.keys()),
            height=34,
            corner_radius=8,
            fg_color=COLOR_INPUT,
            button_color=COLOR_PURPLE,
            button_hover_color=COLOR_PURPLE_HOVER,
        ).pack(fill="x", padx=16, pady=(4, 14))

        def _submit() -> None:
            t_val = (title_entry.get() or "").strip()[:100]
            d_val = (desc_box.get("1.0", "end") or "").strip()
            v_code = YT_VISIBILITY_LABELS_TO_CODE.get(vis_var.get(), "public")
            dlg.destroy()
            self._enqueue_youtube_upload(
                video_path=video_path,
                channel=ch,
                moment_tag="",
                transcript_text="",
                title=t_val,
                description=d_val,
                visibility=v_code,
                is_auto=False,
                game_name=game_name,
            )

        btn_bar = ctk.CTkFrame(wrap, fg_color="transparent")
        btn_bar.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            btn_bar,
            text="🚀 Опубликовать в YouTube Shorts",
            height=40,
            corner_radius=10,
            fg_color="#c4302b",
            hover_color="#e53935",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=_submit,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            btn_bar,
            text="Отмена",
            height=40,
            width=100,
            corner_radius=10,
            fg_color=COLOR_INPUT,
            hover_color="#323242",
            command=dlg.destroy,
        ).pack(side="right")

    def _is_clip_uploaded_everywhere(self, filename: str) -> bool:
        yt_on = bool(self.yt_uploader.cfg.get("enabled", False)) and bool(
            self.yt_uploader.cfg.get("auto_upload", True)
        )
        tt_on = bool(self.tt_uploader.cfg.get("enabled", False)) and bool(
            self.tt_uploader.cfg.get("auto_upload", True)
        )
        enabled_uploaders = []
        if yt_on:
            enabled_uploaders.append(self.yt_uploader)
        if tt_on:
            enabled_uploaders.append(self.tt_uploader)
        if not enabled_uploaders:
            return self.yt_uploader.get_uploaded_record(filename) is not None
        return all(u.get_uploaded_record(filename) is not None for u in enabled_uploaders)

    def _can_accept_into_auto_yt_queue(self, viral_score: float) -> tuple[bool, str]:
        """
        Клипы создаются ПОСТОЯННО — принимаем, если хотя бы одна включённая площадка
        (YouTube Shorts или TikTok) принимает данный рейтинг виральности.
        """
        yt_on = bool(self.yt_uploader.cfg.get("enabled", False))
        tt_on = bool(self.tt_uploader.cfg.get("enabled", False))
        if not yt_on and not tt_on:
            return True, ""
        yt_min = float(self.yt_uploader.cfg.get("min_viral_score", 0)) if yt_on else 1e9
        tt_min = float(self.tt_uploader.cfg.get("min_viral_score", 0)) if tt_on else 1e9
        if (yt_on and (yt_min <= 0 or viral_score >= yt_min)) or (tt_on and (tt_min <= 0 or viral_score >= tt_min)):
            return True, ""
        min_req = min(m for m in (yt_min, tt_min) if m < 1e8)
        return False, f"индекс виральности {viral_score:.0f} ниже порога авто-выкладки ({min_req:.0f})"

    def _save_top_pool_locked(self) -> None:
        """Сохраняет текущий ТОП-5 пул кандидатов в buffer/_top5_pool.json (вызывается под self._yt_cond)."""
        try:
            self._top_pool_path.parent.mkdir(parents=True, exist_ok=True)
            serialized: list[dict] = []
            for j in self._yt_candidates_pool:
                item = dict(j)
                item["video_path"] = str(j["video_path"])
                serialized.append(item)
            payload = {
                "deadline_ts": float(self._yt_round_deadline_ts),
                "pool": serialized,
            }
            atomic_write_text(
                self._top_pool_path,
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_top_pool_state(self) -> None:
        """
        Восстанавливает сохранённый ТОП-5 пул кандидатов после перезапуска приложения:
        - Пересчитывает безопасность (18+/бан-слова Shorts) и рейтинг по актуальным алгоритмам.
        - Подхватывает осиротевшие невыгруженные авто-клипы из clips/, удаляя слабые и оставляя ТОП-5.
        """
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        restored: list[dict] = []
        saved_dl = 0.0
        seen_names: set[str] = set()

        if self._top_pool_path.exists():
            try:
                raw = json.loads(self._top_pool_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("pool"), list):
                    saved_dl = float(raw.get("deadline_ts") or 0.0)
                    for it in raw["pool"]:
                        if not isinstance(it, dict) or not it.get("video_path"):
                            continue
                        vp = Path(str(it["video_path"]))
                        if not vp.exists() or vp.name in seen_names:
                            continue
                        if self._is_clip_uploaded_everywhere(vp.name):
                            continue
                        seen_names.add(vp.name)
                        job = dict(it)
                        job["video_path"] = vp
                        job["is_auto"] = True
                        job.pop("force_now", None)
                        tr_txt = str(job.get("transcript_text") or "")
                        w_cnt = int(job.get("words_cnt") or len(tr_txt.split()))
                        z_capped = min(12.0, max(0.0, float(job.get("z_score", 3.5))))
                        _, sp_note, is_low_val = evaluate_transcript_hype(tr_txt, words_cnt=w_cnt)
                        if is_low_val:
                            self.yt_uploader.delete_clip_and_siblings(vp, cleanup_all_other_clips=False)
                            continue
                        job["words_cnt"] = w_cnt
                        job["z_score"] = z_capped
                        job["speech_note"] = sp_note
                        job["hype_rank"] = compute_clip_hype_rank(
                            peak_score=float(job.get("peak_score", 40.0)),
                            z_score=z_capped,
                            viral_score=float(job.get("viral_score", 80.0)),
                            transcript_text=tr_txt,
                            words_cnt=w_cnt,
                            surge_ratio=float(job.get("surge_ratio", 0.0)),
                            reaction_ratio=float(job.get("reaction_ratio", 0.0)),
                            audio_z=float(job.get("audio_z", 0.0)),
                            sustained_windows=int(job.get("sustained_windows", 1)),
                            clip_call_users=int(job.get("clip_call_users", 0)),
                        )
                        restored.append(job)
            except Exception:
                pass

        # Подхватываем и пересчитываем любые авто-клипы с метаданными из clips/, не вошедшие в JSON
        clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
        if clips_dir.exists():
            for mp4 in sorted(clips_dir.glob("*.mp4")):
                if mp4.name in seen_names:
                    continue
                low = mp4.name.lower()
                if low.startswith(("test_", "тест_")) or "_test_" in low:
                    continue
                try:
                    if mp4.stat().st_size < 100_000:
                        continue
                except OSError:
                    continue
                if self._is_clip_uploaded_everywhere(mp4.name):
                    continue
                meta = self.yt_uploader.get_clip_meta(mp4.name)
                if not meta or meta.get("is_manual"):
                    continue
                seen_names.add(mp4.name)
                m_sc = re.search(r"_score(\d+)", low)
                pk = float(m_sc.group(1)) if m_sc else 40.0
                tr_txt = str(meta.get("transcript") or "")
                w_cnt = len(tr_txt.split())
                _, sp_note, is_low_val = evaluate_transcript_hype(tr_txt, words_cnt=w_cnt)
                if is_low_val:
                    self.yt_uploader.delete_clip_and_siblings(mp4, cleanup_all_other_clips=False)
                    continue
                ch_name = str(meta.get("channel") or parse_channel_from_filename(mp4.name) or "twitch")
                m_tag = str(meta.get("moment_tag") or "🔥 Хайп")
                v_sc = min(100.0, 40.0 + pk * 0.4)
                h_rank = compute_clip_hype_rank(
                    peak_score=pk,
                    z_score=3.5,
                    viral_score=v_sc,
                    transcript_text=tr_txt,
                    words_cnt=w_cnt,
                )
                restored.append(
                    {
                        "video_path": mp4,
                        "channel": ch_name,
                        "moment_tag": m_tag,
                        "transcript_text": tr_txt,
                        "title": None,
                        "description": None,
                        "visibility": None,
                        "is_auto": True,
                        "viral_score": v_sc,
                        "peak_score": pk,
                        "z_score": 3.5,
                        "words_cnt": w_cnt,
                        "speech_note": sp_note,
                        "hype_rank": h_rank,
                        "created_ts": float(meta.get("ts") or mp4.stat().st_mtime),
                    }
                )

        restored, dropped = select_diverse_top_pool(restored, max_pool, max_per_channel=2)
        for d_job in dropped:
            self.yt_uploader.delete_clip_and_siblings(Path(d_job["video_path"]), cleanup_all_other_clips=False)

        with self._yt_cond:
            self._yt_candidates_pool = restored
            if restored:
                if saved_dl > 0.0:
                    self._yt_round_deadline_ts = saved_dl
                else:
                    interval_sec = max(0.0, float(self.yt_uploader.cfg.get("min_interval_minutes", 180)) * 60.0)
                    wait_from_last = self.yt_uploader.seconds_until_next_auto_upload()
                    if wait_from_last > 60.0:
                        eff_wait = wait_from_last + random.uniform(4.0 * 60.0, 17.0 * 60.0)
                    else:
                        eff_wait = (min(interval_sec, 12.0 * 60.0) + random.uniform(0.0, 180.0)) if interval_sec > 0 else 0.0
                    self._yt_round_deadline_ts = time.time() + eff_wait
            else:
                self._yt_round_deadline_ts = 0.0
            self._save_top_pool_locked()

    def _enqueue_youtube_upload(
        self,
        video_path: Path,
        channel: str,
        moment_tag: str = "",
        transcript_text: str = "",
        title: Optional[str] = None,
        description: Optional[str] = None,
        visibility: Optional[str] = None,
        is_auto: bool = False,
        viral_score: float = 100.0,
        peak_score: float = 50.0,
        z_score: float = 4.0,
        words_cnt: int = 0,
        surge_ratio: float = 0.0,
        reaction_ratio: float = 0.0,
        audio_z: float = 0.0,
        sustained_windows: int = 1,
        clip_call_users: int = 0,
        game_name: str = "",
    ) -> None:
        hype_rank = compute_clip_hype_rank(
            peak_score=peak_score,
            z_score=z_score,
            viral_score=viral_score,
            transcript_text=transcript_text,
            words_cnt=words_cnt,
            surge_ratio=surge_ratio,
            reaction_ratio=reaction_ratio,
            audio_z=audio_z,
            sustained_windows=sustained_windows,
            clip_call_users=clip_call_users,
        )
        _sp_delta, sp_note, _is_bait = evaluate_transcript_hype(transcript_text, words_cnt=words_cnt)
        job = {
            "video_path": Path(video_path),
            "channel": channel,
            "moment_tag": moment_tag,
            "transcript_text": transcript_text,
            "game_name": game_name,
            "title": title,
            "description": description,
            "visibility": visibility,
            "is_auto": is_auto,
            "viral_score": float(viral_score),
            "peak_score": float(peak_score),
            "z_score": float(z_score),
            "words_cnt": int(words_cnt),
            "surge_ratio": float(surge_ratio),
            "reaction_ratio": float(reaction_ratio),
            "audio_z": float(audio_z),
            "sustained_windows": int(sustained_windows),
            "clip_call_users": int(clip_call_users),
            "speech_note": sp_note,
            "hype_rank": hype_rank,
            "created_ts": time.time(),
        }

        if not is_auto:
            with self._yt_cond:
                self._yt_manual_jobs.append(job)
                self._yt_cond.notify_all()
            self.append_log(f"📺 [ручная заливка] Добавлен в очередь YouTube Shorts: {Path(video_path).name}", "cyan")
            return

        # РЕЖИМ НЕПРЕРЫВНОГО «ТОП-5 ЛУЧШИХ»:
        # 1. Клипы создаются ПОСТОЯННО — даже если дневной лимит YouTube исчерпан или идёт пауза между публикациями.
        # 2. В папке clips/ хранятся ТОЛЬКО ТОП-5 лучших клипов по рейтингу хайпа (№1..№5);
        #    любой 6-й (самый слабый) клип немедленно удаляется с диска.
        # 3. Когда приходит время публикации и дневной лимит свободен, публикуется №1 ЛУЧШИЙ клип и удаляется,
        #    а №2..№5 остаются в пуле (становятся №1..№4) и продолжают соревноваться с новыми клипами!
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        interval_sec = max(0.0, float(self.yt_uploader.cfg.get("min_interval_minutes", 180)) * 60.0)
        prev_leader_info = ""
        is_new_leader = False
        first_in_round = False
        made_top = True
        my_pos = 1
        total_cand = 1
        rem_min = 0
        top_tail_rank = hype_rank
        dropped_jobs: list[dict] = []
        limit_reached, today_cnt, max_day = self.yt_uploader.is_daily_limit_reached()

        dup_dropped = False
        with self._yt_cond:
            now_ts = time.time()
            new_name = Path(video_path).name
            self._yt_candidates_pool = [
                j
                for j in self._yt_candidates_pool
                if Path(j["video_path"]).exists() and Path(j["video_path"]).name != new_name
            ]
            self._yt_candidates_pool.sort(
                key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
                reverse=True,
            )

            dup_job = find_duplicate_clip_in_pool(job, self._yt_candidates_pool)
            if dup_job is not None:
                if hype_rank > float(dup_job.get("hype_rank", 0.0)):
                    self._yt_candidates_pool = [j for j in self._yt_candidates_pool if j is not dup_job]
                    dropped_jobs.append(dup_job)
                else:
                    dropped_jobs.append(job)
                    dup_dropped = True
                    made_top = False
                    self._save_top_pool_locked()

            if not dup_dropped:
                prev_top = self._yt_candidates_pool[0] if self._yt_candidates_pool else None
                if prev_top is not None:
                    prev_top_rank = float(prev_top.get("hype_rank", 0.0))
                    prev_leader_info = f"@{prev_top['channel']} (хайп {prev_top_rank:.0f})"
                else:
                    prev_top_rank = -1e9
                    first_in_round = True

                self._yt_candidates_pool.append(job)
                self._yt_candidates_pool, pool_dropped = select_diverse_top_pool(
                    self._yt_candidates_pool, max_pool, max_per_channel=2
                )
                dropped_jobs.extend(pool_dropped)

                if first_in_round or self._yt_round_deadline_ts <= 0.0:
                    wait_from_last = self.yt_uploader.seconds_until_next_auto_upload()
                    human_jitter_sec = compute_jitter_seconds(self.cfg.get("schedule"), interval_sec)
                    if wait_from_last > 60.0:
                        eff_wait = wait_from_last + human_jitter_sec
                    else:
                        eff_wait = (min(interval_sec, 12.0 * 60.0) + random.uniform(0.0, 180.0)) if interval_sec > 0 else 0.0
                    self._yt_round_deadline_ts = now_ts + eff_wait

                total_cand = len(self._yt_candidates_pool)
                top_tail_rank = float(self._yt_candidates_pool[-1].get("hype_rank", 0.0)) if self._yt_candidates_pool else hype_rank
                pos_found = next((i for i, j in enumerate(self._yt_candidates_pool, 1) if j is job), None)
                if pos_found is None:
                    made_top = False
                    my_pos = max_pool + 1
                else:
                    made_top = True
                    my_pos = pos_found
                    is_new_leader = (not first_in_round) and my_pos == 1 and hype_rank >= prev_top_rank

                wait_eff = max(max(0.0, self._yt_round_deadline_ts - now_ts), self.yt_uploader.seconds_until_next_auto_upload())
                rem_min = max(1, int(round(wait_eff / 60.0))) if wait_eff >= 30 else 0
                self._save_top_pool_locked()
                self._yt_cond.notify_all()

        # Удаляем вытесненные за пределы ТОП-5 / дублированные клипы вне блокировки self._yt_cond
        deleted_labels: list[str] = []
        for d_job in dropped_jobs:
            dp = Path(d_job["video_path"])
            self.yt_uploader.delete_clip_and_siblings(dp, cleanup_all_other_clips=False)
            if d_job is not job:
                deleted_labels.append(f"@{d_job.get('channel', '?')} ({float(d_job.get('hype_rank', 0.0)):.0f})")

        if dup_dropped:
            self.append_log(
                f"🔁 [@{channel}] Пропущен дубликат момента (хайп {hype_rank:.0f}) — в ТОП-{max_pool} оставлена более сильная версия.",
                "muted",
            )
            self.after(0, self.refresh_clips_gallery)
            self.after(0, self._refresh_yt_status_label)
            return

        yt_on = bool(self.yt_uploader.cfg.get("enabled", False)) and bool(self.yt_uploader.cfg.get("auto_upload", True))
        tt_on = bool(self.tt_uploader.cfg.get("enabled", False)) and bool(self.tt_uploader.cfg.get("auto_upload", True))
        yt_log = self.yt_uploader.is_logged_in_cached()
        tt_log = self.tt_uploader.is_logged_in_cached()
        if not yt_on and not tt_on:
            status_tail = "авто-заливка выкл., копим ТОП-5 на ПК"
        elif not (yt_on and yt_log) and not (tt_on and tt_log):
            status_tail = "⚠️ требуется вход в YouTube / TikTok Studio — откройте Настройки (ТОП-5 сохранён)"
        elif limit_reached and (not tt_on or not tt_log or self.tt_uploader.is_daily_limit_reached()[0]):
            status_tail = f"лимит дня — ждёт 00:00, ТОП-{max_pool} продолжает обновляться"
        elif rem_min > 0:
            status_tail = f"до публикации №1 ~{rem_min} мин"
        else:
            status_tail = "публикация №1 сейчас"

        if not made_top:
            self.append_log(
                f"🗑 [@{channel}] Не попал в ТОП-{max_pool} (хайп {hype_rank:.0f} < порог ТОП-{max_pool}: {top_tail_rank:.0f}, "
                f"🧠 речь: {sp_note}) — клип сразу удалён с ПК.",
                "muted",
            )
        elif first_in_round:
            self.append_log(
                f"👑 [@{channel}] Стартовал ТОП-{max_pool}! Лидер №1 (хайп {hype_rank:.0f}, пик чата {peak_score:.0f}, "
                f"🧠 речь: {sp_note}) • {status_tail}.",
                "cyan",
            )
        elif is_new_leader:
            disp_txt = f" • 🗑 вытеснен из ТОП-{max_pool}: {', '.join(deleted_labels)}" if deleted_labels else ""
            self.append_log(
                f"👑🔥 [@{channel}] НОВЫЙ ЛИДЕР ТОП-{max_pool} (№1 из {total_cand}/{max_pool} • хайп {hype_rank:.0f}, "
                f"🧠 речь: {sp_note} — обошёл {prev_leader_info}{disp_txt}) • {status_tail}!",
                "success",
            )
        else:
            disp_txt = f" • 🗑 вытеснен из ТОП-{max_pool}: {', '.join(deleted_labels)}" if deleted_labels else ""
            self.append_log(
                f"🏆 [@{channel}] Вошёл в ТОП-{max_pool}: место №{my_pos} из {total_cand}/{max_pool} (хайп {hype_rank:.0f}, "
                f"🧠 речь: {sp_note} • лидер {prev_leader_info}{disp_txt}) • {status_tail}.",
                "info",
            )
        self.after(0, self.refresh_clips_gallery)
        self.after(0, self._refresh_yt_status_label)

    def _requeue_auto_job_into_top_pool(self, job: dict, backoff_sec: float = 0.0) -> None:
        """Возвращает невыгруженный авто-клип обратно в ТОП-5 пул (если файл ещё на диске)."""
        vp = Path(job["video_path"])
        if not vp.exists():
            return
        max_pool = max(1, int(self.yt_uploader.cfg.get("top_pool_size", MAX_TOP_CLIPS)))
        dropped: list[dict] = []
        with self._yt_cond:
            self._yt_candidates_pool = [
                j
                for j in self._yt_candidates_pool
                if Path(j["video_path"]).exists() and Path(j["video_path"]).name != vp.name
            ]
            self._yt_candidates_pool.append(job)
            self._yt_candidates_pool, dropped = select_diverse_top_pool(
                self._yt_candidates_pool, max_pool, max_per_channel=2
            )
            if backoff_sec > 0.0:
                self._yt_round_deadline_ts = max(self._yt_round_deadline_ts, time.time() + backoff_sec)
            self._save_top_pool_locked()
            self._yt_cond.notify_all()
        for d_job in dropped:
            self.yt_uploader.delete_clip_and_siblings(Path(d_job["video_path"]), cleanup_all_other_clips=False)

    def _pending_platforms_for_job(self, job: dict, force_now: bool = False) -> tuple[bool, bool]:
        vp_name = Path(job["video_path"]).name
        v_sc = float(job.get("viral_score", 100.0))

        yt_auto = bool(self.yt_uploader.cfg.get("enabled", False)) and bool(self.yt_uploader.cfg.get("auto_upload", True))
        yt_logged = self.yt_uploader.is_logged_in_cached()
        yt_lim = self.yt_uploader.is_daily_limit_reached()[0]
        yt_min = float(self.yt_uploader.cfg.get("min_viral_score", 0))
        yt_viral_ok = True if (force_now or yt_min <= 0) else (v_sc >= yt_min)
        yt_pending = (
            (yt_auto or force_now)
            and yt_logged
            and (not yt_lim)
            and yt_viral_ok
            and (self.yt_uploader.get_uploaded_record(vp_name) is None)
        )

        tt_auto = bool(self.tt_uploader.cfg.get("enabled", False)) and bool(self.tt_uploader.cfg.get("auto_upload", True))
        tt_logged = self.tt_uploader.is_logged_in_cached()
        tt_lim = self.tt_uploader.is_daily_limit_reached()[0]
        tt_min = float(self.tt_uploader.cfg.get("min_viral_score", 0))
        tt_viral_ok = True if (force_now or tt_min <= 0) else (v_sc >= tt_min)
        tt_pending = (
            (tt_auto or force_now)
            and tt_logged
            and (not tt_lim)
            and tt_viral_ok
            and (self.tt_uploader.get_uploaded_record(vp_name) is None)
        )
        return yt_pending, tt_pending

    def _yt_worker_loop(self) -> None:
        while True:
            try:
                job: Optional[dict] = None
                yt_pending = False
                tt_pending = False
                with self._yt_cond:
                    while True:
                        if self._yt_manual_jobs:
                            job = self._yt_manual_jobs.pop(0)
                            break

                        before_len = len(self._yt_candidates_pool)
                        self._yt_candidates_pool = [
                            j for j in self._yt_candidates_pool if Path(j["video_path"]).exists()
                        ]
                        if len(self._yt_candidates_pool) != before_len:
                            self._save_top_pool_locked()

                        if self._yt_candidates_pool:
                            self._yt_candidates_pool.sort(
                                key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
                                reverse=True,
                            )
                            top_job = self._yt_candidates_pool[0]
                            force_now = bool(top_job.get("force_now", False))
                            yt_p, tt_p = self._pending_platforms_for_job(top_job, force_now=force_now)

                            if yt_p or tt_p:
                                win_wait, _win_lbl = (0.0, "") if force_now else seconds_until_publish_window(self.cfg.get("schedule"))
                                if win_wait > 0.5:
                                    self._yt_cond.wait(timeout=min(15.0, win_wait))
                                    continue
                                now_ts = time.time()
                                wait_round = 0.0 if force_now else max(0.0, self._yt_round_deadline_ts - now_ts)
                                if force_now:
                                    wait_api = 0.0
                                else:
                                    waits = []
                                    if yt_p:
                                        waits.append(self.yt_uploader.seconds_until_next_auto_upload())
                                    if tt_p:
                                        waits.append(self.tt_uploader.seconds_until_next_auto_upload())
                                    wait_api = min(waits) if waits else 0.0
                                wait_sec = max(wait_round, wait_api)
                                if wait_sec <= 0.5:
                                    job = self._yt_candidates_pool.pop(0)
                                    job["total_candidates"] = len(self._yt_candidates_pool) + 1
                                    yt_pending, tt_pending = yt_p, tt_p
                                    if self._yt_candidates_pool:
                                        intervals = []
                                        if bool(self.yt_uploader.cfg.get("enabled", False)):
                                            intervals.append(max(0.0, float(self.yt_uploader.cfg.get("min_interval_minutes", 120)) * 60.0))
                                        if bool(self.tt_uploader.cfg.get("enabled", False)):
                                            intervals.append(max(0.0, float(self.tt_uploader.cfg.get("min_interval_minutes", 120)) * 60.0))
                                        interval_sec = min(intervals) if intervals else 7200.0
                                        jitter_sec = compute_jitter_seconds(self.cfg.get("schedule"), interval_sec)
                                        self._yt_round_deadline_ts = now_ts + interval_sec + jitter_sec
                                    else:
                                        self._yt_round_deadline_ts = 0.0
                                    break
                                self._yt_cond.wait(timeout=min(5.0, wait_sec))
                                continue

                            self._yt_cond.wait(timeout=15.0)
                            continue
                        self._yt_cond.wait(timeout=5.0)

                if job is None:
                    continue

                try:
                    vp = Path(job["video_path"])
                    if not vp.exists():
                        continue

                    if not job["is_auto"]:
                        plat = str(job.get("platform") or "youtube").lower()
                        if plat == "tiktok":
                            self._tt_busy = True
                            self._tt_uploading = True
                            self._uploading_platform = "tiktok"
                            self._ui_call(self._update_sidebar_live_summary)
                            self._ui_call(self.refresh_clips_gallery)
                            tt_res = self.tt_uploader.upload_video(
                                video_path=vp,
                                caption=job.get("caption"),
                                channel=job["channel"],
                                moment_tag=job["moment_tag"],
                                transcript_text=job["transcript_text"],
                                visibility=job["visibility"],
                                is_auto=False,
                                log_cb=lambda m: self.append_log(m, "cyan"),
                                game_name=str(job.get("game_name") or ""),
                            )
                            if tt_res.ok:
                                url_part = f" -> {tt_res.video_url}" if tt_res.video_url else ""
                                self.append_log(f"✅🎵 ОПУБЛИКОВАНО В TIKTOK [{tt_res.actual_privacy}]{url_part}", "success")
                            else:
                                self.append_log(f"❌🎵 Ошибка загрузки в TikTok: {tt_res.error}", "spike")
                                if tt_res.needs_login or tt_res.captcha_required:
                                    self._ui_call(
                                        lambda e=tt_res.error: messagebox.showwarning("TikTok Studio", e),
                                    )
                        else:
                            self._yt_busy = True
                            self._yt_uploading = True
                            self._uploading_platform = "youtube"
                            self._ui_call(self._update_sidebar_live_summary)
                            self._ui_call(self.refresh_clips_gallery)
                            res = self.yt_uploader.upload_video(
                                video_path=vp,
                                title=job["title"],
                                description=job["description"],
                                channel=job["channel"],
                                moment_tag=job["moment_tag"],
                                transcript_text=job["transcript_text"],
                                visibility=job["visibility"],
                                is_auto=False,
                                log_cb=lambda m: self.append_log(m, "cyan"),
                                game_name=str(job.get("game_name") or ""),
                            )
                            if res.ok:
                                url_part = f" -> {res.video_url}" if res.video_url else ""
                                self.append_log(
                                    f"✅📺 ОПУБЛИКОВАНО В YOUTUBE SHORTS [{res.actual_privacy}]: «{res.title}»{url_part}",
                                    "success",
                                )
                                if res.warning:
                                    self.append_log(f"⚠️📺 {res.warning}", "warn")
                            else:
                                self.append_log(f"❌📺 Ошибка загрузки в YouTube: {res.error}", "spike")
                                if res.needs_login:
                                    self._ui_call(
                                        lambda e=res.error: messagebox.showwarning("Требуется вход в YouTube Studio", e),
                                    )
                        self._ui_call(self.refresh_clips_gallery)
                        self._ui_call(self._refresh_yt_status_label)
                        self._ui_call(self._refresh_tt_status_label)
                        continue

                    # Авто-публикация лидера №1 на все готовые площадки (delete_local=False, удаляем только после всех)
                    force_now = bool(job.get("force_now", False))
                    yt_p, tt_p = self._pending_platforms_for_job(job, force_now=force_now)
                    if not yt_p and not tt_p:
                        if self._is_clip_uploaded_everywhere(vp.name):
                            with self._yt_cond:
                                self._save_top_pool_locked()
                        else:
                            self._requeue_auto_job_into_top_pool(job, backoff_sec=0.0)
                        self._ui_call(self.refresh_clips_gallery)
                        self._ui_call(self._refresh_yt_status_label)
                        self._ui_call(self._refresh_tt_status_label)
                        continue

                    tot_cand = int(job.get("total_candidates", 1))
                    plat_names = " + ".join(p for p, fl in (("YouTube Shorts", yt_p), ("TikTok", tt_p)) if fl)
                    self.append_log(
                        f"🏆 Отбор завершён! Публикую лидера №1 из {tot_cand} (@{job['channel']}, хайп {job.get('hype_rank', 0):.0f}) в {plat_names}...",
                        "success",
                    )

                    yt_ok = False
                    tt_ok = False
                    needs_retry = False
                    retry_backoff = 0.0

                    if yt_p and vp.exists():
                        self._yt_busy = True
                        self._yt_uploading = True
                        self._uploading_platform = "youtube"
                        self._ui_call(self._update_sidebar_live_summary)
                        self._ui_call(self.refresh_clips_gallery)
                        res = self.yt_uploader.upload_video(
                            video_path=vp,
                            title=job["title"],
                            description=job["description"],
                            channel=job["channel"],
                            moment_tag=job["moment_tag"],
                            transcript_text=job["transcript_text"],
                            visibility=job["visibility"],
                            is_auto=True,
                            delete_local=False,
                            log_cb=lambda m: self.append_log(m, "cyan"),
                            game_name=str(job.get("game_name") or ""),
                            ai_enhancer=self.ai_enhancer,
                        )
                        self._yt_uploading = False
                        self._yt_busy = False
                        if res.ok:
                            yt_ok = True
                            url_part = f" -> {res.video_url}" if res.video_url else ""
                            self.append_log(
                                f"✅📺 ОПУБЛИКОВАНО В YOUTUBE SHORTS [{res.actual_privacy}]: «{res.title}»{url_part}",
                                "success",
                            )
                            if res.warning:
                                self.append_log(f"⚠️📺 {res.warning}", "warn")
                        else:
                            self.append_log(f"❌📺 Ошибка загрузки в YouTube: {res.error}", "spike")
                            err_l = (res.error or "").lower()
                            if res.needs_login:
                                needs_retry = True
                                retry_backoff = max(retry_backoff, 60.0)
                            elif "предел" in err_l or "limit" in err_l or "квота" in err_l or "ограничил" in err_l:
                                needs_retry = True
                                retry_backoff = max(retry_backoff, 30.0 * 60.0)
                            else:
                                retries = int(job.get("yt_retry_count", 0)) + 1
                                if retries <= 3:
                                    job["yt_retry_count"] = retries
                                    needs_retry = True
                                    retry_backoff = max(retry_backoff, 5.0 * 60.0)
                                    self.append_log(f"🔁📺 Повтор YouTube ({retries}/3) через 5 мин.", "warn")

                    if tt_p and vp.exists():
                        self._tt_busy = True
                        self._tt_uploading = True
                        self._uploading_platform = "tiktok"
                        self._ui_call(self._update_sidebar_live_summary)
                        self._ui_call(self.refresh_clips_gallery)
                        tt_res = self.tt_uploader.upload_video(
                            video_path=vp,
                            caption=None,
                            channel=job["channel"],
                            moment_tag=job["moment_tag"],
                            transcript_text=job["transcript_text"],
                            visibility=None,
                            is_auto=True,
                            delete_local=False,
                            log_cb=lambda m: self.append_log(m, "cyan"),
                            game_name=str(job.get("game_name") or ""),
                            ai_enhancer=self.ai_enhancer,
                        )
                        self._tt_uploading = False
                        self._tt_busy = False
                        if tt_res.ok:
                            tt_ok = True
                            url_part = f" -> {tt_res.video_url}" if tt_res.video_url else ""
                            self.append_log(
                                f"✅🎵 ОПУБЛИКОВАНО В TIKTOK [{tt_res.actual_privacy}]{url_part}",
                                "success",
                            )
                        else:
                            self.append_log(f"❌🎵 Ошибка загрузки в TikTok: {tt_res.error}", "spike")
                            err_l = (tt_res.error or "").lower()
                            if tt_res.needs_login:
                                needs_retry = True
                                retry_backoff = max(retry_backoff, 60.0)
                            elif tt_res.captcha_required or "limit" in err_l or "лимит" in err_l:
                                needs_retry = True
                                retry_backoff = max(retry_backoff, 30.0 * 60.0)
                                if tt_res.captcha_required:
                                    self.append_log(
                                        "⏸🎵 TikTok запросил капчу — файл сохранён, повтор через 30 мин (пройдите проверку вручную в Chrome).",
                                        "warn",
                                    )
                            else:
                                retries = int(job.get("tt_retry_count", 0)) + 1
                                if retries <= 3:
                                    job["tt_retry_count"] = retries
                                    needs_retry = True
                                    retry_backoff = max(retry_backoff, 5.0 * 60.0)
                                    self.append_log(f"🔁🎵 Повтор TikTok ({retries}/3) через 5 мин.", "warn")

                    if needs_retry and vp.exists():
                        job.pop("force_now", None)
                        self._requeue_auto_job_into_top_pool(job, backoff_sec=retry_backoff)
                    else:
                        if should_delete_after_multi_upload(
                            yt_ok=yt_ok,
                            tt_ok=tt_ok,
                            yt_delete_cfg=bool(self.yt_uploader.cfg.get("delete_after_upload", True)),
                            tt_delete_cfg=bool(self.tt_uploader.cfg.get("delete_after_upload", True)),
                            needs_retry=False,
                        ):
                            self.yt_uploader.delete_clip_and_siblings(vp, cleanup_all_other_clips=False)
                            with self._yt_cond:
                                self._save_top_pool_locked()
                                rem_in_pool = sum(1 for j in self._yt_candidates_pool if Path(j["video_path"]).exists())
                            self.append_log(f"🗑 Опубликованный клип удалён с ПК (в ТОП-5 осталось: {rem_in_pool}).", "muted")
                        else:
                            with self._yt_cond:
                                self._save_top_pool_locked()

                    self._ui_call(self.refresh_clips_gallery)
                    self._ui_call(self._refresh_yt_status_label)
                    self._ui_call(self._refresh_tt_status_label)
                except Exception as exc:
                    self.append_log(f"❌ Сбой загрузчика публикаций: {exc!r}", "spike")
                    if job["is_auto"] and Path(job["video_path"]).exists():
                        job.pop("force_now", None)
                        retries = int(job.get("retry_count", 0)) + 1
                        if retries <= 3:
                            job["retry_count"] = retries
                            self._requeue_auto_job_into_top_pool(job, backoff_sec=5.0 * 60.0)
                finally:
                    self._yt_uploading = False
                    self._yt_busy = False
                    self._tt_uploading = False
                    self._tt_busy = False
                    self._uploading_platform = ""
                    self._ui_call(self._refresh_yt_status_label)
                    self._ui_call(self._refresh_tt_status_label)
            except Exception as outer_exc:
                self._yt_uploading = False
                self._yt_busy = False
                self._tt_uploading = False
                self._tt_busy = False
                self._uploading_platform = ""
                self.append_log(f"❌ Сбой цикла публикаций: {outer_exc!r}", "spike")
                time.sleep(2.0)

    # =================== ЛОГИКА ОБУЧЕНИЯ И МОНИТОРИНГА ===================

    def _on_log_filter_change(self, val: str) -> None:
        self._log_important_only = "важное" in str(val).lower()
        self._log_inserting = True
        try:
            self.log_text.tag_config("muted", elide=self._log_important_only)
            if self._log_autoscroll:
                self.log_text.see("end")
        finally:
            self._log_inserting = False

    def _update_log_autoscroll_btn(self) -> None:
        if not hasattr(self, "log_autoscroll_btn"):
            return
        if self._log_autoscroll:
            self.log_autoscroll_btn.configure(
                text="⬇ Автопрокрутка",
                fg_color=COLOR_INPUT,
                text_color=COLOR_CYAN,
            )
        else:
            self.log_autoscroll_btn.configure(
                text="⬇ Вниз (пауза)",
                fg_color="#3b264d",
                text_color=COLOR_YELLOW,
            )

    def _on_log_yscroll(self, first: str, last: str) -> None:
        if hasattr(self, "log_scrollbar"):
            self.log_scrollbar.set(first, last)
        if getattr(self, "_log_inserting", False):
            return
        try:
            at_bottom = float(last) >= 0.96
        except Exception:
            at_bottom = True
        if at_bottom and not self._log_autoscroll:
            self._log_autoscroll = True
            self._update_log_autoscroll_btn()
        elif not at_bottom and self._log_autoscroll:
            self._log_autoscroll = False
            self._update_log_autoscroll_btn()

    def _scroll_log_to_bottom(self) -> None:
        self._log_autoscroll = True
        self._update_log_autoscroll_btn()
        self._log_inserting = True
        try:
            self.log_text.see("end")
        finally:
            self._log_inserting = False

    def _clear_log(self) -> None:
        self._log_inserting = True
        try:
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.configure(state="disabled")
        finally:
            self._log_inserting = False
        self._log_autoscroll = True
        self._update_log_autoscroll_btn()

    def _on_log_mousewheel(self, event: tk.Event) -> str:
        if sys.platform.startswith("win"):
            lines = -int(round((float(getattr(event, "delta", 0)) / 120.0) * 7.0))
            if lines == 0 and getattr(event, "delta", 0) != 0:
                lines = -1 if event.delta > 0 else 1
        elif sys.platform == "darwin":
            lines = -int(getattr(event, "delta", 0))
        else:
            lines = -5 if getattr(event, "num", 5) == 4 else 5
        if lines != 0:
            self.log_text.yview_scroll(lines, "units")
        return "break"

    def append_log(self, text: str, tag: str = "info") -> None:
        if not hasattr(self, "log_text"):
            return
        now_str = datetime.now().strftime("%H:%M:%S")
        line = f"[{now_str}] {text}\n"

        def _do() -> None:
            if not hasattr(self, "log_text") or not self.log_text.winfo_exists():
                return
            self._log_inserting = True
            try:
                self.log_text.configure(state="normal")
                self.log_text.insert("end", line, tag)
                try:
                    line_cnt = int(self.log_text.index("end-1c").split(".")[0])
                    if line_cnt > 900:
                        self.log_text.delete("1.0", f"{line_cnt - 750}.0")
                except Exception:
                    pass
                if self._log_autoscroll:
                    self.log_text.see("end")
                self.log_text.configure(state="disabled")
            finally:
                self._log_inserting = False

        self._ui_call(_do)

    def _draw_chart(self) -> None:
        c = self.chart_canvas
        c.delete("all")
        w = max(100, c.winfo_width())
        h = max(60, c.winfo_height())

        ch = self.selected_chart_channel
        history = self.chart_history_by_channel.get(ch, [])

        if not history:
            msg = (
                f"Ожидание данных из чата @{ch} (обновление каждые 10 сек)..."
                if ch
                else "Добавьте стримера сверху, чтобы видеть живой график чата..."
            )
            c.create_text(w // 2, h // 2, text=msg, fill=COLOR_MUTED, font=("Segoe UI", 10))
            return

        max_slots = 30
        data = history[-max_slots:]
        max_val = max([max(s, m * 1.5, 15.0) for s, m, _ in data] + [20.0])

        bar_gap = 6
        bar_w = max(8, (w - 24 - bar_gap * max_slots) / max_slots)

        for idx, (score, _mean_val, is_spike) in enumerate(data):
            x0 = 12 + idx * (bar_w + bar_gap)
            x1 = x0 + bar_w
            bar_h = int((score / max_val) * (h - 24))
            y1 = h - 8
            y0 = max(10, y1 - max(3, bar_h))

            color = COLOR_RED if is_spike else COLOR_PURPLE
            c.create_rectangle(x0, y0, x1, y1, fill=color, outline="")
            if score > 0:
                c.create_text(
                    (x0 + x1) / 2,
                    max(7, y0 - 7),
                    text=f"{int(score)}",
                    fill=COLOR_MUTED if not is_spike else "#ff8080",
                    font=("Segoe UI", 8),
                )

        # Линия текущей живой нормы чата (медиана)
        latest_mean = data[-1][1]
        if latest_mean > 0:
            mean_h = int((latest_mean / max_val) * (h - 24))
            y_mean = max(10, (h - 8) - max(3, mean_h))
            c.create_line(10, y_mean, w - 10, y_mean, fill=COLOR_CYAN, dash=(4, 4), width=1)
            c.create_text(
                w - 14,
                max(9, y_mean - 8),
                anchor="e",
                text=f"норма ~{latest_mean:.0f}",
                fill=COLOR_CYAN,
                font=("Segoe UI", 8, "bold"),
            )

    def save_settings_from_ui(self, silent: bool = False) -> bool:
        try:
            self.cfg["channels"] = list(self.channels)
            self.cfg["channel"] = self.channels[0] if self.channels else ""
            stream_cfg = self.cfg.setdefault("stream", {})
            stream_cfg["quality"] = self.quality_var.get()
            stream_cfg["check_interval"] = 300

            det = self.cfg.setdefault("detector", {})
            det["z_score_threshold"] = round(float(self.slider_z.get()), 2)
            det["min_viral_score"] = round(float(self.slider_min_viral.get()), 1)
            det["pre_roll_seconds"] = round(float(self.slider_pre.get()), 1)
            det["post_roll_seconds"] = round(float(self.slider_post.get()), 1)
            det["max_clip_seconds"] = round(float(self.slider_max_clip.get()), 1)
            det["cooldown_seconds"] = round(float(self.slider_cooldown.get()), 1)
            det["global_cooldown_seconds"] = round(float(self.slider_global_cooldown.get()), 1)
            det["use_audio_peaks"] = bool(self.var_audio_peaks.get())
            det["hype_keywords"] = [
                kw.strip() for kw in self.keywords_entry.get().split(",") if kw.strip()
            ]

            vid = self.cfg.setdefault("video", {})
            vid["mode"] = "tiktok"
            vid["webcam_position"] = WEBCAM_LABELS_TO_CODE.get(self.webcam_label_var.get(), "auto")
            vid["center_zoom"] = round(float(self.slider_zoom.get()), 2)
            vid["climax_zoom"] = bool(self.var_climax_zoom.get())
            vid["use_nvenc"] = bool(self.var_use_nvenc.get())
            vid["audio_normalize"] = bool(self.var_audio_normalize.get())
            if self.clipper is not None:
                self.clipper.audio_normalize = vid["audio_normalize"]

            ban = vid.setdefault("banner", {})
            ban["enabled"] = bool(self.var_banner_enabled.get())
            ban["pause_video"] = bool(self.var_banner_pause.get())
            ban["path"] = (self.banner_path_entry.get() or "").strip()
            ban["position_time"] = BANNER_TIME_LABELS_TO_CODE.get(self.banner_time_var.get(), "mid_per_minute")
            ban["width_ratio"] = round(float(self.slider_banner_scale.get()) / 100.0, 2)
            ban["pos_y"] = round(float(self.slider_banner_y.get()) / 100.0, 2)
            ban["volume"] = round(float(self.slider_banner_vol.get()) / 100.0, 2)
            ban["speed"] = round(max(1.0, min(1.10, float(self.slider_banner_speed.get()))), 2)
            ban["chromakey"] = bool(self.var_banner_chromakey.get())
            ban.setdefault("chromakey_color", "auto")
            ban.setdefault("chromakey_similarity", 0.14)
            ban.setdefault("chromakey_blend", 0.06)
            if self.clipper is not None:
                self.clipper.update_banner_cfg(ban)

            sub = self.cfg.setdefault("subtitles", {})
            sub["enabled"] = bool(self.var_sub_enabled.get())
            sub["smart_hook"] = bool(self.var_smart_hook.get())
            sub["model_size"] = self.sub_model_var.get()
            if sub.get("device", "cuda") == "cuda":
                sub["compute_type"] = "int8_float16" if sub["model_size"] in ("large-v3-turbo", "large-v3", "medium") else "float16"
            sub["words_per_phrase"] = int(round(float(self.slider_words.get())))
            sub["font_size"] = int(round(float(self.slider_fontsize.get())))
            sub["font_name"] = (self.sub_font_var.get() or "Segoe UI Black").strip()
            sub["safe_zone_margins"] = bool(self.var_safe_zone.get())
            if self.sub_generator is not None:
                self.sub_generator.font_name = sub["font_name"]
                self.sub_generator.font_size = sub["font_size"]
                self.sub_generator.words_per_phrase = sub["words_per_phrase"]
                self.sub_generator.safe_zone_margins = sub["safe_zone_margins"]

            yt = self.cfg.setdefault("youtube", {})
            yt_on = bool(self.var_yt_enabled.get())
            yt["enabled"] = yt_on
            yt["auto_upload"] = yt_on
            yt["visibility"] = YT_VISIBILITY_LABELS_TO_CODE.get(self.yt_visibility_var.get(), "public")
            yt["min_viral_score"] = int(round(float(self.slider_yt_viral.get())))
            yt["min_interval_minutes"] = int(round(float(self.slider_yt_interval.get())))
            yt["max_per_day"] = int(round(float(self.slider_yt_maxday.get())))
            for old_key in ("client_secrets_path", "token_path", "category_id"):
                yt.pop(old_key, None)
            yt.setdefault("top_pool_size", DEFAULT_YOUTUBE_CFG["top_pool_size"])
            yt["title_hashtags"] = (self.yt_title_tags_entry.get() or "").strip()
            yt["auto_title"] = bool(self.var_yt_auto_title.get())
            yt["auto_comment"] = bool(self.var_yt_auto_comment.get())
            yt["extra_hashtags"] = (self.yt_hashtags_entry.get() or "").strip()
            yt["delete_after_upload"] = bool(self.var_yt_delete_after.get())
            self.yt_uploader.update_cfg(yt)

            tt = self.cfg.setdefault("tiktok", {})
            tt_on = bool(self.var_tt_enabled.get())
            tt["enabled"] = tt_on
            tt["auto_upload"] = tt_on
            tt["visibility"] = TT_VISIBILITY_LABELS_TO_CODE.get(self.tt_visibility_var.get(), "public")
            tt["min_viral_score"] = int(round(float(self.slider_tt_viral.get())))
            tt["min_interval_minutes"] = int(round(float(self.slider_tt_interval.get())))
            tt["max_per_day"] = int(round(float(self.slider_tt_maxday.get())))
            tt["auto_caption"] = bool(self.var_tt_auto_caption.get())
            tt["extra_hashtags"] = (self.tt_hashtags_entry.get() or "").strip()
            tt["delete_after_upload"] = bool(self.var_tt_delete_after.get())
            self.tt_uploader.update_cfg(tt)

            sched = self.cfg.setdefault("schedule", {})
            sched["enabled"] = bool(self.var_sched_enabled.get())
            sched["start_hour"] = int((self.sched_start_var.get() or "11:00").split(":")[0])
            sched["end_hour"] = int((self.sched_end_var.get() or "23:00").split(":")[0])
            j_min = int(round(float(self.slider_sched_jmin.get())))
            j_max = int(round(float(self.slider_sched_jmax.get())))
            if j_max < j_min:
                j_max = j_min
            sched["jitter_min_minutes"] = j_min
            sched["jitter_max_minutes"] = j_max

            ai_cfg = self.cfg.setdefault("ai_metadata", {})
            ai_cfg["enabled"] = bool(self.var_ai_enabled.get())
            ai_cfg["provider"] = (self.ai_provider_var.get() or "gemini").strip()
            ai_cfg["model"] = (self.ai_model_entry.get() or "gemini-3.5-flash-lite").strip()
            ai_cfg["base_url"] = (self.ai_base_url_entry.get() or "").strip()
            save_ai_secret_key((self.ai_api_key_entry.get() or "").strip(), self.base_dir)
            ai_cfg["api_key"] = ""
            self.ai_enhancer.update_cfg(ai_cfg)

            with self._yt_cond:
                self._yt_cond.notify_all()
            self._refresh_yt_status_label()
            self._refresh_tt_status_label()
            self.refresh_clips_gallery()

            self._save_config_dict(self.cfg)
            # Применяем новые пороги сразу и к активным мониторам, если мониторинг уже идет
            for mon in self.chat_monitors.values():
                mon.z_threshold = det["z_score_threshold"]
                mon.min_viral_score = det["min_viral_score"]
                mon.pre_roll = det["pre_roll_seconds"]
                mon.post_roll = det["post_roll_seconds"]
                mon.max_clip_seconds = det["max_clip_seconds"]
                mon.cooldown_seconds = det["cooldown_seconds"]
                mon.use_audio_peaks = det["use_audio_peaks"]
            if not silent:
                self.refresh_streamers_cards()
                self.append_log("💾 Настройки сохранены в config.yaml!", "success")
            return True
        except Exception as exc:
            messagebox.showerror("Ошибка настроек", str(exc))
            return False

    def reset_learned_profiles(self) -> None:
        if messagebox.askyesno("Сбросить обучение?", "Удалить все индивидуально обученные профили стримеров?"):
            self.cfg["channel_profiles"] = {}
            self._save_config_dict(self.cfg)
            self.refresh_streamers_cards()
            self.append_log("Обученные профили стримеров сброшены.", "warn")

    def train_single_streamer(self, ch: str) -> None:
        if self.is_running or self.is_training:
            messagebox.showinfo("Уже запущено", "Дождитесь завершения текущей задачи или остановите мониторинг.")
            return
        self.save_settings_from_ui(silent=True)
        self.show_page("dashboard")

        self.is_training = True
        self.train_btn.configure(text=f"⏳ ИИ-обучение @{ch}...", state="disabled")
        self.start_btn.configure(state="disabled")
        make_clip = bool(self.make_test_clip_var.get())

        threading.Thread(
            target=self._training_worker_thread,
            args=([ch], make_clip),
            daemon=True,
        ).start()

    def start_prestream_training(self) -> None:
        if self.is_running or self.is_training:
            messagebox.showinfo("Уже запущено", "Дождитесь завершения текущей задачи или остановите мониторинг.")
            return
        if (self.channel_entry.get() or "").strip():
            self.add_channels_from_entry()
        if not self.channels:
            messagebox.showwarning("Нет стримеров", "Добавьте хотя бы одного стримера в верхнее поле!")
            return

        profiles = self.cfg.get("channel_profiles", {}) or {}
        untrained = [c for c in self.channels if c not in profiles]
        target_channels = list(self.channels)
        if untrained and len(untrained) < len(self.channels):
            ans = messagebox.askyesnocancel(
                "Кого обучить?",
                f"Из {len(self.channels)} каналов не обучено только {len(untrained)} ({', '.join(untrained[:4])}{'...' if len(untrained) > 4 else ''}).\n\n"
                f"• Да — обучить ТОЛЬКО новых ({len(untrained)} шт.)\n"
                f"• Нет — переобучить вообще ВСЕХ ({len(self.channels)} шт.)\n"
                f"• Отмена — не запускать",
            )
            if ans is None:
                return
            if ans:
                target_channels = untrained

        self.save_settings_from_ui(silent=True)
        self.show_page("dashboard")

        self.is_training = True
        self.train_btn.configure(text="⏳ Идет ИИ-обучение...", state="disabled")
        self.start_btn.configure(state="disabled")
        make_clip = bool(self.make_test_clip_var.get())

        threading.Thread(
            target=self._training_worker_thread,
            args=(target_channels, make_clip),
            daemon=True,
        ).start()

    def _training_worker_thread(self, channels: list[str], make_clip: bool) -> None:
        try:
            self.append_log(
                f"🧠 Старт пред-стримового ИИ-обучения и теста для: {', '.join(channels)}",
                "cyan",
            )
            paths_cfg = self.cfg.get("paths", {})
            base_buffer_dir = self.base_dir / paths_cfg.get("buffer_dir", "buffer")
            clips_dir = self.base_dir / paths_cfg.get("clips_dir", "clips")
            video_cfg = self.cfg.get("video", {})
            sub_cfg = self.cfg.get("subtitles", {})

            clipper = None
            if make_clip:
                self.append_log("Загрузка Faster-Whisper (CUDA) и детектора вебкамеры YuNet...", "muted")
                sub_gen = SubtitleGenerator(sub_cfg=sub_cfg, video_cfg=video_cfg)
                if sub_gen.enabled:
                    sub_gen.load_model()
                clipper = VideoClipper(
                    buffer_dir=base_buffer_dir,
                    clips_dir=clips_dir,
                    video_cfg=video_cfg,
                    sub_generator=sub_gen,
                )

            trainer = AutoTrainer(self.base_dir, self.cfg)
            profiles = self.cfg.setdefault("channel_profiles", {})
            # Удаляем ошибочные ключи вроде 'videos', если они остались от старых запусков
            for bad_k in ("videos", "clips", "about"):
                profiles.pop(bad_k, None)

            reports = []
            for idx, ch in enumerate(channels, 1):
                self.after(
                    0,
                    lambda c=ch, i=idx, n=len(channels): self.sb_gpu_lbl.configure(
                        text=f"🧠 Обучение @{c} ({i}/{n})...", text_color=COLOR_YELLOW
                    ),
                )
                rep = trainer.train_and_test_channel(
                    channel=ch,
                    clipper=clipper,
                    make_test_clip=make_clip,
                    log_cb=lambda msg: self.append_log(msg, "info"),
                )
                reports.append(rep)
                prev_cam = (profiles.get(ch) or {}).get("webcam_crop")
                prof_dict = rep.to_profile_dict()
                if isinstance(prev_cam, dict) and prev_cam.get("preset_name") == "manual_custom":
                    prof_dict["webcam_crop"] = prev_cam
                elif "webcam_crop" not in prof_dict and isinstance(prev_cam, dict) and rep.stream_style == "unknown":
                    prof_dict["webcam_crop"] = prev_cam
                profiles[ch] = prof_dict

                # Сохраняем только профиль конкретного канала!
                # Глобальные detector.hype_keywords и пользовательский ползунок Z-score НЕ перезаписываем
                # и НЕ засоряем словами других каналов.
                self._save_config_dict(self.cfg)
                self.after(0, self.refresh_streamers_cards)
                if rep.test_clip_path:
                    self.after(0, self.refresh_clips_gallery)

            self.append_log(
                "✅ Обучение и тест завершены! Профили каналов, пороги и координаты вебкамер применены и сохранены.",
                "success",
            )
            if reports:
                summary_lines = []
                for r in reports:
                    if r.stream_style == "irl_nocam":
                        cam_str = "IRL / полный кадр (без угловой вебки)"
                    elif r.webcam_crop:
                        dyn_lbl = "динамич. + IRL, ориентир " if r.stream_style == "dynamic" else ""
                        cam_str = f"Найдена ({dyn_lbl}{r.webcam_crop.get('preset_name')}, x={r.webcam_crop.get('x')}, y={r.webcam_crop.get('y')})"
                    else:
                        cam_str = "Авто-режим"
                    kw_str = ", ".join(r.custom_keywords) if r.custom_keywords else "стандартные"
                    clip_str = r.test_clip_path.name if r.test_clip_path else "выключен"
                    summary_lines.append(
                        f"🎯 Канал @{r.channel}:\n"
                        f"  • Проанализировано: {r.analyzed_messages} сообщ. ({r.analyzed_windows} окон из {r.analyzed_vods} стримов)\n"
                        f"  • Норма чата: {r.baseline_mean:.1f} очк/10с (±{r.baseline_std:.1f})\n"
                        f"  • Применён порог Z-score: {r.z_score_threshold:.2f}\n"
                        f"  • Мин. сообщений за 10с: {r.min_messages_in_window} (мин. зрителей: {r.min_unique_chatters})\n"
                        f"  • Мин. балл хайпа: {r.min_hype_score:.1f}\n"
                        f"  • Вебкамера стримера: {cam_str}\n"
                        f"  • Добавлены сленг/эмоуты: {kw_str}\n"
                        f"  • Тестовый клип (30 сек): {clip_str}"
                    )
                full_summary = "\n\n".join(summary_lines)
                self.after(
                    0,
                    lambda s=full_summary: messagebox.showinfo(
                        "🧠 Результаты ИИ-обучения применены!",
                        f"Настройки успешно подобраны и применены:\n\n{s}",
                    ),
                )
        except Exception as exc:
            self.append_log(f"❌ Ошибка при обучении: {exc!r}", "spike")
        finally:
            self.is_training = False

            def _restore() -> None:
                self.train_btn.configure(text="🧠 Обучить и Тест (до стрима)", state="normal")
                self.start_btn.configure(state="normal")
                self.sb_gpu_lbl.configure(text="⚡ GPU CUDA + NVENC готов", text_color=COLOR_CYAN)
                self.refresh_streamers_cards()
                self.refresh_clips_gallery()

            self.after(0, _restore)

    def toggle_monitoring(self) -> None:
        if self.is_running:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def start_monitoring(self) -> None:
        if self.is_training:
            return
        if (self.channel_entry.get() or "").strip():
            self.add_channels_from_entry()
        if not self.channels:
            messagebox.showwarning("Добавьте стримеров", "Добавьте хотя бы одного стримера в список!")
            return

        self.save_settings_from_ui(silent=True)
        self.is_running = True
        self.chart_history_by_channel.clear()
        self._draw_chart()

        self.start_btn.configure(text="⏹ ОСТАНОВИТЬ МОНИТОРИНГ", fg_color=COLOR_RED, hover_color=COLOR_RED_HOVER)
        self.train_btn.configure(state="disabled")
        self.manual_clip_btn.configure(state="normal")

        self.worker_thread = threading.Thread(
            target=self._run_async_engine, args=(list(self.channels),), daemon=True
        )
        self.worker_thread.start()

    def stop_monitoring(self) -> None:
        if not self.is_running:
            return
        self.is_running = False
        self.append_log("⏹ Остановка мониторинга всех каналов...", "warn")

        for r in self.recorders.values():
            r.stop()
        for m in self.chat_monitors.values():
            m.stop()
        if self.loop and self.loop.is_running() and getattr(self, "_engine_main_task", None) is not None:
            self.loop.call_soon_threadsafe(self._engine_main_task.cancel)

        self.start_btn.configure(text="▶ ЗАПУСТИТЬ МОНИТОРИНГ", fg_color=COLOR_PURPLE, hover_color=COLOR_PURPLE_HOVER)
        self.train_btn.configure(state="normal")
        self.manual_clip_btn.configure(state="disabled")
        for ch in self.channels:
            self.channel_live_state[ch] = "⏹ Остановлено"
        self.refresh_streamers_cards()

    def trigger_manual_clip(self) -> None:
        if not self.is_running or not self.loop or self.clip_queue is None:
            return
        target_rec: Optional[StreamRecorder] = None
        if self.selected_chart_channel in self.recorders and self.recorders[self.selected_chart_channel].is_live:
            target_rec = self.recorders[self.selected_chart_channel]
        else:
            for r in self.recorders.values():
                if r.is_live:
                    target_rec = r
                    break

        if target_rec is None:
            messagebox.showinfo(
                "Нет активных эфиров",
                "Ручной клип можно сделать, когда хотя бы один из добавленных стримеров сейчас ОНЛАЙН!",
            )
            return

        now = time.time()
        ev = ClipEvent(
            start_ts=now - 30.0,
            end_ts=now,
            peak_score=100.0,
            z_score=5.0,
            total_messages=0,
            sample_messages=["Ручной клип по кнопке"],
            channel=target_rec.channel,
        )
        self.loop.call_soon_threadsafe(self.clip_queue.put_nowait, (target_rec, ev))
        self.append_log(f"✂️ [@{target_rec.channel}] Запрошен ручной клип последних 30 секунд эфира!", "cyan")

    def _run_async_engine(self, channels: list[str]) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        try:
            self._engine_main_task = loop.create_task(self._engine_coro(channels))
            loop.run_until_complete(self._engine_main_task)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.append_log(f"Ошибка фонового потока: {exc!r}", "spike")
        finally:
            self._engine_main_task = None
            try:
                loop.close()
            except Exception:
                pass
            self.loop = None

    async def _engine_coro(self, channels: list[str]) -> None:
        paths_cfg = self.cfg.get("paths", {})
        base_buffer_dir = self.base_dir / paths_cfg.get("buffer_dir", "buffer")
        clips_dir = self.base_dir / paths_cfg.get("clips_dir", "clips")

        stream_cfg = self.cfg.get("stream", {})
        detector_cfg = self.cfg.get("detector", {})
        video_cfg = self.cfg.get("video", {})
        sub_cfg = self.cfg.get("subtitles", {})
        profiles = self.cfg.get("channel_profiles", {}) or {}

        self.append_log("Инициализация Faster-Whisper и GPU RTX...", "muted")
        self.sub_generator = SubtitleGenerator(sub_cfg=sub_cfg, video_cfg=video_cfg)
        if self.sub_generator.enabled:
            await asyncio.to_thread(self.sub_generator.load_model)

        self.clipper = VideoClipper(
            buffer_dir=base_buffer_dir,
            clips_dir=clips_dir,
            video_cfg=video_cfg,
            sub_generator=self.sub_generator,
        )

        if bool(self.yt_uploader.cfg.get("enabled", False)):
            if not self.yt_uploader.is_logged_in_cached():
                self.append_log(
                    "⚠️📺 Внимание: вход в YouTube Studio ещё не выполнен — клипы будут копиться в ТОП-5, но для публикации "
                    "нажмите «🔑 Войти в YouTube Studio (Chrome)» в Настройках!",
                    "warn",
                )
            self.after(0, self._refresh_yt_status_label)

        nvenc_txt = "NVENC RTX" if self.clipper.nvenc_available else "CPU x264"
        whisper_txt = f"Whisper {self.sub_generator.model_size}"
        self.after(0, lambda: self.sb_gpu_lbl.configure(text=f"⚡ {nvenc_txt} • {whisper_txt}", text_color=COLOR_CYAN))
        self.append_log(f"🚀 Мониторинг запущен для: {', '.join(channels)}", "success")

        self.clip_queue = asyncio.Queue()
        self.recorders.clear()
        self.chat_monitors.clear()

        for ch in channels:
            ch_buf = base_buffer_dir / ch

            def make_status_cb(c_name: str):
                def _cb(is_live: bool, msg: str) -> None:
                    self.append_log(f"🎥 [@{c_name}] {msg}", "success" if is_live else "warn")
                    self.channel_live_state[c_name] = "🟢 ОНЛАЙН • Запись" if is_live else "⏳ Оффлайн • Ожидание"
                    self.after(0, self.refresh_streamers_cards)
                return _cb

            rec = StreamRecorder(
                channel=ch,
                buffer_dir=ch_buf,
                stream_cfg=stream_cfg,
                on_status_change=make_status_cb(ch),
            )
            self.recorders[ch] = rec

            def on_window_stats(stats: WindowStats) -> None:
                c_name = stats.channel
                aud_str = f" • 🔊 Звук Z{stats.audio_z:+.1f}" if abs(stats.audio_z) >= 0.5 else ""
                react_pct = int(round(stats.reaction_ratio * 100))
                self.channel_chat_state[c_name] = (
                    f"{stats.msg_count} сообщ./10с • Хайп {stats.hype_score:.1f}/{stats.mean_score:.1f} "
                    f"(Z {stats.z_score:+.2f}, эмоций {react_pct}%){aud_str}"
                )
                hist = self.chart_history_by_channel.setdefault(c_name, [])
                hist.append((stats.hype_score, stats.mean_score, stats.is_triggered))
                if len(hist) > 120:
                    del hist[:-60]

                def _upd_ui() -> None:
                    if self.selected_chart_channel == c_name:
                        if stats.top_messages:
                            self.top_msg_lbl.configure(text=f"💬 {stats.top_messages[0][:55]}")
                        self._draw_chart()
                    self.refresh_streamers_cards()

                self.after(0, _upd_ui)

                r_obj = self.recorders.get(c_name)
                if not r_obj or not r_obj.is_live:
                    return

                top_sample = f" | Топ: {stats.top_messages[0][:42]}" if stats.top_messages else ""
                aud_log = f" | 🔊 Звук Z:{stats.audio_z:+.2f} ({stats.audio_db:.0f}dB)" if stats.audio_db > -55 else ""
                tag_lbl = stats.moment_tag or "🔥 Хайп"
                if stats.is_triggered:
                    self.append_log(
                        f"🔥 [@{c_name}] {tag_lbl}! Сообщ: {stats.msg_count} (эмоций {react_pct}%) | "
                        f"Хайп: {stats.hype_score:.1f} (норма: {stats.mean_score:.1f}, Z: {stats.z_score:+.2f}, "
                        f"Z_эмоц: {stats.reaction_z:+.2f}){aud_log}{top_sample}",
                        "spike",
                    )
                else:
                    self.append_log(
                        f"💬 [@{c_name}] Чат (10с): {stats.msg_count:2d} сообщ. ({react_pct:2d}% эмоц.) | "
                        f"Хайп: {stats.hype_score:5.1f} (норма: {stats.mean_score:4.1f}, Z: {stats.z_score:+.2f}){aud_log}{top_sample}",
                        "muted",
                    )

            def make_clip_cb(r_obj: StreamRecorder):
                def _cb(event: ClipEvent) -> None:
                    if r_obj.is_live and self.clip_queue is not None:
                        self.clip_queue.put_nowait((r_obj, event))
                return _cb

            mon = TwitchChatMonitor(
                channel=ch,
                detector_cfg=detector_cfg,
                on_clip_detected=make_clip_cb(rec),
                on_window_stats=on_window_stats,
                learned_profile=profiles.get(ch),
                get_audio_stats=rec.get_recent_audio_stats,
                is_stream_live=lambda r=rec: r.is_live,
            )
            self.chat_monitors[ch] = mon

        async def clip_worker() -> None:
            assert self.clip_queue is not None
            assert self.clipper is not None
            while self.is_running:
                rec, event = await self.clip_queue.get()
                try:
                    rec.lock_buffer()
                    is_manual = bool(event.sample_messages and "Ручной клип" in event.sample_messages[0])
                    segments = rec.get_segments_for_range(
                        event.start_ts,
                        event.end_ts,
                        min_segments=0 if is_manual else 5,
                    )
                    if not segments:
                        self.append_log(
                            f"⚠️ [@{rec.channel}] Недостаточно сегментов в буфере (<20 сек непрерывной записи, ждём накопления буфера).",
                            "warn",
                        )
                        continue

                    approx_sec = len(segments) * rec.segment_duration
                    m_tag = getattr(event, "moment_tag", "🔥 Хайп")
                    v_sc = float(getattr(event, "viral_score", 0.0))

                    if not is_manual:
                        # 1. Глобальная пауза между нарезками по всем 9 каналам (мега-момент >= 86 пробивает!)
                        g_cool = float((self.cfg.get("detector") or {}).get("global_cooldown_seconds", 30.0))
                        now_g = time.time()
                        if g_cool > 0 and self._last_global_clip_ts > 0 and (now_g - self._last_global_clip_ts) < g_cool and v_sc < 86.0:
                            rem_s = int(round(g_cool - (now_g - self._last_global_clip_ts)))
                            self.append_log(
                                f"⏭ [@{rec.channel}] Пропущен момент ({m_tag}, индекс {v_sc:.0f}/100): "
                                f"общая пауза между каналами (осталось {rem_s}с; мега-хайп ≥86 пробивает).",
                                "muted",
                            )
                            continue
                        # 2. Не тратим GPU и диск, если дневной лимит YouTube выполнен или в очереди уже ждут более сильные клипы
                        can_q, why_q = self._can_accept_into_auto_yt_queue(v_sc)
                        if not can_q:
                            self.append_log(
                                f"⏭ [@{rec.channel}] Рендер пропущен ({m_tag}, индекс {v_sc:.0f}/100): {why_q}.",
                                "muted",
                            )
                            continue

                    self.append_log(
                        f"✂️ [@{rec.channel}] Сборка TikTok-клипа ({m_tag}, ~{approx_sec} сек, пик: {event.peak_score:.1f}, индекс: {v_sc:.0f}/100)...",
                        "warn",
                    )
                    self.after(
                        0,
                        lambda c=rec.channel: self.sb_gpu_lbl.configure(
                            text=f"⚙️ Рендер [@{c}]...", text_color=COLOR_YELLOW
                        ),
                    )

                    base_max = max(26.0, float(detector_cfg.get("max_clip_seconds", 42.0)))
                    target_dur = (
                        round(random.uniform(max(25.0, base_max - 11.0), base_max + 4.0), 1)
                        if not is_manual
                        else min(35.0, base_max)
                    )
                    out_path, words_cnt, elapsed = await asyncio.to_thread(
                        self.clipper.create_clip_from_segments,
                        segments,
                        rec.channel,
                        event.peak_score,
                        (profiles.get(rec.channel) or {}).get("webcam_crop"),
                        target_dur,
                        not is_manual,
                    )
                    if out_path:
                        if not is_manual:
                            self._last_global_clip_ts = time.time()
                        ban_log = (
                            f" | 📢 Баннер: {self.clipper.last_banner_pause_info}"
                            if self.clipper.last_banner_pause_info
                            else ""
                        )
                        lay_log = f" | {self.clipper.last_layout_info}" if getattr(self.clipper, "last_layout_info", "") else ""
                        self.append_log(
                            f"✅ [@{rec.channel}] ГОТОВ КЛИП за {elapsed:.1f} сек! Файл: {out_path.name} (слов: {words_cnt}){lay_log}{ban_log}",
                            "success",
                        )
                        self.after(0, self.refresh_clips_gallery)

                        # Запоминаем сюжет, игру Twitch и расшифровку Whisper для умного названия
                        tr_text = self.clipper.last_transcript_text
                        game_name = rec.get_current_game(refresh_if_stale=True)
                        self.yt_uploader.save_clip_meta(
                            out_path.name,
                            rec.channel,
                            m_tag,
                            tr_text,
                            is_manual=is_manual,
                            game_name=game_name,
                        )

                        # Непрерывный ТОП-5 пул: каждый авто-клип попадает в отбор (даже если дневной лимит исчерпан),
                        # на диске всегда остаются только ТОП-5 лучших, остальные удаляются, а №1 публикуется по расписанию!
                        if not is_manual:
                            min_yt_viral = (
                                float(self.yt_uploader.cfg.get("min_viral_score", 0))
                                if bool(self.yt_uploader.cfg.get("enabled", False))
                                else 0.0
                            )
                            if min_yt_viral > 0 and v_sc < min_yt_viral:
                                self.yt_uploader.delete_clip_and_siblings(out_path, cleanup_all_other_clips=False)
                                self.append_log(
                                    f"🗑 [@{rec.channel}] Клип ниже порога YouTube ({v_sc:.0f} < {min_yt_viral:.0f}) и удалён с ПК.",
                                    "muted",
                                )
                                self.after(0, self.refresh_clips_gallery)
                            else:
                                self._enqueue_youtube_upload(
                                    video_path=out_path,
                                    channel=rec.channel,
                                    moment_tag=m_tag,
                                    transcript_text=self.clipper.last_transcript_text,
                                    is_auto=True,
                                    viral_score=v_sc,
                                    peak_score=float(event.peak_score),
                                    z_score=float(event.z_score),
                                    words_cnt=words_cnt,
                                    surge_ratio=float(getattr(event, "surge_ratio", 0.0)),
                                    reaction_ratio=float(getattr(event, "reaction_ratio", 0.0)),
                                    audio_z=float(getattr(event, "audio_z", 0.0)),
                                    sustained_windows=int(getattr(event, "sustained_windows", 1)),
                                    clip_call_users=int(getattr(event, "clip_call_users", 0)),
                                    game_name=game_name,
                                )
                    elif self.clipper.last_skip_reason:
                        self.append_log(f"⏭ [@{rec.channel}] {self.clipper.last_skip_reason}.", "warn")
                    else:
                        self.append_log(f"❌ [@{rec.channel}] Не удалось собрать клип.", "spike")
                except Exception as exc:
                    self.append_log(f"❌ [@{rec.channel}] Ошибка при сборке клипа: {exc!r}", "spike")
                finally:
                    rec.unlock_buffer()
                    self.after(
                        0,
                        lambda: self.sb_gpu_lbl.configure(
                            text=f"⚡ {nvenc_txt} • {whisper_txt}", text_color=COLOR_CYAN
                        ),
                    )
                    self.clip_queue.task_done()

        worker_task = asyncio.create_task(clip_worker())
        all_tasks = [r.run() for r in self.recorders.values()] + [m.run() for m in self.chat_monitors.values()]
        try:
            await asyncio.gather(*all_tasks)
        finally:
            worker_task.cancel()

    def _periodic_ui_tick(self) -> None:
        if self.is_running and self.recorders:
            for ch, rec in self.recorders.items():
                if rec.is_live:
                    segs = list(rec.buffer_dir.glob("seg_*.ts"))
                    sec = len(segs) * rec.segment_duration
                    g_part = f" • {rec.current_game[:24]}" if getattr(rec, "current_game", "") else ""
                    self.channel_live_state[ch] = f"🟢 ОНЛАЙН • Буфер ~{sec}с{g_part}"
            self.refresh_streamers_cards()
        if (time.time() - self._last_buffer_cleanup_ts) >= 1800.0:
            self._last_buffer_cleanup_ts = time.time()
            threading.Thread(target=self._bg_buffer_hygiene, daemon=True).start()
        self._update_sidebar_live_summary()
        self.after(2500, self._periodic_ui_tick)

    def open_clips_folder(self) -> None:
        clips_dir = self.base_dir / self.cfg.get("paths", {}).get("clips_dir", "clips")
        clips_dir.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(clips_dir.resolve())])

    def on_close(self) -> None:
        if getattr(self, "_yt_uploading", False) or getattr(self, "_tt_uploading", False):
            plat_lbl = "TikTok" if getattr(self, "_tt_uploading", False) else "YouTube Shorts"
            if not messagebox.askyesno(
                f"Идёт загрузка в {plat_lbl}!",
                f"Прямо сейчас клип выгружается на {plat_lbl}.\n"
                "Если закрыть программу сейчас, загрузка видео оборвётся («Обработка прервана»).\n\n"
                "Дождаться завершения рекомендуется (обычно 10–20 сек). Всё равно прервать и выйти?",
            ):
                return
        self.stop_monitoring()
        self.destroy()


if __name__ == "__main__":
    if "--check-launch" in sys.argv:
        _base = Path(__file__).resolve().parent
        _cfg_path = _base / "config.yaml"
        if _cfg_path.exists():
            with _cfg_path.open("r", encoding="utf-8") as _f:
                yaml.safe_load(_f)
        _icon_path = _base / "assets" / "app_icon.ico"
        sys.exit(0 if _icon_path.exists() else 2)
    app = TwitchClipperApp()
    app.mainloop()
