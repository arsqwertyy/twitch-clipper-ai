import argparse
import asyncio
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from ai_metadata import AIMetadataEnhancer
from chat_monitor import ClipEvent, TwitchChatMonitor, WindowStats, parse_channels_list
from emote_manager import ChannelEmoteManager
from ffmpeg_utils import atomic_write_text, setup_nvidia_dlls
from publishing_utils import (
    cleanup_stale_buffer_files,
    compute_jitter_seconds,
    find_duplicate_clip_in_pool,
    get_disk_free_gb,
    seconds_until_publish_window,
)
from stream_recorder import StreamRecorder
from subtitle_burner import SubtitleGenerator
from tiktok_uploader import TikTokUploader, should_delete_after_multi_upload
from trainer import AutoTrainer
from video_clipper import VideoClipper
from youtube_uploader import YouTubeShortsUploader, compute_clip_hype_rank, select_diverse_top_pool

setup_nvidia_dlls()

console = Console()


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(config_path: Path, cfg: dict) -> None:
    dumped = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    atomic_write_text(config_path, dumped, encoding="utf-8")


async def main_async(args: argparse.Namespace) -> None:
    base_dir = Path(__file__).resolve().parent
    cfg_path = base_dir / args.config
    cfg = load_config(cfg_path)

    yt_uploader = YouTubeShortsUploader(base_dir, cfg.get("youtube"))
    tt_uploader = TikTokUploader(base_dir, cfg.get("tiktok"))
    ai_enhancer = AIMetadataEnhancer(cfg.get("ai_metadata"), base_dir=base_dir)
    if args.youtube_login:
        console.print("[bold red]📺 Открываю Google Chrome для входа в YouTube Studio...[/bold red]")
        ok, msg = await asyncio.to_thread(
            yt_uploader.authorize_studio_browser,
            lambda m: console.print(f"[cyan]{escape(m)}[/cyan]"),
        )
        console.print(f"[{'bold green' if ok else 'bold yellow'}]{'✅' if ok else '⚠️'} {escape(msg)}[/{'bold green' if ok else 'bold yellow'}]")
        return

    if args.tiktok_login:
        console.print("[bold cyan]🎵 Открываю Google Chrome для входа в TikTok Studio...[/bold cyan]")
        ok, msg = await asyncio.to_thread(
            tt_uploader.authorize_studio_browser,
            lambda m: console.print(f"[cyan]{escape(m)}[/cyan]"),
        )
        console.print(f"[{'bold green' if ok else 'bold yellow'}]{'✅' if ok else '⚠️'} {escape(msg)}[/{'bold green' if ok else 'bold yellow'}]")
        return

    raw_channels = args.channel or cfg.get("channels") or cfg.get("channel") or ""
    channels = parse_channels_list(raw_channels)
    if not channels:
        console.print("[bold yellow]Укажите один или несколько каналов Twitch (через запятую)![/bold yellow]")
        entered = console.input("[bold cyan]Введите ники стримеров: [/bold cyan]").strip()
        channels = parse_channels_list(entered)
        if not channels:
            console.print("[bold red]Каналы не указаны. Выход.[/bold red]")
            return

    paths_cfg = cfg.get("paths", {})
    base_buffer_dir = base_dir / paths_cfg.get("buffer_dir", "buffer")
    clips_dir = base_dir / paths_cfg.get("clips_dir", "clips")
    cleaned_cnt, freed_b = cleanup_stale_buffer_files(base_buffer_dir)
    if cleaned_cnt > 0:
        console.print(f"[dim]🧹 Очищено устаревших временных файлов в buffer/: {cleaned_cnt} ({freed_b / (1024 * 1024):.1f} МБ).[/dim]")
    free_gb = get_disk_free_gb(clips_dir)
    if 0.0 <= free_gb < 5.0:
        console.print(f"[bold yellow]⚠️ Мало места на диске ({free_gb:.1f} ГБ свободно) — освободите пространство![/bold yellow]")

    stream_cfg = cfg.get("stream", {})
    detector_cfg = cfg.get("detector", {})
    video_cfg = cfg.get("video", {})
    sub_cfg = cfg.get("subtitles", {})
    profiles = cfg.setdefault("channel_profiles", {})

    if args.train:
        make_test_clip = not bool(args.no_test_clip)
        clipper = None
        if make_test_clip:
            console.print("[dim]Инициализация нейросети Faster-Whisper и проверка GPU...[/dim]")
            sub_generator = SubtitleGenerator(sub_cfg=sub_cfg, video_cfg=video_cfg)
            if sub_generator.enabled:
                await asyncio.to_thread(sub_generator.load_model)
            clipper = VideoClipper(
                buffer_dir=base_buffer_dir,
                clips_dir=clips_dir,
                video_cfg=video_cfg,
                sub_generator=sub_generator,
            )
        mode_lbl = "и тестирования" if make_test_clip else "(без тестовых клипов)"
        console.print(f"[bold magenta]🧠 Запуск пред-стримового обучения {mode_lbl} для каналов:[/bold magenta]", ", ".join(channels))
        trainer = AutoTrainer(base_dir, cfg)
        for ch in channels:
            rep = await asyncio.to_thread(
                trainer.train_and_test_channel,
                ch,
                clipper,
                make_test_clip,
                lambda msg: console.print(f"[cyan]{escape(msg)}[/cyan]"),
            )
            prev_cam = (profiles.get(ch) or {}).get("webcam_crop")
            prof_dict = rep.to_profile_dict()
            if isinstance(prev_cam, dict) and prev_cam.get("preset_name") == "manual_custom":
                prof_dict["webcam_crop"] = prev_cam
            elif "webcam_crop" not in prof_dict and isinstance(prev_cam, dict) and rep.stream_style == "unknown":
                prof_dict["webcam_crop"] = prev_cam
            profiles[ch] = prof_dict
            save_config(cfg_path, cfg)
        console.print("[bold green]✅ Калибровка завершена! Профили сохранены в config.yaml.[/bold green]")
        return

    emote_mgr = ChannelEmoteManager(base_dir)
    await asyncio.to_thread(
        emote_mgr.sync_channels,
        channels,
        False,
        lambda m: console.print(f"[cyan]{escape(m)}[/cyan]"),
    )

    console.print("[dim]Инициализация нейросети Faster-Whisper и проверка GPU...[/dim]")
    sub_generator = SubtitleGenerator(sub_cfg=sub_cfg, video_cfg=video_cfg)
    if sub_generator.enabled:
        await asyncio.to_thread(sub_generator.load_model)

    clipper = VideoClipper(
        buffer_dir=base_buffer_dir,
        clips_dir=clips_dir,
        video_cfg=video_cfg,
        sub_generator=sub_generator,
    )

    clip_queue: asyncio.Queue[tuple[StreamRecorder, ClipEvent]] = asyncio.Queue()
    recorders: dict[str, StreamRecorder] = {}
    monitors: dict[str, TwitchChatMonitor] = {}

    for ch in channels:
        ch_buf = base_buffer_dir / ch

        def make_status_cb(c_name: str):
            def _cb(is_live: bool, msg: str) -> None:
                now_str = datetime.now().strftime("%H:%M:%S")
                color = "bold green" if is_live else "yellow"
                console.print(f"[{now_str}] [{color}]🎥 [{escape(c_name)}] {escape(msg)}[/{color}]")
            return _cb

        rec = StreamRecorder(
            channel=ch,
            buffer_dir=ch_buf,
            stream_cfg=stream_cfg,
            on_status_change=make_status_cb(ch),
        )
        recorders[ch] = rec

        def on_window_stats(stats: WindowStats) -> None:
            r = recorders.get(stats.channel)
            if not r or not r.is_live:
                return
            now_str = datetime.now().strftime("%H:%M:%S")
            sample_str = f" | Топ: {escape(stats.top_messages[0][:45])}" if stats.top_messages else ""
            react_pct = int(round(stats.reaction_ratio * 100))
            if stats.is_triggered:
                console.print(
                    f"[{now_str}] [bold red]🔥 [{escape(stats.channel)}] {escape(stats.moment_tag or 'ВЗРЫВ ЧАТА')}![/bold red] "
                    f"Сообщ: [bold]{stats.msg_count}[/bold] ({react_pct}% эмоц.) | Хайп: [bold]{stats.hype_score:.1f}[/bold] "
                    f"(норма: {stats.mean_score:.1f}, Z: {stats.z_score:+.2f}, Z_эмоц: {stats.reaction_z:+.2f}){sample_str}"
                )
            else:
                console.print(
                    f"[{now_str}] [cyan]💬 [{escape(stats.channel)}] Чат (10с):[/cyan] {stats.msg_count:2d} сообщ. ({react_pct:2d}% эмоц.) | "
                    f"Хайп: {stats.hype_score:5.1f} (ср: {stats.mean_score:4.1f}, Z: {stats.z_score:+.2f})"
                    f"[dim]{sample_str}[/dim]"
                )

        def make_clip_cb(r_obj: StreamRecorder):
            def _cb(event: ClipEvent) -> None:
                if r_obj.is_live:
                    clip_queue.put_nowait((r_obj, event))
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
        monitors[ch] = mon

    nvenc_str = "Да (NVIDIA h264_nvenc)" if clipper.nvenc_available else "Нет (CPU libx264)"
    whisper_str = (
        f"{sub_generator.model_size} на {sub_generator.active_device}"
        if sub_generator.enabled
        else "Выключены"
    )

    yt_status_str = (
        "Подключён" if yt_uploader.is_logged_in_cached()
        else ("Нужен вход" if bool(yt_uploader.cfg.get("enabled", False)) else "Выкл")
    )
    tt_status_str = (
        "Подключён" if tt_uploader.is_logged_in_cached()
        else ("Нужен вход" if bool(tt_uploader.cfg.get("enabled", False)) else "Выкл")
    )
    console.print(
        Panel.fit(
            f"[bold magenta]Мульти-нарезчик Twitch -> TikTok / YouTube Shorts (9:16)[/bold magenta]\n"
            f"• Стримеры ({len(channels)}): [bold cyan]{', '.join(channels)}[/bold cyan]\n"
            f"• Обученных профилей: [bold green]{sum(1 for c in channels if c in profiles)}/{len(channels)}[/bold green]\n"
            f"• Кодировщик видео: [bold green]{nvenc_str}[/bold green]\n"
            f"• Субтитры Whisper: [bold green]{whisper_str}[/bold green]\n"
            f"• YouTube Studio: [bold]{yt_status_str}[/bold] | TikTok Studio: [bold]{tt_status_str}[/bold]\n"
            f"• Папка готовых клипов: [underline]{clips_dir}[/underline]",
            title="🚀 Запущено",
            border_style="bright_blue",
        )
    )
    if bool(yt_uploader.cfg.get("enabled", False)) and not yt_uploader.is_logged_in_cached():
        console.print(
            "[bold yellow]⚠️📺 Вход в YouTube Studio не выполнен — клипы будут копиться в ТОП-5, "
            "но для авто-выкладки выполните вход (--youtube-login) или через GUI.[/bold yellow]"
        )
    if bool(tt_uploader.cfg.get("enabled", False)) and not tt_uploader.is_logged_in_cached():
        console.print(
            "[bold yellow]⚠️🎵 Вход в TikTok Studio не выполнен — для авто-выкладки в TikTok "
            "выполните вход (--tiktok-login) или через GUI.[/bold yellow]"
        )

    last_global_clip_ts = 0.0
    max_top_pool = max(1, int(yt_uploader.cfg.get("top_pool_size", 5)))
    top_pool: list[dict] = []
    round_deadline_ts = 0.0

    def add_to_top_pool(job: dict) -> None:
        nonlocal top_pool, round_deadline_ts
        top_pool = [j for j in top_pool if Path(j["video_path"]).exists()]
        dup_job = find_duplicate_clip_in_pool(job, top_pool)
        if dup_job is not None:
            if float(job.get("hype_rank", 0.0)) > float(dup_job.get("hype_rank", 0.0)):
                top_pool = [j for j in top_pool if j is not dup_job]
                yt_uploader.delete_clip_and_siblings(Path(dup_job["video_path"]), cleanup_all_other_clips=False)
                console.print(
                    f"[dim]🔁 [{escape(job['channel'])}] Заменён дубликат момента в ТОП-{max_top_pool} (новый хайп {job['hype_rank']:.0f} > {float(dup_job.get('hype_rank', 0.0)):.0f}).[/dim]"
                )
            else:
                yt_uploader.delete_clip_and_siblings(Path(job["video_path"]), cleanup_all_other_clips=False)
                console.print(
                    f"[dim]🔁 [{escape(job['channel'])}] Пропущен дубликат момента (хайп {job['hype_rank']:.0f} ≤ {float(dup_job.get('hype_rank', 0.0)):.0f}) — удалён с ПК.[/dim]"
                )
                return

        was_empty = not top_pool
        top_pool.append(job)
        top_pool, dropped = select_diverse_top_pool(top_pool, max_top_pool, max_per_channel=2)
        for d_job in dropped:
            yt_uploader.delete_clip_and_siblings(Path(d_job["video_path"]), cleanup_all_other_clips=False)
        if was_empty or round_deadline_ts <= 0.0:
            interval_sec = max(0.0, float(yt_uploader.cfg.get("min_interval_minutes", 180)) * 60.0)
            wait_from_last = yt_uploader.seconds_until_next_auto_upload()
            jitter_sec = compute_jitter_seconds(cfg.get("schedule"), interval_sec)
            if wait_from_last > 60.0:
                eff_wait = wait_from_last + jitter_sec
            else:
                eff_wait = (min(interval_sec, 12.0 * 60.0) + random.uniform(0.0, 180.0)) if interval_sec > 0 else 0.0
            round_deadline_ts = time.time() + eff_wait
        pos = next((i for i, j in enumerate(top_pool, 1) if j is job), None)
        if pos is None:
            console.print(
                f"[dim]🗑 [{escape(job['channel'])}] Не попал в ТОП-{max_top_pool} (хайп {job['hype_rank']:.0f}) — удалён с ПК.[/dim]"
            )
        else:
            console.print(
                f"[bold cyan]🏆 [{escape(job['channel'])}] ТОП-{pos} из {len(top_pool)}/{max_top_pool} (хайп {job['hype_rank']:.0f})[/bold cyan]"
            )

    async def yt_publisher_loop() -> None:
        nonlocal top_pool, round_deadline_ts
        while True:
            await asyncio.sleep(5.0)
            top_pool = [j for j in top_pool if Path(j["video_path"]).exists()]
            if not top_pool:
                continue
            top_pool.sort(
                key=lambda j: (float(j.get("hype_rank", 0.0)), float(j.get("created_ts", 0.0))),
                reverse=True,
            )
            cand = top_pool[0]
            vp_name = Path(cand["video_path"]).name
            v_sc = float(cand.get("viral_score", 100.0))

            yt_auto = bool(yt_uploader.cfg.get("enabled", False)) and bool(yt_uploader.cfg.get("auto_upload", True))
            yt_min = float(yt_uploader.cfg.get("min_viral_score", 0))
            yt_p = (
                yt_auto
                and yt_uploader.is_logged_in_cached()
                and (not yt_uploader.is_daily_limit_reached()[0])
                and (yt_min <= 0 or v_sc >= yt_min)
                and (yt_uploader.get_uploaded_record(vp_name) is None)
            )
            tt_auto = bool(tt_uploader.cfg.get("enabled", False)) and bool(tt_uploader.cfg.get("auto_upload", True))
            tt_min = float(tt_uploader.cfg.get("min_viral_score", 0))
            tt_p = (
                tt_auto
                and tt_uploader.is_logged_in_cached()
                and (not tt_uploader.is_daily_limit_reached()[0])
                and (tt_min <= 0 or v_sc >= tt_min)
                and (tt_uploader.get_uploaded_record(vp_name) is None)
            )
            if not yt_p and not tt_p:
                continue

            win_wait, _win_lbl = seconds_until_publish_window(cfg.get("schedule"))
            if win_wait > 0.5:
                continue

            now_ts = time.time()
            waits = []
            if yt_p:
                waits.append(yt_uploader.seconds_until_next_auto_upload())
            if tt_p:
                waits.append(tt_uploader.seconds_until_next_auto_upload())
            wait_sec = max(max(0.0, round_deadline_ts - now_ts), min(waits) if waits else 0.0)
            if wait_sec > 0.5:
                continue

            job = top_pool.pop(0)
            if top_pool:
                intervals = []
                if bool(yt_uploader.cfg.get("enabled", False)):
                    intervals.append(max(0.0, float(yt_uploader.cfg.get("min_interval_minutes", 120)) * 60.0))
                if bool(tt_uploader.cfg.get("enabled", False)):
                    intervals.append(max(0.0, float(tt_uploader.cfg.get("min_interval_minutes", 120)) * 60.0))
                interval_sec = min(intervals) if intervals else 7200.0
                round_deadline_ts = now_ts + interval_sec + compute_jitter_seconds(cfg.get("schedule"), interval_sec)
            else:
                round_deadline_ts = 0.0

            vp = Path(job["video_path"])
            yt_ok = False
            tt_ok = False
            needs_retry = False
            retry_backoff = 0.0

            if yt_p and vp.exists():
                res = await asyncio.to_thread(
                    yt_uploader.upload_video,
                    vp,
                    None,
                    None,
                    job["channel"],
                    job["moment_tag"],
                    job["transcript_text"],
                    None,
                    True,
                    False,
                    lambda m: console.print(f"[cyan]{escape(m)}[/cyan]"),
                    str(job.get("game_name") or ""),
                    ai_enhancer,
                )
                if res.ok:
                    yt_ok = True
                    console.print(
                        f"[bold green]✅📺 Опубликовано в YouTube Shorts [{escape(res.actual_privacy)}]: {escape(res.title)} {escape(res.video_url)}[/bold green]"
                    )
                    if res.warning:
                        console.print(f"[bold yellow]⚠️📺 {escape(res.warning)}[/bold yellow]")
                else:
                    console.print(f"[bold red]❌📺 Ошибка YouTube: {escape(res.error)}[/bold red]")
                    retries = int(job.get("yt_retry_count", 0)) + 1
                    if res.needs_login or retries <= 3:
                        job["yt_retry_count"] = retries
                        needs_retry = True
                        retry_backoff = max(retry_backoff, 1800.0 if res.needs_login else 300.0)

            if tt_p and vp.exists():
                tt_res = await asyncio.to_thread(
                    tt_uploader.upload_video,
                    vp,
                    None,
                    job["channel"],
                    job["moment_tag"],
                    job["transcript_text"],
                    None,
                    True,
                    False,
                    lambda m: console.print(f"[cyan]{escape(m)}[/cyan]"),
                    str(job.get("game_name") or ""),
                    ai_enhancer,
                )
                if tt_res.ok:
                    tt_ok = True
                    console.print(
                        f"[bold green]✅🎵 Опубликовано в TikTok [{escape(tt_res.actual_privacy)}]: {escape(tt_res.video_url)}[/bold green]"
                    )
                else:
                    console.print(f"[bold red]❌🎵 Ошибка TikTok: {escape(tt_res.error)}[/bold red]")
                    retries = int(job.get("tt_retry_count", 0)) + 1
                    if tt_res.needs_login or tt_res.captcha_required or retries <= 3:
                        job["tt_retry_count"] = retries
                        needs_retry = True
                        retry_backoff = max(
                            retry_backoff,
                            1800.0 if (tt_res.needs_login or tt_res.captcha_required) else 300.0,
                        )

            if needs_retry and vp.exists():
                round_deadline_ts = time.time() + retry_backoff
                add_to_top_pool(job)
            elif should_delete_after_multi_upload(
                yt_ok=yt_ok,
                tt_ok=tt_ok,
                yt_delete_cfg=bool(yt_uploader.cfg.get("delete_after_upload", True)),
                tt_delete_cfg=bool(tt_uploader.cfg.get("delete_after_upload", True)),
                needs_retry=False,
            ):
                yt_uploader.delete_clip_and_siblings(vp, cleanup_all_other_clips=False)
                console.print(f"[dim]🗑 Опубликованный клип удалён с ПК (в ТОП-{max_top_pool} осталось: {len(top_pool)}).[/dim]")

    async def clip_worker() -> None:
        nonlocal last_global_clip_ts
        while True:
            rec, event = await clip_queue.get()
            try:
                rec.lock_buffer()
                is_test = bool(event.sample_messages and "--test-clip" in event.sample_messages[0])
                segments = rec.get_segments_for_range(
                    event.start_ts,
                    event.end_ts,
                    min_segments=0 if is_test else 5,
                )
                if not segments:
                    console.print(
                        f"[yellow]⚠️ [{escape(rec.channel)}] Недостаточно сегментов для полноценного клипа (<20 сек в буфере).[/yellow]"
                    )
                    continue

                approx_sec = len(segments) * rec.segment_duration
                m_tag = getattr(event, "moment_tag", "🔥 Хайп")
                v_sc = float(getattr(event, "viral_score", 0.0))
                if not is_test:
                    g_cool = float(detector_cfg.get("global_cooldown_seconds", 30.0))
                    if g_cool > 0 and last_global_clip_ts > 0 and (time.time() - last_global_clip_ts) < g_cool and v_sc < 86.0:
                        console.print(f"[dim]⏭ [{escape(rec.channel)}] Общая пауза между каналами (индекс {v_sc:.0f}/100).[/dim]")
                        continue
                console.print(
                    f"\n[bold yellow]✂️ [{escape(rec.channel)}] Сборка клипа ({escape(m_tag)}, ~{approx_sec} сек, пик: {event.peak_score:.1f}, индекс: {v_sc:.0f}/100)...[/bold yellow]"
                )
                base_max = max(26.0, float(detector_cfg.get("max_clip_seconds", 42.0)))
                target_dur = round(
                    random.uniform(max(25.0, base_max - 11.0), base_max + 4.0), 1
                ) if not is_test else min(35.0, base_max)
                out_path, words_cnt, elapsed = await asyncio.to_thread(
                    clipper.create_clip_from_segments,
                    segments,
                    rec.channel,
                    event.peak_score,
                    (profiles.get(rec.channel) or {}).get("webcam_crop"),
                    target_dur,
                    not is_test,
                )
                if out_path:
                    if not is_test:
                        last_global_clip_ts = time.time()
                    lay_line = (
                        f"   🖼 Кадр: [bold cyan]{escape(clipper.last_layout_info)}[/bold cyan]\n"
                        if getattr(clipper, "last_layout_info", "")
                        else ""
                    )
                    ban_line = (
                        f"   📢 Баннер: [bold yellow]{escape(clipper.last_banner_pause_info)}[/bold yellow]\n"
                        if clipper.last_banner_pause_info
                        else ""
                    )
                    console.print(
                        f"[bold green]✅ [{escape(rec.channel)}] Готов клип за {elapsed:.1f} сек![/bold green]\n"
                        f"   📁 Файл: [bold white]{escape(str(out_path))}[/bold white]\n"
                        f"{lay_line}"
                        f"{ban_line}"
                        f"   📝 Распознано слов (Whisper): [bold cyan]{words_cnt}[/bold cyan]\n"
                    )
                    if not is_test:
                        tr_text = clipper.last_transcript_text
                        game_name = rec.get_current_game(refresh_if_stale=True)
                        yt_uploader.save_clip_meta(
                            out_path.name,
                            rec.channel,
                            m_tag,
                            tr_text,
                            is_manual=False,
                            game_name=game_name,
                        )
                        min_yt_viral = (
                            float(yt_uploader.cfg.get("min_viral_score", 0))
                            if bool(yt_uploader.cfg.get("enabled", False))
                            else 1e9
                        )
                        min_tt_viral = (
                            float(tt_uploader.cfg.get("min_viral_score", 0))
                            if bool(tt_uploader.cfg.get("enabled", False))
                            else 1e9
                        )
                        any_pub_on = bool(yt_uploader.cfg.get("enabled", False)) or bool(tt_uploader.cfg.get("enabled", False))
                        if any_pub_on and not (
                            (bool(yt_uploader.cfg.get("enabled", False)) and (min_yt_viral <= 0 or v_sc >= min_yt_viral))
                            or (bool(tt_uploader.cfg.get("enabled", False)) and (min_tt_viral <= 0 or v_sc >= min_tt_viral))
                        ):
                            min_req = min(m for m in (min_yt_viral, min_tt_viral) if m < 1e8)
                            yt_uploader.delete_clip_and_siblings(out_path, cleanup_all_other_clips=False)
                            console.print(
                                f"[dim]🗑 [{escape(rec.channel)}] Клип ниже порога публикации ({v_sc:.0f} < {min_req:.0f}) — удалён с ПК.[/dim]"
                            )
                            continue
                        surge_r = float(getattr(event, "surge_ratio", 0.0))
                        react_r = float(getattr(event, "reaction_ratio", 0.0))
                        aud_z = float(getattr(event, "audio_z", 0.0))
                        sust_w = int(getattr(event, "sustained_windows", 1))
                        clip_u = int(getattr(event, "clip_call_users", 0))
                        h_rank = compute_clip_hype_rank(
                            peak_score=float(event.peak_score),
                            z_score=float(event.z_score),
                            viral_score=v_sc,
                            transcript_text=tr_text,
                            words_cnt=words_cnt,
                            surge_ratio=surge_r,
                            reaction_ratio=react_r,
                            audio_z=aud_z,
                            sustained_windows=sust_w,
                            clip_call_users=clip_u,
                        )
                        add_to_top_pool(
                            {
                                "video_path": out_path,
                                "channel": rec.channel,
                                "moment_tag": m_tag,
                                "transcript_text": tr_text,
                                "game_name": game_name,
                                "viral_score": v_sc,
                                "peak_score": float(event.peak_score),
                                "z_score": float(event.z_score),
                                "words_cnt": words_cnt,
                                "surge_ratio": surge_r,
                                "reaction_ratio": react_r,
                                "audio_z": aud_z,
                                "sustained_windows": sust_w,
                                "clip_call_users": clip_u,
                                "hype_rank": h_rank,
                                "created_ts": time.time(),
                            }
                        )
                elif clipper.last_skip_reason:
                    console.print(f"[yellow]⏭ [{escape(rec.channel)}] {escape(clipper.last_skip_reason)}.[/yellow]")
                else:
                    console.print(f"[bold red]❌ [{escape(rec.channel)}] Не удалось собрать клип.[/bold red]")
            except Exception as exc:
                console.print(f"[bold red]❌ [{escape(rec.channel)}] Ошибка: {escape(repr(exc))}[/bold red]")
            finally:
                rec.unlock_buffer()
                clip_queue.task_done()

    async def test_clip_trigger() -> None:
        if not args.test_clip:
            return
        console.print("[bold magenta]🧪 Включен режим --test-clip: ждем 35 секунд записи любого онлайн-стрима...[/bold magenta]")
        live_rec = None
        while live_rec is None:
            for r in recorders.values():
                if r.is_live:
                    live_rec = r
                    break
            await asyncio.sleep(1.0)
        await asyncio.sleep(35.0)
        now = time.time()
        await clip_queue.put(
            (
                live_rec,
                ClipEvent(
                    start_ts=now - 30.0,
                    end_ts=now,
                    peak_score=99.0,
                    z_score=5.0,
                    total_messages=0,
                    sample_messages=["Тестовый клип (--test-clip)"],
                    channel=live_rec.channel,
                ),
            )
        )

    worker_task = asyncio.create_task(clip_worker())
    publisher_task = asyncio.create_task(yt_publisher_loop())
    test_task = asyncio.create_task(test_clip_trigger())

    all_tasks = [r.run() for r in recorders.values()] + [m.run() for m in monitors.values()]
    try:
        await asyncio.gather(*all_tasks)
    except asyncio.CancelledError:
        pass
    finally:
        for r in recorders.values():
            r.stop()
        for m in monitors.values():
            m.stop()
        worker_task.cancel()
        publisher_task.cancel()
        test_task.cancel()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Мульти-нарезчик стримов Twitch в формат TikTok с авто-обучением и субтитрами Whisper."
    )
    parser.add_argument(
        "-c",
        "--channel",
        type=str,
        default="",
        help="Один или несколько ников стримеров через запятую (например: bratishkinoff,evelone192)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Путь к файлу настроек (по умолчанию config.yaml)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Провести предварительное обучение по прошлым стримам (VOD) и сделать тестовый клип",
    )
    parser.add_argument(
        "--no-test-clip",
        action="store_true",
        help="При --train выполнить полную калибровку (чаты, эмоуты, вебка/IRL) без рендера 30с тестовых клипов",
    )
    parser.add_argument(
        "--test-clip",
        action="store_true",
        help="Сделать пробный клип через 35 секунд после начала записи эфира",
    )
    parser.add_argument(
        "--youtube-login",
        action="store_true",
        help="Открыть браузер для одноразового входа в YouTube Studio для авто-заливки Shorts",
    )
    parser.add_argument(
        "--tiktok-login",
        action="store_true",
        help="Открыть браузер для одноразового входа в TikTok Studio для авто-заливки в TikTok",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(main_async(parse_args()))
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Остановлено пользователем (Ctrl+C).[/bold yellow]")
        sys.exit(0)
