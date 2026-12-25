import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_metadata import AIMetadataEnhancer, load_ai_secret_key, save_ai_secret_key
from audio_analyzer import SmartTrimResult, compute_banner_placements, compute_smart_hook_trim
from chat_monitor import TwitchChatMonitor, normalize_channel, parse_channels_list
from emote_manager import ChannelEmoteManager, classify_emote_name
from publishing_utils import (
    build_channel_analytics,
    cleanup_stale_buffer_files,
    compute_jitter_seconds,
    compute_transcript_similarity,
    find_duplicate_clip_in_pool,
    save_debug_error_screenshot,
    seconds_until_publish_window,
)
from subtitle_burner import SUBTITLE_FONT_CHOICES, SubtitleGenerator, WordTiming, _mask_profanity_for_subs
from tiktok_uploader import TikTokUploader, build_tiktok_caption, should_delete_after_multi_upload
from trainer import AutoTrainer
from video_clipper import VideoClipper
from youtube_uploader import (
    build_shorts_first_comment,
    build_shorts_metadata,
    compute_clip_hype_rank,
    evaluate_transcript_hype,
    game_name_to_hashtags,
    select_diverse_top_pool,
)


def _make_word(text: str, start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(word=text, start=start, end=end)


class TestChatMonitor(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = {
            "window_seconds": 10,
            "history_windows": 30,
            "warmup_windows": 6,
            "z_score_threshold": 2.45,
            "min_messages_in_window": 8,
            "min_unique_chatters": 7,
            "min_hype_score": 18.0,
            "min_viral_score": 30.0,
            "pre_roll_seconds": 14.0,
            "post_roll_seconds": 6.0,
            "max_clip_seconds": 42.0,
            "cooldown_seconds": 120.0,
            "use_audio_peaks": False,
        }
        self.mon = TwitchChatMonitor("teststreamer", self.cfg, lambda _e: None)

    def test_normalize_and_parse_channels(self) -> None:
        self.assertEqual(
            normalize_channel("https://www.twitch.tv/FrameTamer666/videos?filter=archives"),
            "frametamer666",
        )
        self.assertEqual(normalize_channel("#Sasavot"), "sasavot")
        self.assertEqual(
            parse_channels_list("frametamer666, https://www.twitch.tv/buster/videos sasavot, #BUSTER"),
            ["frametamer666", "buster", "sasavot"],
        )

    def test_classify_messages(self) -> None:
        for noisy in ("1", "+", "привет", "да"):
            sc, cat, is_react = self.mon.classify_and_score_message(noisy)
            self.assertEqual(cat, "noise", msg=noisy)
            self.assertFalse(is_react, msg=noisy)
            self.assertAlmostEqual(sc, 0.20, places=2)

        cat_am, sc_am, react_am = classify_emote_name("catJAM")
        self.assertEqual(cat_am, "ambient")
        self.assertFalse(react_am)
        self.assertLess(sc_am, 1.0)
        self.mon.emote_lookup["catjam"] = ("catJAM", cat_am, sc_am, react_am)
        sc, cat, is_react = self.mon.classify_and_score_message("catJAM")
        self.assertEqual(cat, "noise")
        self.assertFalse(is_react)

        sc, cat, is_react = self.mon.classify_and_score_message("АХАХАХАХ KEKW")
        self.assertEqual(cat, "laugh")
        self.assertTrue(is_react)
        self.assertGreaterEqual(sc, 1.8)

        sc, cat, is_react = self.mon.classify_and_score_message("WTF??? что произошло")
        self.assertTrue(is_react)
        self.assertGreaterEqual(sc, 1.8)

        sc, cat, is_react = self.mon.classify_and_score_message("сюдаа имба")
        self.assertEqual(cat, "hype")
        self.assertTrue(is_react)

        sc, cat, is_react = self.mon.classify_and_score_message("КЛИП в тикток срочно")
        self.assertEqual(cat, "clip")
        self.assertTrue(is_react)

    def test_process_window_spike_and_emit(self) -> None:
        now = 1000.0
        for i in range(6):
            t = now + i * 10.0
            calm_bucket = [(t - 2.0, f"u{j}", "обычное сообщение в чате") for j in range(5)]
            stats, ev = self.mon._process_window(calm_bucket, t, 0.0, -60.0, update_history=True)
            self.assertFalse(stats.is_triggered)
            self.assertIsNone(ev)

        spike_t = now + 60.0
        spike_bucket = [(spike_t - 1.5, f"h{j}", "АХАХАХАХ KEKW ОРУ") for j in range(18)]
        stats, ev = self.mon._process_window(spike_bucket, spike_t, 0.0, -60.0, update_history=True)
        self.assertTrue(stats.is_triggered)
        self.assertIsNone(ev)

        end_t = spike_t + 10.0
        calm_after = [(end_t - 1.0, f"c{j}", "ну ладно поехали дальше") for j in range(4)]
        stats, ev = self.mon._process_window(calm_after, end_t, 0.0, -60.0, update_history=True)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.channel, "teststreamer")
        self.assertGreaterEqual(ev.viral_score, self.cfg["min_viral_score"])

    def test_copypasta_suppression(self) -> None:
        now = 2000.0
        for i in range(6):
            t = now + i * 10.0
            calm = [(t - 1.0, f"u{j}", "смотрим игру спокойно") for j in range(4)]
            self.mon._process_window(calm, t, 0.0, -60.0, update_history=True)

        spam_text = "просто обычная длинная копипаста без эмоций для теста спама"
        spam_t = now + 60.0
        spam_bucket = [(spam_t - 1.0, f"sp{j}", spam_text) for j in range(14)]
        stats, ev = self.mon._process_window(spam_bucket, spam_t, 0.0, -60.0, update_history=True)
        self.assertFalse(stats.is_triggered)
        self.assertIsNone(ev)
        self.assertLess(stats.hype_score, 5.0)

    def test_emote_wave_detection(self) -> None:
        self.mon.emote_lookup["kurica"] = ("Kurica", "channel_emote", 1.75, False)
        now = 3000.0
        bucket = [(now - 1.0, f"w{j}", "Kurica") for j in range(5)]
        stats, _ = self.mon._process_window(bucket, now, 0.0, -60.0, update_history=False)
        self.assertGreaterEqual(stats.reaction_ratio, 0.99)


class TestAudioAnalyzer(unittest.TestCase):
    @staticmethod
    def _make_audio(duration_sec: float, peak_sec: float, quiet_ranges: list[tuple[float, float]] | None = None) -> np.ndarray:
        sr = 16000
        n = int(duration_sec * sr)
        rng = np.random.default_rng(42)
        audio = rng.normal(0.0, 0.05, n).astype(np.float32)
        for s, e in quiet_ranges or []:
            audio[int(s * sr) : int(e * sr)] = 0.0005
        p0 = max(0, int((peak_sec - 0.5) * sr))
        p1 = min(n, int((peak_sec + 1.0) * sr))
        audio[p0:p1] = 0.65
        return audio

    def test_smart_hook_trim_silence_and_clamp(self) -> None:
        audio = self._make_audio(45.0, peak_sec=18.0, quiet_ranges=[(0.0, 3.0)])
        words = [
            _make_word("Начинаем", 3.1, 3.7),
            _make_word("рассказ", 3.8, 4.4),
            _make_word("и", 4.5, 4.6),
            _make_word("тут", 4.7, 5.0),
            _make_word("БАМ!", 17.8, 18.4),
            _make_word("легенда.", 26.8, 27.4),
            _make_word("и", 28.0, 28.2),
        ]
        res = compute_smart_hook_trim(audio, words, min_clip_duration=20.0, max_clip_duration=30.0)
        self.assertGreaterEqual(res.trim_start, 2.0)
        self.assertLessEqual(res.trim_end - res.trim_start, 30.0)

    def test_smart_hook_mid_sentence_and_hanging_tail(self) -> None:
        audio = self._make_audio(32.0, peak_sec=15.0)
        words = [
            _make_word("оборванное", 0.1, 0.6),
            _make_word("слово.", 0.7, 1.2),
            _make_word("Слушай", 1.8, 2.3),
            _make_word("историю", 2.4, 3.0),
            _make_word("как", 3.1, 3.4),
            _make_word("мы", 3.5, 3.7),
            _make_word("выиграли!", 14.8, 15.6),
            _make_word("Полный", 28.5, 29.0),
            _make_word("разрыв.", 29.1, 29.8),
            _make_word("на", 30.5, 30.8),
        ]
        res = compute_smart_hook_trim(audio, words, min_clip_duration=20.0)
        self.assertGreaterEqual(res.trim_start, 1.4)
        self.assertLessEqual(res.trim_end, 30.3)

    def test_banner_placements_mid_per_minute_and_smart(self) -> None:
        words = [
            _make_word("Привет", 2.0, 2.5),
            _make_word("смотрите", 14.0, 14.7),
            _make_word("что", 14.8, 15.1),
            _make_word("будет?", 17.5, 18.2),
            _make_word("ЖЕСТЬ!", 22.0, 22.8),
        ]
        short_res = compute_banner_placements(35.0, position_mode="mid_per_minute", words=words, pause_video=True, ban_dur=6.0)
        self.assertEqual(len(short_res), 1)
        self.assertGreaterEqual(short_res[0].pause_time, 10.5)
        self.assertLessEqual(short_res[0].pause_time, 24.5)

        long_res = compute_banner_placements(150.0, position_mode="mid_per_minute", words=[], pause_video=True, ban_dur=6.0)
        self.assertGreaterEqual(len(long_res), 2)

        trim = SmartTrimResult(
            trim_start=0.0,
            trim_end=30.0,
            peak_audio_time=22.0,
            peak_audio_db=-3.0,
            reason="ok",
            climax_onset_time=20.0,
        )
        smart_res = compute_banner_placements(30.0, position_mode="smart", words=words, trim_info=trim, pause_video=True, ban_dur=4.0)
        self.assertEqual(len(smart_res), 1)
        self.assertLess(smart_res[0].pause_time, 22.0)


class TestYouTubeUploader(unittest.TestCase):
    def test_evaluate_transcript_hype(self) -> None:
        delta_en, _, bad_en = evaluate_transcript_hype(
            "Hello everyone welcome back to the stream today we play another match", words_cnt=12
        )
        self.assertTrue(bad_en)
        self.assertLess(delta_en, 0.0)

        _, _, bad_bait = evaluate_transcript_hype("Ребята напишите плюс в чат если вы согласны", words_cnt=8)
        self.assertTrue(bad_bait)

        _, _, bad_ad = evaluate_transcript_hype("Залетайте по промокоду и переходите по ссылке в описании", words_cnt=9)
        self.assertTrue(bad_ad)

        _, _, bad_nsfw = evaluate_transcript_hype("Какая же гитлер шутка тут случилась только что", words_cnt=8)
        self.assertTrue(bad_nsfw)

        good_txt = (
            "Прикиньте, я реально не верю! Он только что сломал машину, врезался прямо в полицию, "
            "выпрыгнул на ходу и выдал безумный клатч на миллион! Жесть полная, вы видели это?!"
        )
        delta_good, _, bad_good = evaluate_transcript_hype(good_txt, words_cnt=27)
        self.assertFalse(bad_good)
        self.assertGreater(delta_good, 0.0)

        rank_good = compute_clip_hype_rank(80.0, 4.0, 70.0, transcript_text=good_txt, words_cnt=27)
        rank_bait = compute_clip_hype_rank(80.0, 4.0, 70.0, transcript_text="Напишите плюс в чат", words_cnt=4)
        self.assertGreater(rank_good, rank_bait)

    def test_select_diverse_top_pool(self) -> None:
        cands = [
            {"channel": "a", "hype_rank": 100, "created_ts": 1},
            {"channel": "a", "hype_rank": 95, "created_ts": 2},
            {"channel": "a", "hype_rank": 90, "created_ts": 3},
            {"channel": "a", "hype_rank": 85, "created_ts": 4},
            {"channel": "b", "hype_rank": 80, "created_ts": 5},
            {"channel": "b", "hype_rank": 75, "created_ts": 6},
            {"channel": "c", "hype_rank": 70, "created_ts": 7},
        ]
        kept, dropped = select_diverse_top_pool(cands, max_pool=5, max_per_channel=2)
        self.assertEqual(len(kept), 5)
        self.assertEqual(len(dropped), 2)
        counts = {}
        for j in kept:
            counts[j["channel"]] = counts.get(j["channel"], 0) + 1
        self.assertEqual(counts["a"], 2)
        self.assertEqual(counts["b"], 2)
        self.assertEqual(counts["c"], 1)

        cands_backfill = [
            {"channel": "a", "hype_rank": 100, "created_ts": 1},
            {"channel": "a", "hype_rank": 95, "created_ts": 2},
            {"channel": "a", "hype_rank": 90, "created_ts": 3},
            {"channel": "a", "hype_rank": 85, "created_ts": 4},
            {"channel": "a", "hype_rank": 80, "created_ts": 5},
            {"channel": "b", "hype_rank": 75, "created_ts": 6},
        ]
        kept_bf, dropped_bf = select_diverse_top_pool(cands_backfill, max_pool=5, max_per_channel=2)
        self.assertEqual(len(kept_bf), 5)
        self.assertEqual(len(dropped_bf), 1)

    def test_build_shorts_metadata(self) -> None:
        title, desc = build_shorts_metadata(
            channel="sasavot",
            moment_tag="😱 Шок",
            transcript_text="Бля это просто пиздец, я сломал всю машину на стриме!",
        )
        self.assertLessEqual(len(title), 100)
        self.assertNotIn("пиздец", title.lower())
        self.assertNotIn("бля", title.lower())
        self.assertIn("#sasavot", desc.lower())


class TestSubtitleBurner(unittest.TestCase):
    def test_mask_profanity(self) -> None:
        self.assertEqual(_mask_profanity_for_subs("пиздец"), "п*здец")
        self.assertEqual(_mask_profanity_for_subs("нахуй"), "нах*й")
        self.assertEqual(_mask_profanity_for_subs("привет"), "привет")

    def test_group_words_splits_around_pause(self) -> None:
        sg = SubtitleGenerator.__new__(SubtitleGenerator)
        sg.words_per_phrase = 5
        words = [
            WordTiming("раз", 1.0, 1.4),
            WordTiming("два", 1.5, 1.9),
            WordTiming("три", 5.1, 5.5),
            WordTiming("четыре", 5.6, 6.0),
        ]
        phrases = sg._group_words_into_phrases(words, split_at_times=[5.0])
        self.assertEqual(len(phrases), 2)
        self.assertEqual([w.word for w in phrases[0]], ["раз", "два"])
        self.assertEqual([w.word for w in phrases[1]], ["три", "четыре"])


class TestTrainerTokenFiltering(unittest.TestCase):
    def test_excludes_urls_mentions_and_mixed_nicks(self) -> None:
        trainer = AutoTrainer(ROOT, {})
        scorer = TwitchChatMonitor("teststreamer", {}, lambda _e: None)

        fake_edges = [
            {
                "node": {
                    "id": "m0",
                    "createdAt": "2026-12-21T10:00:00Z",
                    "contentOffsetSeconds": 100,
                    "commenter": {"login": "viewer0"},
                    "message": {"fragments": [{"text": "начало окна"}]},
                }
            },
            {
                "node": {
                    "id": "m1",
                    "createdAt": "2026-12-21T10:00:05Z",
                    "contentOffsetSeconds": 105,
                    "commenter": {"login": "viewer1"},
                    "message": {"fragments": [{"text": "https://example.com/spamword @chatter_nick ch3rt11a картофан"}]},
                }
            },
            {
                "node": {
                    "id": "m2",
                    "createdAt": "2026-12-21T10:00:11Z",
                    "contentOffsetSeconds": 111,
                    "commenter": {"login": "viewer2"},
                    "message": {"fragments": [{"text": "обычное сообщение"}]},
                }
            },
        ]
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"data": {"video": {"comments": {"edges": fake_edges}}}}

        with patch("trainer.requests.Session.post", return_value=fake_resp):
            res = trainer._fetch_single_vod_window("123", 100, 10.0, scorer)

        self.assertIsNotNone(res)
        assert res is not None
        token_users = res[4]
        self.assertIn("картофан", token_users)
        self.assertNotIn("spamword", token_users)
        self.assertNotIn("example", token_users)
        self.assertNotIn("chatter_nick", token_users)
        self.assertNotIn("ch3rt11a", token_users)


class TestEmoteManagerPartialFailure(unittest.TestCase):
    def test_preserves_7tv_cache_when_7tv_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ChannelEmoteManager(Path(tmpdir))
            mgr._data = {
                "channels": {
                    "testch": {
                        "twitch_id": "12345",
                        "updated_ts": time.time(),
                        "7tv_count": 2,
                        "bttv_count": 1,
                        "7tv_emotes": ["xdd", "Kurica"],
                        "bttv_emotes": ["catJAM"],
                        "emotes": ["xdd", "Kurica", "catJAM"],
                    }
                }
            }
            mgr._save_cache()

            def fake_get(url: str, *args, **kwargs):
                if "7tv" in url:
                    raise requests.ReadTimeout("7tv timeout")
                resp = MagicMock()
                resp.status_code = 200
                resp.json.return_value = {
                    "channelEmotes": [{"code": "catJAM"}],
                    "sharedEmotes": [{"code": "NewBttv"}],
                }
                return resp

            before_ts = time.time()
            with patch("emote_manager.requests.get", side_effect=fake_get):
                total, s7_cnt, bttv_cnt = mgr.fetch_and_cache_channel("testch", force=True)

            self.assertEqual(total, 4)
            self.assertEqual(s7_cnt, 2)
            self.assertEqual(bttv_cnt, 2)
            rec = mgr._data["channels"]["testch"]
            self.assertEqual(rec["emotes"], ["xdd", "Kurica", "catJAM", "NewBttv"])
            self.assertEqual(rec["7tv_emotes"], ["xdd", "Kurica"])
            self.assertEqual(rec["bttv_emotes"], ["catJAM", "NewBttv"])
            # updated_ts сдвинут назад, чтобы повторная попытка произошла через ~30 мин, а не 24 ч
            remaining_ttl = mgr.CACHE_TTL_SEC - (before_ts - rec["updated_ts"])
            self.assertGreater(remaining_ttl, 1600.0)
            self.assertLess(remaining_ttl, 2000.0)


class TestTikTokUploader(unittest.TestCase):
    def test_build_tiktok_caption(self) -> None:
        cap = build_tiktok_caption(
            channel="sasavot",
            moment_tag="😱 Шок",
            transcript_text="Бля это просто пиздец, я сломал всю машину на стриме!",
            extra_hashtags="#мойтег",
        )
        low = cap.lower()
        self.assertLessEqual(len(cap), 2200)
        self.assertNotIn("пиздец", low)
        self.assertNotIn("бля", low)
        self.assertNotIn("#shorts", low)
        self.assertIn("#sasavot", low)
        self.assertIn("#твич", low)
        self.assertIn("#рек", low)
        self.assertIn("#мойтег", low)

    def test_history_limits_and_eligibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            up = TikTokUploader(
                base,
                {
                    "enabled": True,
                    "auto_upload": True,
                    "min_viral_score": 40,
                    "min_interval_minutes": 60,
                    "max_per_day": 2,
                },
            )
            fake_vid = base / "clip1.mp4"
            fake_vid.write_bytes(b"0" * 1024)

            ok, why = up.check_auto_upload_eligibility(fake_vid, viral_score=80)
            self.assertFalse(ok)
            self.assertIn("войдите", why.lower())

            up.profile_dir.mkdir(parents=True, exist_ok=True)
            up._save_auth_info(True, username="@testtt")
            self.assertTrue(up.is_logged_in_cached())

            ok, _ = up.check_auto_upload_eligibility(fake_vid, viral_score=20)
            self.assertFalse(ok)

            ok, _ = up.check_auto_upload_eligibility(fake_vid, viral_score=75)
            self.assertTrue(ok)

            up._record_upload(fake_vid, "https://www.tiktok.com/@testtt", "cap1", "public", auto=True)
            self.assertIsNotNone(up.get_uploaded_record("clip1.mp4"))
            lim_reached, today_cnt, max_day = up.is_daily_limit_reached()
            self.assertFalse(lim_reached)
            self.assertEqual((today_cnt, max_day), (1, 2))
            self.assertGreater(up.seconds_until_next_auto_upload(), 3000.0)

            fake_vid2 = base / "clip2.mp4"
            fake_vid2.write_bytes(b"0" * 1024)
            ok_int, _ = up.check_auto_upload_eligibility(fake_vid2, viral_score=75, ignore_interval=False)
            self.assertFalse(ok_int)
            ok_ign, _ = up.check_auto_upload_eligibility(fake_vid2, viral_score=75, ignore_interval=True)
            self.assertTrue(ok_ign)

            up._record_upload(fake_vid2, "https://www.tiktok.com/@testtt", "cap2", "public", auto=True)
            lim_reached2, today_cnt2, _ = up.is_daily_limit_reached()
            self.assertTrue(lim_reached2)
            self.assertEqual(today_cnt2, 2)

            # Атомарный JSON должен перечитать те же записи с диска
            up_reload = TikTokUploader(base)
            self.assertIsNotNone(up_reload.get_uploaded_record("clip1.mp4"))
            self.assertIsNotNone(up_reload.get_uploaded_record("clip2.mp4"))

    def test_captcha_and_unlogged_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            vid = base / "keepme.mp4"
            vid.write_bytes(b"video-data")
            up = TikTokUploader(base)

            # 1. Без входа: файл не удаляется, история не пишется
            with patch.object(up, "is_studio_available", return_value=(True, "ok")):
                res = up.upload_video(vid)
            self.assertFalse(res.ok)
            self.assertTrue(res.needs_login)
            self.assertTrue(vid.exists())
            self.assertIsNone(up.get_uploaded_record(vid.name))

            # 2. Видимый контейнер капчи детектируется
            mock_loc = MagicMock()
            mock_loc.count.return_value = 1
            mock_loc.is_visible.return_value = True
            mock_page = MagicMock()
            mock_page.frames = []
            mock_page.locator.return_value.first = mock_loc
            self.assertTrue(up._has_captcha(mock_page))

    def test_should_delete_after_multi_upload(self) -> None:
        self.assertFalse(should_delete_after_multi_upload(True, False, True, True, needs_retry=True))
        self.assertTrue(should_delete_after_multi_upload(True, False, True, True, needs_retry=False))
        self.assertTrue(should_delete_after_multi_upload(False, True, True, True, needs_retry=False))
        self.assertFalse(should_delete_after_multi_upload(True, True, False, False, needs_retry=False))

    def test_studio_urls_and_plain_chrome_launch(self) -> None:
        self.assertTrue(TikTokUploader._is_studio_url("https://www.tiktok.com/tiktokstudio/upload?from=webapp"))
        self.assertTrue(TikTokUploader._is_studio_url("https://www.tiktok.com/creator-center/upload"))
        self.assertTrue(TikTokUploader._is_studio_url("https://studio.tiktok.com/creator/upload"))
        self.assertTrue(TikTokUploader._is_studio_url("https://www.tiktok.com/upload"))
        self.assertFalse(TikTokUploader._is_studio_url("https://www.tiktok.com/login"))
        self.assertFalse(TikTokUploader._is_studio_url("https://www.tiktok.com/signup"))

        with tempfile.TemporaryDirectory() as tmpdir:
            up = TikTokUploader(Path(tmpdir))
            with patch("tiktok_uploader.YouTubeShortsUploader._find_browser_executable", return_value=Path(r"C:\Fake\chrome.exe")), \
                 patch("tiktok_uploader.subprocess.Popen") as mock_popen:
                up._launch_chrome_plain("https://www.tiktok.com/login")
                args_cmd = mock_popen.call_args[0][0]
                self.assertIn("https://www.tiktok.com/login", args_cmd)
                self.assertFalse(any("--remote-debugging-port" in str(a) for a in args_cmd))
                self.assertFalse(any("--disable-background" in str(a) for a in args_cmd))

    def test_stage_ascii_upload_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            up = TikTokUploader(base)

            ascii_vid = base / "clip_ok.mp4"
            ascii_vid.write_bytes(b"ascii-clip")
            src_ascii, tmp_ascii = up._stage_ascii_upload_file(ascii_vid, channel="t2x2")
            self.assertEqual(src_ascii, ascii_vid)
            self.assertIsNone(tmp_ascii)

            cyr_vid = base / "с_баннером_t2x2_20261222_201045_score233.mp4"
            cyr_vid.write_bytes(b"cyrillic-clip-bytes")
            src_cyr, tmp_cyr = up._stage_ascii_upload_file(cyr_vid, channel="t2x2")
            self.assertIsNotNone(tmp_cyr)
            assert tmp_cyr is not None
            self.assertEqual(src_cyr, tmp_cyr)
            self.assertEqual(tmp_cyr.parent, base / "buffer")
            self.assertRegex(tmp_cyr.name, r"^[A-Za-z0-9._-]+\.mp4$")
            self.assertEqual(tmp_cyr.read_bytes(), b"cyrillic-clip-bytes")
            self.assertTrue(cyr_vid.exists())
            tmp_cyr.unlink(missing_ok=True)
            self.assertFalse(tmp_cyr.exists())
            self.assertTrue(cyr_vid.exists())

    def test_dismiss_content_check_modal_and_keep_error_modal(self) -> None:
        class _FakeBtn:
            def __init__(self, label: str, visible: bool = True) -> None:
                self.label = label
                self.visible = visible
                self.clicked = False

            def is_visible(self, timeout: int = 0) -> bool:
                return self.visible

            def click(self, **kwargs) -> None:
                self.clicked = True

        class _FakeLocList:
            def __init__(self, items: list) -> None:
                self.items = items

            def count(self) -> int:
                return len(self.items)

            def nth(self, idx: int):
                return self.items[idx]

        class _FakeModal:
            def __init__(self, text: str, buttons: dict[str, list[_FakeBtn]]) -> None:
                self.text = text
                self.buttons = buttons
                self.visible = True

            def is_visible(self, timeout: int = 0) -> bool:
                return self.visible

            def inner_text(self, timeout: int = 0) -> str:
                return self.text

            def locator(self, selector: str):
                for lbl, btns in self.buttons.items():
                    if f'has-text("{lbl}")' in selector:
                        return _FakeLocList(btns)
                return _FakeLocList([])

        class _FakePage:
            def __init__(self, modals: list[_FakeModal], extra_buttons: dict[str, list[_FakeBtn]] | None = None) -> None:
                self.main_frame = object()
                self.frames = []
                self.modals = modals
                self.extra_buttons = extra_buttons or {}

            def wait_for_timeout(self, ms: int) -> None:
                pass

            def locator(self, selector: str):
                if 'role="dialog"' in selector and "button:has-text" not in selector:
                    return _FakeLocList(self.modals)
                if "button:has-text" in selector:
                    matched = []
                    for m in self.modals:
                        for lbl, btns in m.buttons.items():
                            if f'has-text("{lbl}")' in selector:
                                matched.extend(btns)
                    for lbl, btns in self.extra_buttons.items():
                        if f'has-text("{lbl}")' in selector:
                            matched.extend(btns)
                    return _FakeLocList(matched)
                return _FakeLocList([])

        with tempfile.TemporaryDirectory() as tmpdir:
            up = TikTokUploader(Path(tmpdir))

            # 1. Модалка «Включить автоматическую проверку контента?» закрывается через «Отмена»
            cancel_btn = _FakeBtn("Отмена")
            cc_modal = _FakeModal(
                "Включить автоматическую проверку контента?\nМы автоматически проверим ваше видео.",
                {"Отмена": [cancel_btn]},
            )
            page_cc = _FakePage([cc_modal])
            # Закрываем после первого клика, как в реальном браузере
            orig_click = cancel_btn.click
            def _close_on_click(**kwargs):
                orig_click(**kwargs)
                cc_modal.visible = False
            cancel_btn.click = _close_on_click

            self.assertTrue(up._dismiss_blocking_modals(page_cc))
            self.assertTrue(cancel_btn.clicked)
            self.assertFalse(cc_modal.visible)

            # 2. Модалка «Не удалось загрузить» НЕ закрывается _dismiss_blocking_modals,
            #    детектируется _detect_upload_error и ретраится через «Повторить попытку»
            retry_btn = _FakeBtn("Повторить попытку")
            err_cancel_btn = _FakeBtn("Отмена")
            err_modal = _FakeModal(
                "Не удалось загрузить\nЧто-то пошло не так. Вы можете повторить попытку или заменить видео.",
                {"Повторить попытку": [retry_btn], "Отмена": [err_cancel_btn]},
            )
            page_err = _FakePage([err_modal])
            self.assertFalse(up._dismiss_blocking_modals(page_err))
            self.assertFalse(err_cancel_btn.clicked)
            err_txt = up._detect_upload_error(page_err)
            self.assertIn("не удалось загрузить", err_txt.lower())
            self.assertTrue(up._retry_failed_upload(page_err))
            self.assertTrue(retry_btn.clicked)

    def test_fill_caption_box_requires_focus_and_uses_locator_press(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            up = TikTokUploader(Path(tmpdir))

            mock_page = MagicMock()
            mock_page.frames = []
            mock_page.locator.return_value.count.return_value = 0

            # 1. Когда фокус внутри cap_box, используем cap_box.press("Control+A"/"Backspace"/"Escape"),
            #    а НЕ page.keyboard.press("Control+A")
            cap_focused = MagicMock()
            cap_focused.evaluate.return_value = True
            cap_focused.inner_text.return_value = ""
            ok = up._fill_caption_box(mock_page, cap_focused, "Тестовое описание #t2x2")
            self.assertTrue(ok)
            pressed_keys = [c.args[0] for c in cap_focused.press.call_args_list]
            self.assertIn("Control+A", pressed_keys)
            self.assertIn("Backspace", pressed_keys)
            self.assertIn("Escape", pressed_keys)
            mock_page.keyboard.press.assert_not_called()
            mock_page.keyboard.insert_text.assert_called_once_with("Тестовое описание #t2x2")

            # 2. Когда фокус не в cap_box, возвращаем False и НЕ жмём Control+A
            mock_page.reset_mock()
            mock_page.locator.return_value.count.return_value = 0
            cap_unfocused = MagicMock()
            cap_unfocused.evaluate.return_value = False
            ok_unfocused = up._fill_caption_box(mock_page, cap_unfocused, "Не должно выделиться")
            self.assertFalse(ok_unfocused)
            cap_unfocused.press.assert_not_called()
            mock_page.keyboard.press.assert_not_called()
            mock_page.keyboard.insert_text.assert_not_called()


class TestGameHashtagsAndUpgrades(unittest.TestCase):
    def test_game_name_to_hashtags_and_metadata_propagation(self) -> None:
        self.assertEqual(game_name_to_hashtags("Counter-Strike 2"), ["#cs2", "#кс2"])
        self.assertEqual(game_name_to_hashtags("Grand Theft Auto V"), ["#gta5", "#гта5"])
        self.assertEqual(game_name_to_hashtags("Just Chatting"), ["#общение", "#irl"])
        self.assertEqual(game_name_to_hashtags("Balatro"), ["#balatro"])
        self.assertEqual(game_name_to_hashtags(""), [])

        title, desc = build_shorts_metadata(
            channel="recrent",
            moment_tag="🔥 Хайп",
            transcript_text="Вот это нереальный выстрел прямо через дым!",
            game_name="Counter-Strike 2",
        )
        self.assertLessEqual(len(title), 100)
        self.assertIn("#cs2", desc.lower())
        self.assertIn("#кс2", desc.lower())

        tt_cap = build_tiktok_caption(
            channel="recrent",
            moment_tag="🔥 Хайп",
            transcript_text="Вот это нереальный выстрел прямо через дым!",
            game_name="Counter-Strike 2",
        )
        self.assertIn("#cs2", tt_cap.lower())
        self.assertNotIn("#shorts", tt_cap.lower())

        comm = build_shorts_first_comment(
            channel="recrent",
            moment_tag="🔥 Хайп",
            transcript_text="Вот это нереальный выстрел прямо через дым!",
            game_name="Counter-Strike 2",
        )
        self.assertIn("Counter-Strike 2", comm)

    def test_schedule_window_and_jitter(self) -> None:
        # Disabled -> always ready
        self.assertEqual(seconds_until_publish_window({"enabled": False}, datetime(2026, 12, 26, 3, 30)), (0.0, ""))

        cfg = {"enabled": True, "start_hour": 11, "end_hour": 23}
        self.assertEqual(seconds_until_publish_window(cfg, datetime(2026, 12, 26, 12, 0)), (0.0, ""))
        self.assertEqual(seconds_until_publish_window(cfg, datetime(2026, 12, 26, 23, 45)), (0.0, ""))

        wait_before, lbl_before = seconds_until_publish_window(cfg, datetime(2026, 12, 26, 9, 30))
        self.assertAlmostEqual(wait_before, 5400.0, places=0)
        self.assertEqual(lbl_before, "до 11:00")

        # After end_hour when end < 23 -> waits until tomorrow start_hour
        cfg_early = {"enabled": True, "start_hour": 11, "end_hour": 21}
        wait_after, lbl_after = seconds_until_publish_window(cfg_early, datetime(2026, 12, 26, 23, 0))
        self.assertAlmostEqual(wait_after, 12 * 3600.0, places=0)
        self.assertEqual(lbl_after, "до 11:00")

        # Overnight wrap 18..2
        cfg_night = {"enabled": True, "start_hour": 18, "end_hour": 2}
        self.assertEqual(seconds_until_publish_window(cfg_night, datetime(2026, 12, 26, 22, 0)), (0.0, ""))
        self.assertEqual(seconds_until_publish_window(cfg_night, datetime(2026, 12, 26, 1, 30)), (0.0, ""))
        wait_day, lbl_day = seconds_until_publish_window(cfg_night, datetime(2026, 12, 26, 10, 0))
        self.assertAlmostEqual(wait_day, 8 * 3600.0, places=0)
        self.assertEqual(lbl_day, "до 18:00")

        self.assertEqual(compute_jitter_seconds({"jitter_min_minutes": 4, "jitter_max_minutes": 17}, 0.0), 0.0)
        j_val = compute_jitter_seconds({"jitter_min_minutes": 5, "jitter_max_minutes": 10}, 3600.0)
        self.assertGreaterEqual(j_val, 300.0)
        self.assertLessEqual(j_val, 600.0)

    def test_transcript_similarity_and_dedup(self) -> None:
        a = "Сломал машину прямо перед финишем гонки на мосту"
        b = "Сломал машину прямо перед финишем гонки в городе"
        c = "Купил новый нож в магазине и пошёл в раунд"
        self.assertGreater(compute_transcript_similarity(a, b), 0.6)
        self.assertLess(compute_transcript_similarity(a, c), 0.2)

        now = time.time()
        existing = [
            {"channel": "sasavot", "transcript_text": a, "created_ts": now - 60, "hype_rank": 70.0},
            {"channel": "buster", "transcript_text": a, "created_ts": now - 30, "hype_rank": 90.0},
        ]
        dup = find_duplicate_clip_in_pool(
            {"channel": "sasavot", "transcript_text": b, "created_ts": now, "hype_rank": 80.0},
            existing,
        )
        self.assertIs(dup, existing[0])

        far = find_duplicate_clip_in_pool(
            {"channel": "sasavot", "transcript_text": b, "created_ts": now + 600, "hype_rank": 80.0},
            existing,
        )
        self.assertIsNone(far)

    def test_debug_screenshot_pruning_and_buffer_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            class _FakePage:
                url = "https://studio.youtube.com/test"

                def screenshot(self, path: str, full_page: bool = False) -> None:
                    Path(path).write_bytes(b"PNGDATA")

            page = _FakePage()
            saved_paths = []
            for i in range(5):
                p = save_debug_error_screenshot(page, base, prefix="tt_err", error_msg=f"err {i}", max_keep=3)
                self.assertIsNotNone(p)
                assert p is not None
                ts_val = 1000.0 + i * 10.0
                os.utime(p, (ts_val, ts_val))
                saved_paths.append(p)
                time.sleep(0.01)

            err_dir = base / "buffer" / "debug_errors"
            remaining_pngs = list(err_dir.glob("*.png"))
            self.assertEqual(len(remaining_pngs), 3)
            self.assertTrue(all(p.with_suffix(".txt").exists() for p in remaining_pngs))

            # Проверка очистки старых временных файлов в buffer/
            buf = base / "buffer"
            ch_dir = buf / "t2x2"
            ch_dir.mkdir(parents=True, exist_ok=True)
            thumbs_dir = buf / "_thumbs"
            thumbs_dir.mkdir(parents=True, exist_ok=True)

            stale_render = buf / "render_old.mp4"
            stale_tt = buf / "tt_clip_1_2.mp4"
            stale_ch_raw = ch_dir / "raw_old.mp4"
            fresh_render = buf / "render_new.mp4"
            pool_json = buf / "_top5_pool.json"
            live_seg = ch_dir / "seg_1_01_000001.ts"
            thumb_file = thumbs_dir / "x.jpg"

            for f in (stale_render, stale_tt, stale_ch_raw, fresh_render, pool_json, live_seg, thumb_file):
                f.write_bytes(b"123456")

            old_ts = time.time() - 5 * 3600.0
            for f in (stale_render, stale_tt, stale_ch_raw, pool_json, live_seg, thumb_file):
                os.utime(f, (old_ts, old_ts))

            cnt, freed = cleanup_stale_buffer_files(buf, max_age_hours=3.0)
            self.assertEqual(cnt, 3)
            self.assertEqual(freed, 18)
            self.assertFalse(stale_render.exists())
            self.assertFalse(stale_tt.exists())
            self.assertFalse(stale_ch_raw.exists())
            self.assertTrue(fresh_render.exists())
            self.assertTrue(pool_json.exists())
            self.assertTrue(live_seg.exists())
            self.assertTrue(thumb_file.exists())

    def test_channel_analytics_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            clips_dir = Path(tmpdir) / "clips"
            clips_dir.mkdir()
            (clips_dir / "с_баннером_t2x2_20261226_010101_score80.mp4").write_bytes(b"x")
            (clips_dir / "с_баннером_recrent_20261226_020202_score90.mp4").write_bytes(b"x")

            today = datetime.now().strftime("%Y-%m-%d")
            yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            yt_hist = {
                "uploads": {
                    "clip_a.mp4": {"date": today, "uploaded_at": f"{today} 12:00:00"},
                    "с_баннером_recrent_20261225_100000_score70.mp4": {"date": yesterday, "uploaded_at": f"{yesterday} 10:00:00"},
                }
            }
            tt_hist = {
                "uploads": {
                    "clip_a.mp4": {"date": today, "uploaded_at": f"{today} 12:05:00"},
                }
            }
            meta = {"clip_a.mp4": {"channel": "t2x2"}}
            res = build_channel_analytics(clips_dir, ["t2x2", "recrent", "buster"], yt_hist, tt_hist, meta)
            self.assertEqual(res["totals"]["yt_total"], 2)
            self.assertEqual(res["totals"]["yt_today"], 1)
            self.assertEqual(res["totals"]["tt_total"], 1)
            self.assertEqual(res["totals"]["clips_on_disk"], 2)
            by_ch = {r["channel"]: r for r in res["channels"]}
            self.assertEqual(by_ch["t2x2"]["yt_total"], 1)
            self.assertEqual(by_ch["t2x2"]["tt_total"], 1)
            self.assertEqual(by_ch["t2x2"]["clips_on_disk"], 1)
            self.assertEqual(by_ch["recrent"]["yt_total"], 1)
            self.assertEqual(by_ch["recrent"]["yt_today"], 0)
            self.assertEqual(by_ch["buster"]["yt_total"], 0)

    def test_audio_master_filter_and_subtitle_safe_zone(self) -> None:
        vc_on = VideoClipper.__new__(VideoClipper)
        vc_on.audio_normalize = True
        self.assertIn("loudnorm=I=-14", vc_on._audio_master_filter())
        self.assertIn("alimiter=limit=0.95", vc_on._audio_master_filter())
        vc_off = VideoClipper.__new__(VideoClipper)
        vc_off.audio_normalize = False
        self.assertNotIn("loudnorm", vc_off._audio_master_filter())

        self.assertIn("Segoe UI Black", SUBTITLE_FONT_CHOICES)
        sg = SubtitleGenerator(
            {"font_name": "Segoe UI Black", "font_size": 72, "margin_v": 420, "safe_zone_margins": True},
            {"mode": "tiktok", "width": 1080, "height": 1920},
        )
        doc = sg._build_ass_document([[WordTiming("Привет", 0.5, 1.0)]])
        self.assertIn("Style: TikTok,Segoe UI Black,72,", doc)
        self.assertIn(",110,140,420,1", doc)

    def test_ai_secret_file_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            self.assertEqual(load_ai_secret_key(tmp), "")
            save_ai_secret_key("secret-test-val", tmp)
            self.assertEqual(load_ai_secret_key(tmp), "secret-test-val")
            enh = AIMetadataEnhancer({"enabled": True, "provider": "gemini", "api_key": ""}, base_dir=tmp)
            self.assertTrue(enh.is_configured())
            self.assertEqual(enh._resolve_api_key(), "secret-test-val")

    def test_ai_metadata_enhancer_gemini_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            enhancer = AIMetadataEnhancer(
                {"enabled": True, "provider": "gemini", "api_key": "fake-key-for-test", "model": "gemini-3.5-flash-lite"},
                base_dir=Path(tmpdir),
            )
            fake_resp = MagicMock()
            fake_resp.raise_for_status.return_value = None
            fake_resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '```json\n{"yt_title": "Рекрент дал невероятный клатч! #recrent", "yt_desc": "Жёсткий раунд", "tt_caption": "Нереальный момент #shorts", "first_comment": "Оцените клатч от 1 до 10?"}\n```'
                                }
                            ]
                        }
                    }
                ]
            }

            with patch("ai_metadata.requests.post", return_value=fake_resp) as mock_post:
                out = enhancer.enhance_metadata(
                    channel="recrent",
                    moment_tag="🔥 Хайп",
                    transcript_text="Вот это клатч один в четыре на мираже",
                    game_name="Counter-Strike 2",
                    fallback_yt_title="FB Title",
                    fallback_yt_desc="#recrent #cs2 #shorts",
                    fallback_tt_caption="#recrent #cs2 #рек",
                    fallback_comment="FB Comment",
                )
            self.assertTrue(out["used_ai"])
            self.assertIn("Рекрент дал невероятный клатч", out["yt_title"])
            self.assertIn("#cs2", out["yt_desc"])
            self.assertNotIn("#shorts", out["tt_caption"].lower())
            self.assertIn("#cs2", out["tt_caption"])
            # Проверяем безопасность заголовка (ключ не в URL) и отсутствие deprecated temperature
            call_url = mock_post.call_args[0][0]
            call_kwargs = mock_post.call_args[1]
            self.assertNotIn("fake-key-for-test", call_url)
            self.assertEqual(call_kwargs["headers"].get("x-goog-api-key"), "fake-key-for-test")
            self.assertNotIn("temperature", call_kwargs["json"].get("generationConfig", {}))

            # Fallback при ошибке сети
            with patch("ai_metadata.requests.post", side_effect=requests.Timeout("timeout")):
                fb = enhancer.enhance_metadata(
                    channel="recrent",
                    moment_tag="🔥 Хайп",
                    transcript_text="Вот это клатч один в четыре на мираже",
                    game_name="Counter-Strike 2",
                    fallback_yt_title="FB Title",
                    fallback_yt_desc="#recrent #cs2 #shorts",
                    fallback_tt_caption="#recrent #cs2 #рек",
                    fallback_comment="FB Comment",
                )
            self.assertFalse(fb["used_ai"])
            self.assertEqual(fb["yt_title"], "FB Title")
            self.assertEqual(fb["first_comment"], "FB Comment")


if __name__ == "__main__":
    unittest.main()
