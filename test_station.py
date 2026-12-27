#!/usr/bin/env python3
"""Assert-based self-checks for station.py — runs without network, audio, or ollama."""

import datetime
import json
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from urllib.error import URLError

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import station


def _set_home(monkeypath, d):
    monkeypath["home"] = station.Path.home
    station.Path.home = lambda: Path(d)


def test_default_music_dir_picks_existing_folder():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "Music"
        p.mkdir()
        (p / "song.mp3").write_bytes(b"")
        _set_home({}, d)
        try:
            assert station.default_music_dir() == p
        finally:
            station.Path.home = Path.home


def test_default_music_dir_falls_back_to_music():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "Music").mkdir(parents=True, exist_ok=True)
        (Path(d) / "Downloads").mkdir(parents=True, exist_ok=True)
        _set_home({}, d)
        try:
            assert station.default_music_dir() == Path(d) / "Music"
        finally:
            station.Path.home = Path.home


def test_scan_recurses_into_subfolders():
    # Music in nested subfolders should still be discovered (rglob, not iterdir).
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "music"
        (root / "Artist A" / "Album A").mkdir(parents=True)
        (root / "top.mp3").write_bytes(b"")
        (root / "Artist A" / "Album A" / "deep.mp3").write_bytes(b"")

        class _Info:
            duration = 1.0

        orig_info = station.sf.info
        station.sf.info = lambda path: _Info()
        try:
            tracks = station.scan(root)
        finally:
            station.sf.info = orig_info
            shutil.rmtree(root, ignore_errors=True)
        names = {t["name"] for t in tracks}
        assert names == {"top.mp3", "deep.mp3"}, names


def test_weather_codes_map():
    assert station.WEATHER_CODES[0] == "clear"
    assert station.WEATHER_CODES[63] == "rain"
    assert station.WEATHER_CODES[95] == "thunderstorm"


def test_track_line_uses_metadata():
    t = {"name": "Song.mp3", "artist": "The Offspring", "album": "Smash", "year": "1994",
         "genre": "Punk", "duration": 200.5, "tempo": 120.0}
    line = station._track_line(t)
    assert "Song.mp3" in line
    assert "The Offspring" in line
    assert "Smash" in line
    assert "1994" in line
    assert "Punk" in line
    assert "200s" in line


def test_llm_intro_fallback_contains_weather_and_news():
    ctx = {"weather": "18°C, clear", "headlines": ["Market rally", "Storm warning"]}

    orig_urlopen = station.urllib.request.urlopen
    station.urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
        URLError("offline")
    )
    try:
        text = station.llm_intro("Track.mp3 by Artist - 200s", ctx, "Bryce FM",
                                 "llama3.2")
    finally:
        station.urllib.request.urlopen = orig_urlopen
    assert "Bryce FM" in text
    assert "18°C" in text
    assert "Market rally" in text
    assert "Storm warning" in text
    assert "Track.mp3" in text


def test_llm_intro_skips_news_when_disabled():
    ctx = {"weather": "18°C, clear", "headlines": ["Market rally", "Storm warning"]}

    orig_urlopen = station.urllib.request.urlopen
    station.urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
        URLError("offline")
    )
    try:
        text = station.llm_intro("Track.mp3 by Artist - 200s", ctx, "Bryce FM",
                                 "llama3.2", news_enabled=False)
    finally:
        station.urllib.request.urlopen = orig_urlopen
    assert "Bryce FM" in text
    assert "18°C" in text
    assert "Market rally" not in text
    assert "Storm warning" not in text


class _CannedResp:
    def __init__(self, text):
        self._text = text

    def read(self):
        return json.dumps({"message": {"content": self._text}}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_llm_intro_receives_intro_memory_to_avoid_repetition():
    # When intro_memory is provided, the LLM is told not to repeat phrases or
    # themes from recent intros, so the DJ doesn't sound like a broken record.
    sent = {}

    def fake_urlopen(req, *a, **k):
        sent["body"] = json.loads(req.data)["messages"][0]["content"]
        return _CannedResp("fresh DJ intro about the next song")

    orig = station.urllib.request.urlopen
    station.urllib.request.urlopen = fake_urlopen
    try:
        station.llm_intro("Track.mp3 by Artist - 200s",
                          {"weather": "sunny", "headlines": []},
                          "Bryce FM", "llama3.2",
                          intro_memory=["talk about sunny weather in Portland"])
    finally:
        station.urllib.request.urlopen = orig
    body = sent["body"]
    assert "Avoid repeating phrases or themes from these recent intros" in body
    assert "talk about sunny weather in Portland" in body


def test_llm_intro_without_intro_memory_has_no_memory_bit():
    # No recent intros → nothing to avoid repeating, so no memory_bit in prompt.
    sent = {}

    def fake_urlopen(req, *a, **k):
        sent["body"] = json.loads(req.data)["messages"][0]["content"]
        return _CannedResp("intro")

    orig = station.urllib.request.urlopen
    station.urllib.request.urlopen = fake_urlopen
    try:
        station.llm_intro("Track.mp3 by Artist - 200s",
                          {"weather": "sunny", "headlines": []},
                          "Bryce FM", "llama3.2")
    finally:
        station.urllib.request.urlopen = orig
    assert "Avoid repeating phrases or themes from these recent intros" not in sent["body"]


def test_load_learning_defaults_include_intro_memory_and_artists():
    # Fresh (or corrupt) learning file yields defaults including intro_memory
    # and artists so callers can safely .get() them. Point home at an empty dir
    # so no real ~/.radio_learning.json interferes.
    with tempfile.TemporaryDirectory() as d:
        _set_home({}, d)
        try:
            assert station.load_learning() == {
                "tracks": {}, "genres": {}, "intro_memory": [], "artists": {}}
        finally:
            station.Path.home = Path.home


def test_launch_gui_defaults_news_off():
    # Fresh GUI must start with news off so it never speaks headlines unless
    # the user explicitly clicks the "Play news headlines" checkbox.
    import inspect
    sig = inspect.signature(station.launch_gui)
    assert sig.parameters["news_enabled"].default is False, \
        f"news_enabled default is {sig.parameters['news_enabled'].default!r}, expected False"


def test_refresh_context_reads_news_callable_each_cycle():
    # Toggling a callable news_enabled mid-session stops news fetches live,
    # instead of freezing the choice at startup.
    orig_news, orig_weather = station.news, station.weather
    news_calls = {"n": 0}

    def fake_weather(c):
        if weather_calls["n"] >= 1:
            raise SystemExit  # break the refresh loop after one weather fetch
        weather_calls["n"] += 1
        return "sunny"

    def fake_news(u):
        news_calls["n"] += 1
        return ["Headline"]

    station.weather = fake_weather
    station.news = fake_news
    weather_calls = {"n": 0}
    ctx = {}
    enabled = [True]

    def toggle():
        return enabled[0]

    ev = threading.Event()
    ev.set()
    orig_sleep = station.time.sleep
    station.time.sleep = lambda s: (_ for _ in ()).throw(SystemExit)
    try:
        enabled[0] = True
        ev.set()
        try:
            station.refresh_context(lambda: "Portland", "http://x", ctx,
                                    wake_event=ev, news_enabled=toggle)
        except SystemExit:
            pass
        on_first = news_calls["n"]
        enabled[0] = False
        weather_calls["n"] = 0
        ev.set()
        try:
            station.refresh_context(lambda: "Portland", "http://x", ctx,
                                    wake_event=ev, news_enabled=toggle)
        except SystemExit:
            pass
        on_second = news_calls["n"]
    finally:
        station.news, station.weather = orig_news, orig_weather
        station.time.sleep = orig_sleep
    assert on_first == 1, f"news should fetch once when enabled, got {on_first}"
    assert on_second == 1, f"news should not refetch when disabled, got {on_second}"


def test_build_events_station_ids_and_times():
    tracks = [{"path": Path("a.wav"), "name": "a.wav", "beats": [], "duration": 10.0,
               "tempo": 120.0}]
    events, _ = station.build_events(tracks, ["a.wav"], {}, "Bryce FM", "llama3.2", Path("/tmp"))
    voices = [e for e in events if e["event_type"] == "voice"]
    assert voices[0]["kind"] == "intro"



def test_tracks_play_to_completion_no_overlap():
    # No track is cut off early and nothing plays over anything: each track
    # plays at full gain to its natural end, and the next track starts exactly
    # when the previous one ends (beat-snapped).
    station.INTRO_EVERY = 1
    station.SWEEPER_EVERY = 0
    beats = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    tracks = [
        {"path": Path("t0.wav"), "name": "t0.wav", "beats": beats,
         "duration": 10.0, "tempo": 120.0},
        {"path": Path("t1.wav"), "name": "t1.wav", "beats": beats,
         "duration": 10.0, "tempo": 120.0},
    ]
    events, _ = station.build_events(tracks, ["t0.wav", "t1.wav"], {}, "Bryce FM",
                                     "llama3.2", Path("/tmp"), news_enabled=False)
    track_events = [e for e in events if e["event_type"] == "track"]
    assert len(track_events) == 2
    # both tracks play at full gain, nothing cut off
    assert track_events[0]["gain"] == 1.0
    assert track_events[1]["gain"] == 1.0
    assert "gain_fn" not in track_events[0]
    assert "gain_fn" not in track_events[1]
    # t1 starts exactly when t0 ends — no overlap, nothing cut off
    assert track_events[1]["start"] == 10.0
    assert track_events[1]["start"] == track_events[0]["start"] + track_events[0]["duration"]


def test_free_done_sources_releases_decoded_audio():
    mixer = station.Mixer(station.SR)
    import numpy as np
    audio = np.zeros((station.SR, 2), dtype=np.float32)
    e0 = {"name": "t0.wav", "audio": audio.copy()}
    e1 = {"name": "t1.wav", "audio": audio.copy()}
    e2 = {"name": "t2.wav", "audio": None}  # no audio loaded yet
    mixer.add(e0, start=0.0)
    mixer.add(e1, start=10.0)
    mixer.add(e2, start=20.0)
    mixer.sources[0]["done"] = True   # t0 finished
    mixer.sources[1]["done"] = False  # t1 still playing
    station._free_done_sources(mixer)
    assert e0["audio"] is None        # freed
    assert e1["audio"] is not None    # still playing, kept
    assert e2["audio"] is None        # was already None, stays None


def test_news_parses_rss():
    xml = """<?xml version=\"1.0\"?>
    <rss version=\"2.0\"><channel>
      <item><title>First headline</title></item>
      <item><title>Second headline</title></item>
    </channel></rss>"""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    heads = station._headlines(root, 2)
    assert heads == ["First headline", "Second headline"]


def test_wake_event_path_skips_time_sleep():
    # With a pre-set wake_event, refresh_context must use wait() (returning
    # immediately), never time.sleep — so a city change re-fetches at once.
    sleep_calls = []
    orig_sleep, orig_weather, orig_news = station.time.sleep, station.weather, station.news
    station.time.sleep = lambda s: sleep_calls.append(s)
    weather_calls = {"n": 0}

    def fake_weather(c):
        weather_calls["n"] += 1
        if weather_calls["n"] >= 2:
            raise SystemExit
        return "sunny"

    station.weather = fake_weather
    station.news = lambda u: []
    ctx = {}
    ev = threading.Event()
    ev.set()  # pre-set: wait() returns immediately, then clears
    try:
        try:
            station.refresh_context(lambda: "Portland", "http://x", ctx, wake_event=ev)
        except SystemExit:
            pass
    finally:
        station.time.sleep, station.weather, station.news = orig_sleep, orig_weather, orig_news
    assert sleep_calls == [], f"wake path should not call time.sleep, got {sleep_calls}"
    assert weather_calls["n"] >= 1


def test_no_wake_event_uses_time_sleep():
    # Without a wake_event, refresh_context falls back to time.sleep(WEATHER_REFRESH).
    sleep_calls = []
    orig_sleep, orig_weather, orig_news = station.time.sleep, station.weather, station.news
    station.time.sleep = lambda s: sleep_calls.append(s) or (_ for _ in ()).throw(SystemExit)
    station.weather = lambda c: "sunny"
    station.news = lambda u: []
    ctx = {}
    try:
        try:
            station.refresh_context(lambda: "Portland", "http://x", ctx, wake_event=None)
        except SystemExit:
            pass
    finally:
        station.time.sleep, station.weather, station.news = orig_sleep, orig_weather, orig_news
    assert sleep_calls == [station.WEATHER_REFRESH], \
        f"non-wake path should sleep WEATHER_REFRESH, got {sleep_calls}"


def test_current_track_anchored_to_stream_open_not_play_call():
    # The GUI shows the track that's actually playing. `play()` captures
    # `started` before the audio stream opens, so if we don't re-anchor at
    # stream-open time, `elapsed` runs ahead of the mixer's real render
    # position and the GUI displays the wrong (next) track.
    import sounddevice as sd
    orig_query, orig_stream, orig_sleep = sd.query_devices, sd.OutputStream, sd.sleep

    class _Stream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    sd.query_devices = lambda: [{"name": "hw:0", "max_output_channels": 2}]
    sd.OutputStream = lambda *a, **k: _Stream()
    sd.sleep = lambda ms: None

    try:
        station.current_track = None
        SR = station.SR
        tr = {"path": Path("t.wav"), "name": "t.wav",
              "audio": np.zeros((int(10 * SR), 2), dtype=np.float32),
              "duration": 10.0, "tempo": 120.0, "beats": []}
        ev = {"event_type": "track", "path": tr["path"], "start": 0.0,
              "track": "t.wav", "audio": tr["audio"], "gain": 1.0,
              "duration": 10.0, "beats": []}
        events = [ev]
        mixer = station.Mixer(SR)
        mixer.add(ev, start=0.0, gain=1.0, gain_fn=None)

        stop_event = threading.Event()
        # play() was called 100s before the stream opened -> stale `started`
        started_stale = time.time() - 100
        station._try_output_device(events, mixer, time.time() + 0.1,
                                   started_stale, stop_event, 0)
    finally:
        sd.query_devices, sd.OutputStream, sd.sleep = (
            orig_query, orig_stream, orig_sleep)

    assert station.current_track == "t.wav", \
        f"expected current_track=t.wav (stream-open anchored), got {station.current_track!r}"


def test_play_headless_streaming_does_not_grab_soundcard():
    # "On air" with a streamer must not open sd.OutputStream — the soundcard
    # stays free for VLC — while the mixer still pumps a continuous mix into
    # the streamer sink and current_track stays in sync.
    import sounddevice as sd
    orig_query, orig_stream, orig_sleep = sd.query_devices, sd.OutputStream, sd.sleep
    opened = []

    class _Stream:
        def __enter__(self):
            opened.append(True)
            return self

        def __exit__(self, *a):
            return False

    sd.query_devices = lambda: [{"name": "hw:0", "max_output_channels": 2}]
    sd.OutputStream = lambda *a, **k: _Stream()
    sd.sleep = lambda ms: None

    try:
        station.current_track = None
        SR = station.SR
        tr = {"path": Path("t.wav"), "name": "t.wav",
              "audio": np.zeros((int(0.3 * SR), 2), dtype=np.float32),
              "duration": 0.3, "tempo": 120.0, "beats": []}
        ev = {"event_type": "track", "path": tr["path"], "start": 0.0,
              "track": "t.wav", "audio": tr["audio"], "gain": 1.0,
              "duration": 0.3, "beats": []}
        events = [ev]
        mixer = station.Mixer(SR)
        mixer.add(ev, start=0.0, gain=1.0, gain_fn=None)
        stop_event = threading.Event()
        fed = []
        # Assign `write` on the instance: a function stored on the class would
        # be bound as a method and receive (self, data) = 2 args.
        class _Sink:
            pass

        streamer = _Sink()
        streamer.write = lambda data: fed.append(data)
        station.play(events, None, None, streamer=streamer,
                     stop_event=stop_event)
        assert not opened, \
            "sd.OutputStream must not be opened when streaming (headless)"
        assert fed, "streamer sink must receive the mix"
        assert station.current_track == "t.wav"
    finally:
        sd.query_devices, sd.OutputStream, sd.sleep = (
            orig_query, orig_stream, orig_sleep)


def test_format_clock_inserts_news_weather_station_id():
    # format_clock_events emits events at 15-min marks strictly between
    # from_t and to_t: news at :30, weather at :15/:45, station ID at :00.
    # t=0 is skipped (the first track starts immediately).
    station.INTRO_EVERY = 2
    station.SWEEPER_EVERY = 2
    evts = station.format_clock_events(0.0, 3600.0, "Bryce FM", {})
    kinds = [e["kind"] for e in evts]
    starts = sorted(int(e["start"]) for e in evts)
    # t=900 (15m): weather; t=1800 (30m): news; t=2700 (45m): weather.
    # t=3600 (60m) excluded because mark < to_t is False at equality.
    assert kinds.count("news") == 1        # t=1800 only
    assert kinds.count("weather") == 2     # t=900 and t=2700
    assert kinds.count("station_id") == 0  # t=0 skipped, t=3600 excluded
    assert starts == [900, 1800, 2700]     # in chronological order


def test_build_events_alternates_intro_and_sweeper():
    # With INTRO_EVERY=2 and SWEEPER_EVERY=2, odd tracks get intros,
    # even tracks get sweepers.
    station.INTRO_EVERY = 2
    station.SWEEPER_EVERY = 2
    tracks = [{"path": Path(f"t{i}.wav"), "name": f"t{i}.wav", "beats": [],
               "duration": 10.0, "tempo": 120.0} for i in range(4)]
    order = [f"t{i}.wav" for i in range(4)]
    events, _ = station.build_events(tracks, order, {}, "Bryce FM", "llama3.2",
                                     Path("/tmp"))
    voices = [e for e in events if e["event_type"] == "voice"]
    kinds = [v["kind"] for v in voices]
    assert kinds == ["intro", "sweeper", "intro", "sweeper"], kinds


def test_voice_event_new_kinds():
    # _voice_event should handle sweeper, weather, and news kinds.
    voice_dir = Path("/tmp")

    ev = {"kind": "sweeper", "audio": None}
    station._voice_event(ev, "", {}, "Bryce FM", "llama3.2", voice_dir)
    assert ev["audio"] is not None

    ev = {"kind": "weather", "audio": None}
    station._voice_event(ev, "", {"weather": "50°F, sunny"}, "Bryce FM", "llama3.2",
                         voice_dir)
    assert ev["audio"] is not None

    ev = {"kind": "news", "audio": None}
    station._voice_event(ev, "", {"headlines": ["Market rally"]}, "Bryce FM", "llama3.2",
                         voice_dir)
    assert ev["audio"] is not None


def test_show_error_reuses_qapplication():
    # Module under test: station.show_error. Behaviour: show_error must reuse
    # the existing QApplication instance and never create a second one (a second
    # QApplication can hard-crash the windowing system).
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    shown = []
    # Patch QMessageBox.exec to capture the dialog without actually blocking.
    from PySide6.QtWidgets import QMessageBox
    real_exec = QMessageBox.exec

    def capture_exec(self):
        shown.append((self.windowTitle(), self.text()))
        return QMessageBox.Ok

    QMessageBox.exec = capture_exec
    try:
        before = QApplication.instance()
        station.show_error("title", "message")
        after = QApplication.instance()
        assert after is before, "show_error replaced the QApplication instance"
        assert shown, "QMessageBox.exec was not called"
        assert shown[0][0] == "title", shown
        assert shown[0][1] == "message", shown
    finally:
        QMessageBox.exec = real_exec


def test_record_feedback_counts_plays_skips_and_skips_streak():
    home = Path(tempfile.mkdtemp()) / "learn_home"
    home.mkdir()
    orig_home = station.Path.home
    station.Path.home = lambda: home
    try:
        learning = {}
        station.record_feedback(learning, "A.mp3", "Punk", "played")
        station.record_feedback(learning, "A.mp3", "Punk", "played")
        station.record_feedback(learning, "B.mp3", "Rock", "skipped")
        station.record_feedback(learning, "C.mp3", "Punk", "skipped")
        assert learning["tracks"]["A.mp3"] == {"plays": 2, "skips": 0, "genre": "Punk"}
        assert learning["tracks"]["B.mp3"] == {"plays": 0, "skips": 1, "genre": "Rock"}
        assert learning["tracks"]["C.mp3"] == {"plays": 0, "skips": 1, "genre": "Punk"}
        assert learning["genres"]["Punk"] == {"plays": 2, "skips": 1}
        assert learning["genres"]["Rock"] == {"plays": 0, "skips": 1}
        assert learning["skip_streak"] == 2  # two skips in a row at the end
        station.record_feedback(learning, "D.mp3", "Jazz", "played")
        assert learning["skip_streak"] == 0  # a play clears the streak
    finally:
        station.Path.home = orig_home


def test_record_feedback_counts_per_artist_plays_and_skips():
    home = Path(tempfile.mkdtemp()) / "learn_home"
    home.mkdir()
    orig_home = station.Path.home
    station.Path.home = lambda: home
    try:
        learning = {}
        station.record_feedback(learning, "A.mp3", "Punk", "played", artist="The Offspring")
        station.record_feedback(learning, "A2.mp3", "Punk", "played", artist="The Offspring")
        station.record_feedback(learning, "B.mp3", "Rock", "skipped", artist="NOFX")
        assert learning["artists"]["The Offspring"] == {"plays": 2, "skips": 0}
        assert learning["artists"]["NOFX"] == {"plays": 0, "skips": 1}
    finally:
        station.Path.home = orig_home


def test_genre_order_deprioritizes_high_skip_artists():
    # Same genre, two artists: the much-skipped artist's track plays after the
    # fresher artist's track.
    learning = {"artists": {
        "Overplayed Band": {"plays": 0, "skips": 9},
        "Fresher Band": {"plays": 0, "skips": 0},
    }}
    tracks = [
        {"name": "overplayed.mp3", "genre": "Punk", "artist": "Overplayed Band"},
        {"name": "fresher.mp3", "genre": "Punk", "artist": "Fresher Band"},
    ]
    order = station._genre_order(tracks, learning)
    assert order.index("fresher.mp3") < order.index("overplayed.mp3")


def test_request_is_one_shot_per_pass():
    # set_request stores it; take_request returns it once then clears it.
    station.set_request("The Offspring")
    assert station.take_request() == "The Offspring"
    assert station.take_request() is None  # consumed, not repeated


def test_genre_order_moves_requested_track_to_front():
    # A conversational request moves matching track(s) to the front of the pass
    # and is consumed (read via the module-level pending request).
    station.set_request("offspring")
    tracks = [
        {"name": "aaa.mp3", "genre": "Punk", "artist": "Artist A"},
        {"name": "offspring.mp3", "genre": "Punk", "artist": "The Offspring"},
        {"name": "zzz.mp3", "genre": "Punk", "artist": "Artist Z"},
    ]
    order = station._genre_order(tracks, {})
    assert order[0] == "offspring.mp3"
    assert station.take_request() is None  # consumed by _genre_order


def test_llm_intro_weaves_album_year_genre_and_previous_track():
    # The intro prompt carries the song's album, year and genre, and segues from
    # the previous track in the pass when one is given.
    sent = {}

    def fake_urlopen(req, *a, **k):
        sent["body"] = json.loads(req.data)["messages"][0]["content"]
        return _CannedResp("intro")

    orig = station.urllib.request.urlopen
    station.urllib.request.urlopen = fake_urlopen
    try:
        station.llm_intro("Song.mp3 by The Offspring - from Smash - (1994) - Punk - 200s",
                          {"weather": "sunny", "headlines": []},
                          "Bryce FM", "llama3.2",
                          prev_track="Intro.mp3 by Artist A - from Debut - (1990) - Rock - 180s")
    finally:
        station.urllib.request.urlopen = orig
    body = sent["body"]
    assert "Smash" in body
    assert "1994" in body
    assert "Punk" in body
    assert "The previous track was Intro.mp3 by Artist A" in body
    assert "segue smoothly from it" in body


def test_llm_intro_without_previous_track_has_no_segue():
    # No previous track → no segue reference in the prompt.
    sent = {}

    def fake_urlopen(req, *a, **k):
        sent["body"] = json.loads(req.data)["messages"][0]["content"]
        return _CannedResp("intro")

    orig = station.urllib.request.urlopen
    station.urllib.request.urlopen = fake_urlopen
    try:
        station.llm_intro("Song.mp3 by The Offspring - from Smash - (1994) - Punk - 200s",
                          {"weather": "sunny", "headlines": []},
                          "Bryce FM", "llama3.2")
    finally:
        station.urllib.request.urlopen = orig
    assert "The previous track was" not in sent["body"]


def test_dj_chat_returns_ollama_reply():
    orig_urlopen = station.urllib.request.urlopen

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"message": {"content": "I\'ll play some punk next on Bryce FM."}}'

    station.urllib.request.urlopen = lambda *a, **k: _Resp()
    try:
        reply = station.dj_chat("play some punk", "Bryce FM", "llama3.2")
    finally:
        station.urllib.request.urlopen = orig_urlopen
    assert reply == "I'll play some punk next on Bryce FM."


def test_dj_chat_falls_back_when_ollama_offline():
    orig_urlopen = station.urllib.request.urlopen
    station.urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
        URLError("offline")
    )
    try:
        reply = station.dj_chat("play some punk", "Bryce FM", "llama3.2")
    finally:
        station.urllib.request.urlopen = orig_urlopen
    assert reply.startswith("You got it")


def test_dj_chat_sends_library_context_to_ollama():
    orig_urlopen = station.urllib.request.urlopen
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"message": {"content": "Got it."}}'

    def fake_open(req, *a, **k):
        captured["body"] = req.data.decode() if hasattr(req, "data") else ""
        return _Resp()

    station.urllib.request.urlopen = fake_open
    try:
        station.dj_chat(
            "what should I download?",
            "Bryce FM",
            "llama3.2",
            tracks=[
                {"name": "a.mp3", "artist": "Miles Davis", "genre": "Jazz"},
                {"name": "b.mp3", "artist": "The Offspring", "genre": "Punk"},
                {"name": "c.mp3", "artist": "Rancid", "genre": "Punk"},
            ],
            learning={},
        )
    finally:
        station.urllib.request.urlopen = orig_urlopen
    assert "Punk-heavy" in captured["body"]
    assert "Miles Davis" in captured["body"]


def test_genre_order_weights_by_learning():
    home = Path(tempfile.mkdtemp()) / "learn_home"
    home.mkdir()
    orig_home = station.Path.home
    station.Path.home = lambda: home
    try:
        learning = {"genres": {"Punk": {"plays": 5, "skips": 0},
                               "Jazz": {"plays": 0, "skips": 5}},
                    "tracks": {}}
        tracks = [
            {"path": Path("j1.wav"), "name": "j1.wav", "genre": "Jazz"},
            {"path": "p1.wav", "name": "p1.wav", "genre": "Punk"},
            {"path": "p2.wav", "name": "p2.wav", "genre": "Punk"},
        ]
        order = station._genre_order(tracks, learning)
        assert order[1] == "j1.wav", order  # Jazz second (lower genre score)
        assert set(order[::2]) == {"p1.wav", "p2.wav"}, order  # Punk at positions 0 and 2
        assert len(order) == 3
        # learning not mutated by ordering
        assert learning["genres"]["Punk"] == {"plays": 5, "skips": 0}
    finally:
        station.Path.home = orig_home


def test_library_summary_counts_genres_and_artists():
    tracks = [
        {"path": "a.wav", "name": "a.wav", "artist": "The Offspring", "genre": "Punk"},
        {"path": "b.wav", "name": "b.wav", "artist": "The Offspring", "genre": "Punk"},
        {"path": "c.wav", "name": "c.wav", "artist": "Miles Davis", "genre": "Jazz"},
    ]
    s = station.library_summary(tracks)
    assert s["n"] == 3
    assert s["genre_counts"] == {"Punk": 2, "Jazz": 1}
    assert s["artist_counts"] == {"The Offspring": 2, "Miles Davis": 1}
    assert "Jazz" not in s["missing"]  # present
    assert "Rock" in s["missing"]      # in catalog, not in library


def test_suggest_downloads_asks_llm_for_recommendations():
    # The LLM gets the library profile (genres, artists, play/skip history)
    # and returns its own download picks in its own words.
    tracks = [
        {"path": "j1.wav", "name": "j1.wav", "artist": "Miles Davis", "genre": "Jazz"},
        {"path": "p1.wav", "name": "p1.wav", "artist": "The Offspring", "genre": "Punk"},
    ]
    learning = {
        "genres": {"Punk": {"plays": 10, "skips": 2}, "Jazz": {"plays": 1, "skips": 0}},
        "artists": {"The Offspring": {"plays": 10, "skips": 2}},
    }
    sent = {}

    def fake_urlopen(req, *a, **k):
        sent["body"] = json.loads(req.data)["messages"][0]["content"]
        return _CannedResp(json.dumps([
            {"artist": "Buena Vista Social Club", "album": "Buena Vista Social Club",
             "genre": "Latin", "year": 1997, "reason": "you have no Latin yet"}
        ]))

    orig = station.urllib.request.urlopen
    station.urllib.request.urlopen = fake_urlopen
    try:
        suggs = station.suggest_downloads(tracks, learning, limit=3)
    finally:
        station.urllib.request.urlopen = orig
    assert len(suggs) == 1
    assert suggs[0]["artist"] == "Buena Vista Social Club"
    assert suggs[0]["genre"] == "Latin"
    body = sent["body"]
    # The prompt carries the real library profile, not hardcoded rules.
    assert "Punk" in body and "Jazz" in body
    assert "The Offspring" in body
    assert "Miles Davis" in body
    assert "10" in body  # play counts from learning


class _FakeMutagenFile:
    def __init__(self, path, easy=True):
        self.path = str(path)
        self.sets = {}
        self.saved = False
    def __setitem__(self, k, v):
        self.sets[k] = v
    def get(self, k, default=None):
        return self.sets.get(k, default)
    def save(self):
        self.saved = True


def test_write_meta_writes_id3_fields_and_saves():
    orig_file = station.mutagen.File
    fake_holder = {}
    def make_fake(path, easy=True):
        f = _FakeMutagenFile(path)
        fake_holder["f"] = f
        return f
    station.mutagen.File = make_fake
    try:
        p = type("P", (), {"name": "Song.mp3"})()
        assert station.write_meta(p, {
            "artist": "The Offspring",
            "title": "Self Esteem",
            "album": "Smash",
            "year": "1994",
            "genre": "Punk",
        }) is True
        f = fake_holder["f"]
        assert f.saved, "mutagen save() should be called"
        assert f.sets["artist"] == "The Offspring"
        assert f.sets["title"] == "Self Esteem"
        assert f.sets["album"] == "Smash"
        assert f.sets["date"] == "1994"
        assert f.sets["genre"] == "Punk"
    finally:
        station.mutagen.File = orig_file


def test_write_meta_returns_false_when_mutagen_fails():
    orig_file = station.mutagen.File
    station.mutagen.File = lambda path, easy=True: (_ for _ in ()).throw(
        Exception("no mutagen"))
    try:
        p = type("P", (), {"name": "Song.mp3"})()
        assert station.write_meta(p, {"artist": "The Offspring"}) is False
    finally:
        station.mutagen.File = orig_file


def test_canned_suggestions_thin_present_genre_before_well_represented():
    # Fallback: a genre with 1 track comes before a genre with many tracks.
    tracks = [
        {"path": f"p{i}.wav", "name": f"p{i}.wav", "artist": "The Offspring", "genre": "Punk"}
        for i in range(6)
    ] + [
        {"path": "j1.wav", "name": "j1.wav", "artist": "Miles Davis", "genre": "Jazz"},
    ]
    suggs = station._canned_suggestions(tracks, {})
    assert suggs
    assert suggs[0]["genre"] == "Jazz", suggs  # thin present genre (1 track) first
    punk_positions = [i for i, s in enumerate(suggs) if s["genre"] == "Punk"]
    if punk_positions:
        assert punk_positions[0] > 0, "Jazz (thin) should come before Punk (well represented)"


def test_canned_suggestions_still_fills_missing_genres():
    # Fallback: missing genres still get suggested after present ones.
    tracks = [
        {"path": "j1.wav", "name": "j1.wav", "artist": "Miles Davis", "genre": "Jazz"},
    ]
    suggs = station._canned_suggestions(tracks, {})
    assert suggs
    genres = [s["genre"] for s in suggs]
    assert "Jazz" in genres  # present genre suggested
    assert any(g not in {"Jazz"} for g in genres)  # plus missing genres


def test_suggest_downloads_empty_library():
    assert station.suggest_downloads([], {}) == []
    assert station._canned_suggestions([], {}) == []


def test_crate_report_mentions_track_count():
    tracks = [
        {"path": "a.wav", "name": "a.wav", "artist": "The Offspring", "genre": "Punk"},
    ]
    report = station.crate_report(tracks, {})
    assert "1 track" in report
    assert "Suggested to download:" in report


def test_parse_hour_spec_single_and_range():
    assert station._parse_hour_spec("20") == (20, 20)
    assert station._parse_hour_spec("8-10") == (8, 10)
    assert station._parse_hour_spec("0") == (0, 0)
    assert station._parse_hour_spec("23") == (23, 23)


def test_parse_hour_spec_rejects_bad_hours():
    for bad in ["", "24", "-1", "10-8", "abc", "8-10-12", "8-"]:
        try:
            station._parse_hour_spec(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_hour_matches():
    assert station._hour_matches("20", 20)
    assert not station._hour_matches("20", 19)
    assert station._hour_matches("8-10", 8)
    assert station._hour_matches("8-10", 10)
    assert not station._hour_matches("8-10", 7)
    assert not station._hour_matches("8-10", 11)


def test_genre_time_persistence_round_trip():
    home = Path(tempfile.mkdtemp()) / "gthome"
    home.mkdir()
    orig_home = station.Path.home
    station.Path.home = lambda: home
    try:
        assert station.load_genre_time() == {}
        station.save_genre_time({"8": "Classical", "20": "Blues", "9": "Jazz"})
        gt = station.load_genre_time()
        assert gt == {"8": "Classical", "20": "Blues", "9": "Jazz"}
        station.save_genre_time({})
        assert station.load_genre_time() == {}
    finally:
        station.Path.home = orig_home


def test_genre_order_prioritizes_rule_genre():
    learning = {"genres": {}, "tracks": {}}
    tracks = [
        {"path": Path("c1.wav"), "name": "c1.wav", "genre": "Classical"},
        {"path": Path("c2.wav"), "name": "c2.wav", "genre": "Classical"},
        {"path": Path("j1.wav"), "name": "j1.wav", "genre": "Jazz"},
        {"path": Path("r1.wav"), "name": "r1.wav", "genre": "Rock"},
    ]
    gt = {"20": "Classical"}
    order = station._genre_order(tracks, learning, genre_time=gt,
                                 now=datetime.datetime(2026, 1, 1, 20, 0))
    assert set(order[:2]) == {"c1.wav", "c2.wav"}, order  # Classical leads at 20:00
    assert set(order[2:]) == {"j1.wav", "r1.wav"}, order  # then normal round-robin
    assert set(order) == {"c1.wav", "c2.wav", "j1.wav", "r1.wav"}


def test_genre_order_no_rule_gives_normal_ordering():
    learning = {"genres": {}, "tracks": {}}
    tracks = [
        {"path": Path("j1.wav"), "name": "j1.wav", "genre": "Jazz"},
        {"path": Path("r1.wav"), "name": "r1.wav", "genre": "Rock"},
    ]
    order = station._genre_order(tracks, learning, genre_time={},
                                 now=datetime.datetime(2026, 1, 1, 12, 0))
    assert set(order) == {"j1.wav", "r1.wav"}
    assert len(order) == 2


def test_genre_order_unknown_genre_falls_back():
    learning = {"genres": {}, "tracks": {}}
    tracks = [
        {"path": Path("j1.wav"), "name": "j1.wav", "genre": "Jazz"},
        {"path": Path("r1.wav"), "name": "r1.wav", "genre": "Rock"},
    ]
    gt = {"20": "Blues"}  # no Blues tracks in library
    order = station._genre_order(tracks, learning, genre_time=gt,
                                 now=datetime.datetime(2026, 1, 1, 20, 0))
    assert set(order) == {"j1.wav", "r1.wav"}
    assert len(order) == 2


def test_genre_order_same_genre_chains_blocks():
    tracks = [
        {"path": Path("p1.wav"), "name": "p1.wav", "genre": "Punk"},
        {"path": Path("p2.wav"), "name": "p2.wav", "genre": "Punk"},
        {"path": Path("j1.wav"), "name": "j1.wav", "genre": "Jazz"},
        {"path": Path("j2.wav"), "name": "j2.wav", "genre": "Jazz"},
    ]
    genre_of = {t["name"]: t["genre"] for t in tracks}

    # same_genre=True: whole genre blocks chained together, each genre contiguous
    order = station._genre_order(tracks, {}, same_genre=True)
    assert set(order) == {"p1.wav", "p2.wav", "j1.wav", "j2.wav"}
    for genre in ("Punk", "Jazz"):
        seen = False
        done = False
        for name in order:
            if genre_of[name] == genre:
                if done:
                    raise AssertionError(f"{genre} block not contiguous: {order}")
                seen = True
            elif seen:
                done = True

    # same_genre=False: round-robin, no same genre back to back
    order2 = station._genre_order(tracks, {}, same_genre=False)
    genres2 = [genre_of[n] for n in order2]
    assert all(genres2[i] != genres2[i + 1] for i in range(len(genres2) - 1)), genres2


def test_load_genre_time_ignores_malformed_file():
    home = Path(tempfile.mkdtemp()) / "gthome2"
    home.mkdir()
    orig_home = station.Path.home
    station.Path.home = lambda: home
    try:
        (home / ".radio-genre-time.json").write_text("{not json")
        assert station.load_genre_time() == {}
        (home / ".radio-genre-time.json").write_text(json.dumps([1, 2, 3]))
        assert station.load_genre_time() == {}
    finally:
        station.Path.home = orig_home


# test runner moved to end of file (after all test function definitions)


def test_infer_genre_maps_known_artists():
    assert station.infer_genre("Bloodhound Gang") == "Hip Hop"
    assert station.infer_genre("Foo Fighters") == "Rock"
    assert station.infer_genre("MxPx") == "Punk"
    assert station.infer_genre("NOFX") == "Punk"
    assert station.infer_genre("The Offspring") == "Punk"
    assert station.infer_genre("Daft Punk") == "Electronic"
    assert station.infer_genre("Miles Davis") == "R&B"
    assert station.infer_genre("Johnny Cash") == "Country"
    assert station.infer_genre("Bob Marley & The Wailers") == "Reggae"
    assert station.infer_genre("Mozart") == "Classical"
    assert station.infer_genre("The Blues Brothers") == "Blues"
    assert station.infer_genre("Buena Vista Social Club") == "Latin"
    assert station.infer_genre("Totally Unknown Artist XYZ") == ""
    assert station.infer_genre("") == ""
    assert station.infer_genre(None) == ""


def test_filename_meta_parses_artist_title():
    from pathlib import Path
    assert station.filename_meta(Path("Foo Fighters - Everlong.mp3")) == {
        "artist": "Foo Fighters", "title": "Everlong"}
    assert station.filename_meta(Path("Rush - Limelight.mp3")) == {
        "artist": "Rush", "title": "Limelight"}
    assert station.filename_meta(Path("Miles Davis ~ So What.mp3")) == {
        "artist": "Miles Davis", "title": "So What"}
    assert station.filename_meta(Path(" - Johnny Cash - Folsom Prison Blues.mp3")) == {
        "artist": "Johnny Cash", "title": "Folsom Prison Blues"}
    # no separators → just a title, no artist
    assert station.filename_meta(Path("Bloodhoundgangtheroof.mp3")) == {
        "title": "Bloodhoundgangtheroof"}


def _monkeypatch(monkeypath, name, fake):
    orig = getattr(station, name)
    setattr(station, name, fake)
    monkeypath.append((name, orig))


def _restore(monkeypath):
    for name, orig in reversed(monkeypath):
        setattr(station, name, orig)


def test_lookup_track_musicbrainz_overrides_hints():
    # artist not in hint table → filename gives no genre; MusicBrainz supplies it
    calls = []

    def fake_search(artist, title):
        calls.append((artist, title))
        if (artist, title) == ("Some Unknown Artist", "Some Song"):
            return {"artist": "Some Unknown Artist", "title": "Some Song",
                    "album": "Some Album", "year": "2020", "genre": "Indie"}
        return None

    monkeypath = []
    _monkeypatch(monkeypath, "search_mb", fake_search)
    _monkeypatch(monkeypath, "llm_parse_filename", lambda fn: None)
    try:
        result = station.lookup_track(Path("Some Unknown Artist - Some Song.mp3"))
    finally:
        _restore(monkeypath)
    assert calls == [("Some Unknown Artist", "Some Song")]
    assert result["artist"] == "Some Unknown Artist"
    assert result["title"] == "Some Song"
    assert result["album"] == "Some Album"
    assert result["year"] == "2020"
    assert result["genre"] == "Indie"
    assert result["source"] == "musicbrainz"


def test_lookup_track_llm_fallback_parses_messy_name():
    # filename parser can't split it, MusicBrainz has nothing → local AI parses it
    def fake_search(artist, title):
        return None

    def fake_llm(filename):
        assert filename == "Bloodhoundgangtheroof.mp3"
        return {"artist": "Bloodhound Gang", "title": "The Roof"}

    monkeypath = []
    _monkeypatch(monkeypath, "search_mb", fake_search)
    _monkeypatch(monkeypath, "llm_parse_filename", fake_llm)
    try:
        result = station.lookup_track(Path("Bloodhoundgangtheroof.mp3"))
    finally:
        _restore(monkeypath)
    assert result["artist"] == "Bloodhound Gang"
    assert result["title"] == "The Roof"
    assert result["source"] == "llm"


def test_analyze_bounds_duration_to_beat_analyze_seconds():
    # analyze() must never load more than BEAT_ANALYZE_SECONDS of a file, so a
    # long "Full Album" track can't spike RAM past the OOM killer.
    captured = {}

    class _Beat:
        @staticmethod
        def beat_track(y, sr):
            return np.array([120.0]), np.array([0, 1, 2])

    fake = types.SimpleNamespace()
    fake.beat = _Beat()
    fake.frames_to_time = lambda beats, sr: np.array([0.0, 0.5, 1.0])

    def fake_load(path, sr=None, mono=True, offset=0.0, duration=None):
        captured["duration"] = duration
        captured["offset"] = offset
        return np.zeros(int(sr * (duration or 1))), sr

    fake.load = fake_load
    prev = sys.modules.get("librosa")
    sys.modules["librosa"] = fake
    try:
        station.analyze("/some/long/full-album.mp3")
    finally:
        if prev is None:
            sys.modules.pop("librosa", None)
        else:
            sys.modules["librosa"] = prev
    assert captured["duration"] == station.BEAT_ANALYZE_SECONDS
    assert captured["offset"] == 0.0
    assert captured["duration"] <= station.BEAT_ANALYZE_SECONDS


def _fake_urlopen_that_raises(req, timeout=None):
    raise URLError("ollama is not running")


def test_check_startup_deps_missing_ollama_is_fatal():
    # When ollama can't be reached, the DJ can't speak, so ollama must be a
    # fatal (GUI-blocking) dependency, not a warning.
    orig_urlopen = station.urllib.request.urlopen
    station.urllib.request.urlopen = _fake_urlopen_that_raises
    try:
        fatal, _warnings = station.check_startup_deps()
    finally:
        station.urllib.request.urlopen = orig_urlopen
    fatal_text = "\n".join(fatal)
    assert "ollama" in fatal_text.lower(), fatal_text


def test_check_startup_deps_returns_lists():
    fatal, warnings = station.check_startup_deps()
    assert isinstance(fatal, list)
    assert isinstance(warnings, list)


def test_check_startup_deps_all_present_has_no_fatal():
    # In this environment ollama, Piper, and sounddevice are all present, so
    # there must be no fatal deps blocking startup.
    fatal, _warnings = station.check_startup_deps()
    assert fatal == [], fatal


def test_check_startup_deps_ffmpeg_missing_is_warning_not_fatal():
    # ffmpeg is optional (streaming only), so its absence must be a warning,
    # never a reason to block the GUI.
    orig_which = shutil.which

    def fake_which(cmd):
        return None if cmd == "ffmpeg" else orig_which(cmd)

    import shutil as _shutil
    _shutil.which = fake_which
    try:
        fatal, warnings = station.check_startup_deps()
    finally:
        _shutil.which = orig_which
    assert fatal == [], fatal
    assert any("ffmpeg" in w for w in warnings), warnings


def test_streamer_counts_listeners_and_bytes_sent():
    # SimpleStreamer reports live listener and byte counts for /stats without
    # ffmpeg even running: only bytes actually handed to client queues count,
    # dropped ones never do.
    s = station.SimpleStreamer(port=8099, bitrate=64)
    assert s.listener_count == 0
    assert s.bytes_sent == 0
    with s._clients_lock:
        s._client_queues.append(object())
        s._client_queues.append(object())
    assert s.listener_count == 2
    with s._clients_lock:
        s._client_queues.pop()
    assert s.listener_count == 1
    with s._stats_lock:
        s._bytes_sent += 1234
    assert s.bytes_sent == 1234


def test_volume_control_sets_master_gain():
    # --volume / the GUI volume knob sets mixer.master_gain on every pump
    # iteration so the whole mix (local or streamed) plays quieter/louder.
    import sounddevice as sd
    orig_query, orig_stream, orig_sleep = sd.query_devices, sd.OutputStream, sd.sleep
    opened = []

    class _Stream:
        def __enter__(self):
            opened.append(True)
            return self

        def __exit__(self, *a):
            return False

    sd.query_devices = lambda: [{"name": "hw:0", "max_output_channels": 2}]
    sd.OutputStream = lambda *a, **k: _Stream()
    sd.sleep = lambda ms: None

    try:
        station.current_track = None
        SR = station.SR
        tr = {"path": Path("t.wav"), "name": "t.wav",
              "audio": np.zeros((int(0.3 * SR), 2), dtype=np.float32),
              "duration": 0.3, "tempo": 120.0, "beats": []}
        ev = {"event_type": "track", "path": tr["path"], "start": 0.0,
              "track": "t.wav", "audio": tr["audio"], "gain": 1.0,
              "duration": 0.3, "beats": []}
        events = [ev]
        captured = {}
        class _Sink:
            pass
        streamer = _Sink()
        streamer.write = lambda data: None
        station.play(events, None, None, streamer=streamer,
                     volume_control={"value": 0.5},
                     on_mixer=lambda m: captured.setdefault("mixer", m))
        assert captured["mixer"].master_gain == 0.5
    finally:
        sd.query_devices, sd.OutputStream, sd.sleep = (
            orig_query, orig_stream, orig_sleep)


def test_ban_list_filters_tracks():
    # A banned track name (from learning["banned"]) is kept out of every pass:
    # it never reaches the ordering / playback, the other tracks do.
    import tempfile
    fake_tracks = [
        {"name": "keep.mp3", "genre": "Rock"},
        {"name": "ban_me.mp3", "genre": "Rock"},
    ]
    seen = {}

    def fake_scan(mdir, write_tags=False):
        return list(fake_tracks)

    def fake_genre_order(tracks, *a, **k):
        seen["tracks"] = [t["name"] for t in tracks]
        return [t["name"] for t in tracks]

    origs = (station.scan, station._genre_order, station.load_learning,
             station.suggest_downloads, station.crate_report,
             station.write_crate_report, station.save_learning,
             station.load_genre_time, station.refresh_context, station.take_request,
             station.weather, station.news, station.voice)
    station.scan = fake_scan
    station._genre_order = fake_genre_order
    station.load_learning = lambda: {"banned": {"ban_me.mp3"}}
    station.suggest_downloads = lambda *a, **k: []
    station.crate_report = lambda *a, **k: ""
    station.write_crate_report = lambda *a, **k: None
    station.save_learning = lambda *a, **k: None
    station.load_genre_time = lambda *a, **k: {}
    station.refresh_context = lambda *a, **k: None
    station.take_request = lambda *a, **k: None
    station.weather = lambda *a, **k: None
    station.news = lambda *a, **k: []
    station.voice = lambda *a, **k: None
    try:
        with tempfile.TemporaryDirectory() as d:
            stop_event = threading.Event()
            stop_event.set()  # never enter the play loop
            station.run_station(d, "Bryce FM", "llama3.2", "Portland",
                                "http://example.com/rss", None,
                                stop_event=stop_event)
    finally:
        (station.scan, station._genre_order, station.load_learning,
         station.suggest_downloads, station.crate_report,
         station.write_crate_report, station.save_learning,
         station.load_genre_time, station.refresh_context, station.take_request,
         station.weather, station.news, station.voice) = origs
    assert "ban_me.mp3" not in seen["tracks"], seen
    assert "keep.mp3" in seen["tracks"], seen


if __name__ == "__main__":
    test_default_music_dir_picks_existing_folder()
    test_default_music_dir_falls_back_to_music()
    test_scan_recurses_into_subfolders()
    test_launch_gui_defaults_news_off()
    test_refresh_context_reads_news_callable_each_cycle()
    test_tracks_play_to_completion_no_overlap()
    test_free_done_sources_releases_decoded_audio()
    test_weather_codes_map()
    test_track_line_uses_metadata()
    test_llm_intro_fallback_contains_weather_and_news()
    test_build_events_station_ids_and_times()
    test_build_events_alternates_intro_and_sweeper()
    test_format_clock_inserts_news_weather_station_id()
    test_voice_event_new_kinds()
    test_show_error_reuses_qapplication()
    test_news_parses_rss()
    test_wake_event_path_skips_time_sleep()
    test_no_wake_event_uses_time_sleep()
    test_current_track_anchored_to_stream_open_not_play_call()
    test_play_headless_streaming_does_not_grab_soundcard()
    test_record_feedback_counts_plays_skips_and_skips_streak()
    test_genre_order_weights_by_learning()
    test_dj_chat_sends_library_context_to_ollama()
    test_library_summary_counts_genres_and_artists()
    test_suggest_downloads_asks_llm_for_recommendations()
    test_canned_suggestions_thin_present_genre_before_well_represented()
    test_canned_suggestions_still_fills_missing_genres()
    test_suggest_downloads_empty_library()
    test_crate_report_mentions_track_count()
    test_parse_hour_spec_single_and_range()
    test_parse_hour_spec_rejects_bad_hours()
    test_hour_matches()
    test_genre_time_persistence_round_trip()
    test_genre_order_prioritizes_rule_genre()
    test_genre_order_no_rule_gives_normal_ordering()
    test_genre_order_unknown_genre_falls_back()
    test_genre_order_same_genre_chains_blocks()
    test_load_genre_time_ignores_malformed_file()
    test_infer_genre_maps_known_artists()
    test_filename_meta_parses_artist_title()
    test_lookup_track_musicbrainz_overrides_hints()
    test_lookup_track_llm_fallback_parses_messy_name()
    test_analyze_bounds_duration_to_beat_analyze_seconds()
    test_check_startup_deps_missing_ollama_is_fatal()
    test_check_startup_deps_returns_lists()
    test_check_startup_deps_all_present_has_no_fatal()
    test_check_startup_deps_ffmpeg_missing_is_warning_not_fatal()
    test_streamer_counts_listeners_and_bytes_sent()
    test_volume_control_sets_master_gain()
    test_ban_list_filters_tracks()
    print("all station.py tests passed")
