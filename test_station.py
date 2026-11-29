#!/usr/bin/env python3
"""Assert-based self-checks for station.py — runs without network, audio, or ollama."""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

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

    class _BadResp:
        def __enter__(self):
            raise Exception("offline")

        def __exit__(self, *a):
            return False

    orig_urlopen = station.urllib.request.urlopen
    station.urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
        Exception("offline")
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
        Exception("offline")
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


def test_show_error_does_not_create_second_tk():
    # Module under test: station.show_error. Behaviour: with a Tk root already
    # running, show_error must reuse it (via Toplevel) and never create a second
    # tk.Tk() instance — a second Tk can hard-crash X11 on Linux, which is the
    # most likely cause of "everything just crashed" from the desktop launcher.
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.withdraw()
    shown = []
    orig_showerror = messagebox.showerror
    messagebox.showerror = lambda title, message, parent=None: shown.append((title, message, parent))
    try:
        first_root = tk._default_root
        station.show_error("title", "message")
        assert tk._default_root is first_root, "show_error replaced the Tk root"
        assert root.winfo_exists(), "show_error destroyed the Tk root"
        assert shown, "messagebox.showerror was not called"
    finally:
        messagebox.showerror = orig_showerror
        root.destroy()


if __name__ == "__main__":
    test_default_music_dir_picks_existing_folder()
    test_default_music_dir_falls_back_to_music()
    test_launch_gui_defaults_news_off()
    test_refresh_context_reads_news_callable_each_cycle()
    test_tracks_play_to_completion_no_overlap()
    test_weather_codes_map()
    test_track_line_uses_metadata()
    test_llm_intro_fallback_contains_weather_and_news()
    test_build_events_station_ids_and_times()
    test_build_events_alternates_intro_and_sweeper()
    test_format_clock_inserts_news_weather_station_id()
    test_voice_event_new_kinds()
    test_show_error_does_not_create_second_tk()
    test_news_parses_rss()
    test_wake_event_path_skips_time_sleep()
    test_no_wake_event_uses_time_sleep()
    test_current_track_anchored_to_stream_open_not_play_call()
    print("all station.py tests passed")
