#!/usr/bin/env python3
"""
Local AI radio station with a live DJ.

Scans a music folder, fetches the current weather (Open-Meteo, no API key)
and news headlines (RSS, no API key), then asks a local LLM (ollama) for a
short DJ intro before each track that mentions the weather, the news, and the
song coming up. Intros are voiced with Piper TTS and music crossfades through
sounddevice with talk-over ducking. Loops until stopped. Nothing leaves the machine.

Usage:
    python3 station.py [music_dir]           # run forever (defaults to ~/Music, then ~/Downloads)
    python3 station.py --demo                # synthetic demo tracks in ~/Music/radio-demo
    python3 station.py --city Austin --hours 2
    python3 station.py --station "Bryce FM" --news https://feeds.bbci.co.uk/news/rss.xml
    python3 station.py --list-devices
"""

import argparse
import datetime
import html
import os
import json
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mutagen
import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 44100
VOICE_GAIN = 0.9     # talk-over gain
DUCK = 0.5           # music gain while the DJ is speaking
CLICK = 0.01         # fade seconds at segment edges so nothing clicks
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".m4a", ".mp4", ".mp3"}
CACHE = ".radio_cache.json"
PIPER_MODEL = "/home/bryce/.local/share/piper/en_US-lessac-medium.onnx"
PIPER_CFG = PIPER_MODEL + ".json"
DEFAULT_STATION = "Bryce FM"
NORM_TARGET = 0.85   # peak level each song is normalized to
WEATHER_REFRESH = 900  # seconds between weather/news background refreshes
LOOKAHEAD = 6.0      # seconds before an event to load/voice it
DEFAULT_CITY = "Portland"
DEFAULT_NEWS = "http://feeds.bbci.co.uk/news/rss.xml"
CONFIG_PATH = Path.home() / ".radio-station.json"  # saved city + music folder

# Format clock (repeatable blueprint for one broadcast hour)
INTRO_EVERY = 2      # DJ intro every N tracks (alternates with sweepers)
SWEEPER_EVERY = 2    # short station drop every N tracks (alternates with intros)
WEATHER_AT = (15, 45)  # minutes past the hour to voice a weather check
NEWS_AT = (0, 30)      # minutes past the hour to read headlines
STATION_ID_AT = (0,)   # minutes past the hour to run a station ID break


def load_config():
    try:
        return json.loads(CONFIG_PATH.read_text())
    except Exception:
        return {}


def save_config(cfg):
    try:
        serializable = {k: (str(v) if isinstance(v, Path) else v)
                        for k, v in cfg.items()}
        CONFIG_PATH.write_text(json.dumps(serializable))
    except Exception as e:
        print(f"(could not save config: {e})", flush=True)


current_track = None  # now-playing track name, set by play() for the GUI

WEATHER_CODES = {
    0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain",
    67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    77: "snow grains", 80: "light rain showers", 81: "rain showers",
    82: "violent rain showers", 85: "light snow showers", 86: "snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}

# ---------------------------------------------------------------- audio utils


def to_stereo(audio):
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def load(path):
    audio, sr = sf.read(str(path), always_2d=True)
    audio = to_stereo(audio)
    if sr != SR:
        audio = librosa_resample(audio, sr)
    return np.ascontiguousarray(audio, dtype=np.float32)


def librosa_resample(audio, orig_sr):
    import librosa

    return librosa.resample(audio.T, orig_sr=orig_sr, target_sr=SR).T


def analyze(path):
    import librosa

    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    tempo, beats = librosa.beat.beat_track(y=audio, sr=SR)
    tempo = float(np.atleast_1d(tempo)[0])
    return tempo, librosa.frames_to_time(beats, sr=SR), len(audio) / SR


def fade_edges(audio):
    n = int(CLICK * SR)
    n = min(n, len(audio) // 2)
    if n <= 0:
        return audio
    ramp = np.linspace(0.0, 1.0, n)[:, None]
    audio = audio.copy()
    audio[:n] *= ramp
    audio[-n:] *= ramp[::-1]
    return audio


def normalize(audio, target=NORM_TARGET):
    peak = np.max(np.abs(audio)) + 1e-9
    return audio * (target / peak)


def reverb(audio, delay=0.06, decay=0.4):
    n = int(delay * SR)
    if n <= 0 or len(audio) < n:
        return audio
    out = audio.copy()
    for i in range(1, 5):
        tap = int(n * i)
        if tap >= len(audio):
            break
        out[tap:] += audio[:len(audio) - tap] * (decay ** i)
    peak = np.max(np.abs(out)) + 1e-9
    return out / peak * NORM_TARGET


def time_announcement(station):
    now = datetime.datetime.now()
    return f"It's {now.strftime('%I:%M %p')} on {station}, your local AI radio station."


# ---------------------------------------------------------------- library


def default_music_dir():
    for d in [Path.home() / "Music", Path.home() / "Downloads", Path.home()]:
        if d.is_dir() and any(p.suffix.lower() in AUDIO_EXTS for p in d.iterdir() if p.is_file()):
            return d
    return Path.home() / "Music"


def scan(music_dir):
    files = sorted(p for p in Path(music_dir).iterdir()
                   if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    cache_path = Path(music_dir) / CACHE
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    tracks = []
    for p in files:
        meta = cache.get(p.name)
        if meta is None:
            info = sf.info(str(p))  # header-only: duration without decoding
            meta = {"tempo": 0.0, "beats": [], "duration": float(info.duration)}
            meta.update(meta_for(p))
            cache[p.name] = meta
        else:
            meta.setdefault("beats", [])
            meta.setdefault("tempo", 0.0)
            meta.setdefault("duration", float(meta.get("duration") or 0))
        tracks.append({"path": p, "name": p.name, **meta})
    if cache:
        cache_path.write_text(json.dumps(cache, indent=1))
    return tracks


def _ensure_beats(track):
    """Compute a track's beats lazily, only when it is about to play.

    scan() deliberately does not run librosa up front (it OOMs on large
    libraries). Beats are filled in here, in place, the first time each track
    is loaded, so the cost is spread across the listening session and memory
    stays bounded to one analysis at a time. The list is mutated in place so
    the share reference build_events() captured keeps seeing the beats.
    """
    if track.get("beats"):
        return
    try:
        tempo, beats, duration = analyze(track["path"])
        track["tempo"] = float(tempo)
        track["duration"] = float(duration)
        beats_list = track.setdefault("beats", [])
        beats_list.clear()
        beats_list.extend(float(b) for b in beats)
        cache_path = Path(track["path"]).parent / CACHE
        try:
            cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        except Exception:
            cache = {}
        cache[track["name"]] = {
            "tempo": track["tempo"], "beats": list(track["beats"]),
            "duration": track["duration"],
            "artist": track.get("artist", ""), "title": track.get("title", ""),
            "album": track.get("album", ""), "year": track.get("year", ""),
            "genre": track.get("genre", ""),
        }
        cache_path.write_text(json.dumps(cache, indent=1))
    except Exception as ex:
        print(f"(beat analysis skipped for {track['name']}: {ex})", flush=True)
        track.setdefault("beats", [])


def meta_for(path):
    try:
        m = mutagen.File(str(path), easy=True)
        if m is None:
            return {}
        get = lambda k: (m.get(k) or [""])[0]
        return {
            "artist": get("artist"),
            "title": get("title"),
            "album": get("album"),
            "year": (get("date") or "")[:4],
            "genre": get("genre"),
        }
    except Exception:
        return {}


def _track_line(t):
    bits = [t["name"]]
    if t.get("artist"):
        bits.append(f"by {t['artist']}")
    if t.get("album"):
        bits.append(f"from {t['album']}")
    if t.get("year"):
        bits.append(f"({t['year']})")
    if t.get("genre"):
        bits.append(t["genre"])
    bits.append(f"{t['duration']:.0f}s, {t['tempo']:.0f} BPM")
    return " - ".join(bits)


# ---------------------------------------------------------------- weather / news


def geocode(city):
    params = urllib.parse.urlencode({"name": city, "count": 1, "language": "en"})
    with urllib.request.urlopen(
        f"https://geocoding-api.open-meteo.com/v1/search?{params}", timeout=20
    ) as r:
        data = json.loads(r.read())
    results = data.get("results") or []
    if not results:
        raise ValueError(f"could not geocode {city}")
    g = results[0]
    return g["latitude"], g["longitude"], g.get("country", ""), g.get("admin1", "")


def weather(city):
    lat, lon, country, state = geocode(city)
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}"
           "&current=temperature_2m,weathercode,relative_humidity_2m,wind_speed_10m"
           "&timezone=auto")
    with urllib.request.urlopen(url, timeout=20) as r:
        cur = json.loads(r.read())["current"]
    c = cur["temperature_2m"]
    f = c * 9 / 5 + 32
    desc = WEATHER_CODES.get(int(cur["weathercode"]), "unsettled")
    place = f"{state}, {country}" if state else country
    return (f"{f:.0f}°F, {desc}, "
            f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']:.0f} km/h ({place})")


def _headlines(root, limit):
    heads = []
    for item in root.findall(".//item"):
        title = item.findtext("title")
        if title:
            heads.append(html.unescape(title.strip()))
        if len(heads) >= limit:
            break
    return heads


def news(url, limit=5):
    with urllib.request.urlopen(url, timeout=20) as r:
        root = ET.parse(r).getroot()
    return _headlines(root, limit)


# ---------------------------------------------------------------- local AI


def llm_intro(track_line, ctx, station, model, news_enabled=True):
    """One short DJ paragraph: weather + optional news + next track; falls back canned."""
    now = datetime.datetime.now().strftime("%I:%M %p")
    weather_text = ctx.get("weather") or f"the weather in {DEFAULT_CITY}"
    headlines = ctx.get("headlines") or [] if news_enabled else []
    news_bit = ""
    if headlines:
        news_bit = f"In the news: {headlines[0]}."
        if len(headlines) > 1:
            news_bit += f" Also {headlines[1]}."
    prompt = (
        f"You are a casual, friendly radio DJ on {station}. It's {now}. "
        f"Write one or two short spoken sentences introducing the next song. "
        f"Weave in the current weather ({weather_text}) and this news ({news_bit}) "
        f"naturally, then mention the song coming up ({track_line}). "
        f"Sound like a DJ, not a newscast. No bullet points, no quotes.\n"
    )
    try:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/chat", data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            reply = json.loads(r.read())["message"]["content"]
        return reply.strip().strip('"')
    except Exception as e:
        print(f"(ollama unavailable: {e}; canned intro)", flush=True)
        return f"It's {now} on {station}. {weather_text}. {news_bit} Next up: {track_line}."


def voice(text, out_path):
    if shutil.which("piper") is None or not text:
        return None
    if not Path(PIPER_MODEL).exists() or not Path(PIPER_CFG).exists():
        return None
    try:
        subprocess.run(
            ["piper", "-m", PIPER_MODEL, "-c", PIPER_CFG, "-f", str(out_path)],
            input=text.encode(), check=True, capture_output=True,
        )
        return load(out_path)
    except Exception:
        return None


def _voice_event(event, track_line, ctx, station, model, voice_dir):
    if event["audio"] is not None:
        return
    kind = event["kind"]
    if kind == "intro":
        text = llm_intro(track_line, ctx, station, model,
                         event.get("news_enabled", True))
    elif kind == "station_id":
        text = f"You're listening to {station}, your local AI radio station."
    elif kind == "time":
        text = time_announcement(station)
    elif kind == "sweeper":
        text = f"You're listening to {station}, your local AI radio station."
    elif kind == "weather":
        w = ctx.get("weather") or "great"
        text = f"It's {w} right now on {station}."
    elif kind == "news":
        heads = ctx.get("headlines") or []
        if heads:
            text = f"Here's the news: {heads[0]}. You're listening to {station}."
        else:
            text = f"The latest news is coming up on {station}."
    else:
        text = time_announcement(station)
    out_path = voice_dir / f"voice-{id(event)}.wav"
    v = voice(text, out_path)
    if v is not None:
        event["audio"] = fade_edges(v)
    else:
        event["audio"] = np.zeros((int(0.5 * SR), 2), dtype=np.float32)


# ---------------------------------------------------------------- playback


class Mixer:
    """Callback mixer: overlays tracks + voice, each with its own gain curve."""

    def __init__(self, sr):
        self.sr = sr
        self.pos = 0
        self.sources = []
        self.master_gain = 1.0

    def add(self, event, start=0.0, gain=1.0, gain_fn=None):
        self.sources.append({
            "event": event, "start": start * self.sr, "gain": gain,
            "gain_fn": gain_fn, "done": False,
        })

    def callback(self, outdata, frames, t, status):
        outdata[:] = 0.0
        duck = DUCK if any(
            s["event"].get("is_voice") and s["event"]["audio"] is not None
            and 0 <= self.pos - s["start"] < len(s["event"]["audio"])
            for s in self.sources
        ) else 1.0
        for s in self.sources:
            audio = s["event"]["audio"]
            if audio is None:
                continue
            rel = self.pos - s["start"]
            if rel < 0:
                continue
            if rel >= len(audio):
                s["done"] = True
                continue
            n = min(frames, len(audio) - int(rel))
            seg = audio[int(rel):int(rel) + n]
            g = s["gain_fn"](rel / self.sr) if s["gain_fn"] else s["gain"]
            if not s["event"].get("is_voice"):
                g *= duck
            outdata[:n] += seg * g
        outdata *= self.master_gain
        np.tanh(outdata, out=outdata)
        self.pos += frames


def format_clock_events(from_t, to_t, station, ctx, news_enabled=True):
    """Voice events for format-clock boundaries in (from_t, to_t).

    Real radio runs to a clock: news at :00/:30, weather at :15/:45,
    station ID at :00. Returns events keyed by elapsed seconds since play start.
    """
    events = []
    mark = ((from_t // 900) + 1) * 900  # first 15-min mark after from_t
    while mark < to_t:
        minute = (mark // 60) % 60
        if minute in NEWS_AT and news_enabled:
            events.append({"event_type": "voice", "kind": "news", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        if minute in STATION_ID_AT:
            events.append({"event_type": "voice", "kind": "station_id", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        if minute in WEATHER_AT:
            events.append({"event_type": "voice", "kind": "weather", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        mark += 900
    return events


def build_events(tracks, order, ctx, station, model, voice_dir,
                 news_enabled=True):
    by_name = {t["name"]: t for t in tracks}
    events = []
    t = 0.0          # elapsed seconds since play start
    prev = None
    track_count = 0
    for i, name in enumerate(order):
        tr = by_name[name]
        # start the next track exactly when the previous one ends — no overlap,
        # nothing cut off early. Each track plays its full natural duration.
        start = 0.0 if prev is None else prev["start"] + prev["duration"]
        # format-clock breaks between previous track end and this track start
        for ev in format_clock_events(t, start, station, ctx, news_enabled):
            events.append(ev)
        # the track itself — every track plays at full gain to its natural end
        track_event = {"event_type": "track", "path": tr["path"], "start": start,
                       "track": name, "audio": None,
                       "gain": 1.0,
                       "duration": tr["duration"], "beats": tr["beats"]}
        events.append(track_event)
        # voice: alternate DJ intro and station sweeper
        track_count += 1
        if track_count % INTRO_EVERY == 1:
            kind = "intro"
        elif SWEEPER_EVERY > 0 and track_count % SWEEPER_EVERY == 0:
            kind = "sweeper"
        else:
            kind = "intro"
        voice_event = {"event_type": "voice", "kind": kind, "track": name,
                       "track_line": _track_line(tr), "start": start,
                       "gain": VOICE_GAIN, "is_voice": True, "audio": None}
        if kind == "intro":
            voice_event["news_enabled"] = news_enabled
        events.append(voice_event)
        t = start + tr["duration"]
        prev = {"start": start, "duration": tr["duration"], "beats": tr["beats"]}

    return events, t


def _output_device(override=None):
    if override is not None:
        return override
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_output_channels"] >= 2 and i == 0:
            return i
    for i, d in enumerate(devices):
        name = d["name"].lower()
        if d["max_output_channels"] >= 2 and ("hw:" in name or "alc" in name or "analog" in name):
            return i
    for i, d in enumerate(devices):
        name = d["name"].lower()
        if d["max_output_channels"] >= 2 and name in ("dmix", "default"):
            return i
    for i, d in enumerate(devices):
        if d["max_output_channels"] >= 2:
            return i
    return None


def _load_track(event):
    if event["audio"] is not None:
        return
    event["audio"] = normalize(load(event["path"]))
    _ensure_beats(event)


def _try_output_device(events, mixer, deadline, started, stop_event, dev,
                       skip_event=None, pause_event=None, volume_control=None):
    global current_track
    print(f"play(): opening audio stream on device {dev}…", flush=True)
    with sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                         device=dev, callback=mixer.callback):
        # Re-anchor the clock to the moment audio actually starts rendering.
        # `started` (from play()) is captured before the stream opens, so
        # elapsed would run ahead of the mixer's real render position and the
        # GUI would show the next track before the audio switches to it.
        started = time.time()
        print("play(): audio stream open, playing…", flush=True)
        last_track = None
        while True:
            try:
                if stop_event is not None and stop_event.is_set():
                    return True
                if skip_event is not None and skip_event.is_set():
                    return True  # skip to next track
                if deadline and time.time() >= deadline:
                    return True
                if all(s["done"] for s in mixer.sources):
                    return True
                if pause_event is not None and pause_event.is_set():
                    mixer.master_gain = 0.0
                else:
                    mixer.master_gain = volume_control["value"] if volume_control else 1.0
                elapsed = time.time() - started
                track = None
                for e in events:
                    if e["event_type"] != "track":
                        continue
                    start = e.get("start", 0.0)
                    dur = e.get("duration") or (len(e["audio"]) / SR if e["audio"] is not None else 0)
                    if start <= elapsed < start + dur:
                        track = e["track"]
                if track and track != last_track:
                    last_track = track
                    current_track = track
                    print(f"now playing: {track}", flush=True)
            except Exception as ex:
                print(f"play loop iteration error: {ex}", flush=True)
            sd.sleep(50)


def play(events, total_sec, stop_at, device=None, voice_dir=None, tracks=None,
         ctx=None, station=None, model=None, stop_event=None, skip_event=None,
         pause_event=None, volume_control=None):
    global current_track
    deadline = time.time() + total_sec if stop_at else None
    started = time.time()
    preferred = _output_device(device)
    print(f"play(): {len(events)} events, device={preferred}, opening stream…", flush=True)

    # clear skip so a previous stop() doesn't kill this play
    if skip_event is not None:
        skip_event.clear()

    current_track = events[0].get("track")
    # load/voice everything in the background preload thread instead of blocking
    # here — opening the audio stream must not wait on librosa/ollama/Piper.

    def make_mixer():
        mixer = Mixer(SR)
        for e in events:
            mixer.add(e, start=e.get("start", 0.0), gain=e.get("gain", 1.0),
                      gain_fn=e.get("gain_fn"))
        return mixer

    def preload():
        for e in events:
            if stop_event is not None and stop_event.is_set():
                return
            if skip_event is not None and skip_event.is_set():
                return
            elapsed = time.time() - started
            while elapsed < e.get("start", 0) - LOOKAHEAD:
                if stop_event is not None and stop_event.is_set():
                    return
                if skip_event is not None and skip_event.is_set():
                    return
                if stop_at and time.time() >= deadline:
                    return
                time.sleep(0.05)
                elapsed = time.time() - started
            try:
                if e.get("is_voice"):
                    _voice_event(e, e.get("track_line", ""), ctx, station, model, voice_dir)
                else:
                    _load_track(e)
            except Exception as ex:
                print(f"preload error on {e.get('track', e.get('kind', '?'))}: {ex}", flush=True)

    threading.Thread(target=preload, daemon=True).start()

    devices = sd.query_devices()
    candidates = []
    if preferred is not None:
        candidates.append(preferred)
    for i, d in enumerate(devices):
        if d["max_output_channels"] >= 2 and i != preferred:
            candidates.append(i)

    last_error = None
    for dev in candidates:
        mixer = make_mixer()
        try:
            _try_output_device(events, mixer, deadline, started, stop_event, dev,
                               skip_event, pause_event, volume_control)
            return
        except Exception as e:
            last_error = e
            print(f"play(): device {dev} failed: {e}", flush=True)
            continue
    if last_error:
        raise last_error
    print("play(): no audio device available", flush=True)


# ---------------------------------------------------------------- demo tracks


def synth_track(path, bpm, seconds, root=220.0):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    mix = np.zeros(n)
    spb = 60.0 / bpm
    beat = 0.0
    while beat < seconds:
        dt = np.clip(t - beat, 0, None)
        env = np.exp(-dt * 30) * (dt < 0.1)
        mix += 0.9 * np.sin(2 * np.pi * 55 * dt) * env
        hat = (t >= beat + spb / 2) & (t < beat + spb / 2 + 0.05)
        mix += 0.15 * np.exp(-np.clip(t - (beat + spb / 2), 0, None) * 200) * hat
        beat += spb
    for i, note in enumerate([root, root * 1.5, root * 4 / 3, root * 1.25]):
        bt = i * spb * 2
        if bt >= seconds:
            break
        seg = (t >= bt) & (t < bt + spb * 2)
        mix += 0.35 * np.sin(2 * np.pi * note * t) * seg
        for j, a in enumerate([note, note * 1.25, note * 1.5, note * 1.75]):
            at = bt + j * spb / 2
            mix += 0.25 * np.sin(2 * np.pi * a * (t - at)) * (
                (t >= at) & (t < at + spb / 2)
            )
    mix /= np.max(np.abs(mix)) + 1e-9
    sf.write(str(path), np.column_stack([mix, mix]), SR)


def demo(demo_dir):
    demo_dir = Path(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    plans = [
        (demo_dir / "demo-deep.wav", 124, 24, 110.0),
        (demo_dir / "demo-drive.wav", 128, 24, 146.83),
        (demo_dir / "demo-dusk.wav", 120, 24, 82.41),
    ]
    for p, bpm, secs, root in plans:
        if not p.exists():
            synth_track(p, bpm, secs, root)
            print(f"generated {p}")
    return demo_dir


# ---------------------------------------------------------------- context refresh


def refresh_context(city, news_url, ctx, wake_event=None, on_weather=None,
                    on_headlines=None, news_enabled=True):
    # news_enabled may be a callable (tk.BooleanVar.get) so toggling takes
    # effect live instead of being frozen at startup.
    get_news = news_enabled if callable(news_enabled) else lambda: news_enabled
    while True:
        try:
            c = city() if callable(city) else city
            ctx["weather"] = weather(c)
            print(f"(weather: {ctx['weather']})", flush=True)
            if on_weather:
                on_weather(ctx["weather"])
        except Exception as e:
            print(f"(weather unavailable: {e})", flush=True)
            ctx["weather"] = None
        if get_news():
            try:
                ctx["headlines"] = news(news_url)
                print(f"(news: {len(ctx['headlines'])} headlines)", flush=True)
                if on_headlines:
                    on_headlines(ctx["headlines"])
            except Exception as e:
                print(f"(news unavailable: {e})", flush=True)
                ctx["headlines"] = []
        else:
            ctx["headlines"] = []
        if wake_event is not None:
            wake_event.wait(WEATHER_REFRESH)
            wake_event.clear()
        else:
            time.sleep(WEATHER_REFRESH)


# ---------------------------------------------------------------- main


def run_station(music_dir, station, model, city, news_url, hours, device=None,
                stop_event=None, skip_event=None, pause_event=None,
                volume_control=None, on_started=None, wake_event=None,
                on_weather=None, on_headlines=None, next_track_holder=None,
                news_enabled=True):
    stop_at = time.time() + hours * 3600 if hours else None
    voice_dir = Path(tempfile.gettempdir()) / "radio-voice"
    voice_dir.mkdir(exist_ok=True)

    tracks = scan(music_dir)
    if not tracks:
        sys.exit(f"no audio files in {music_dir} (try: python3 station.py --demo)")

    order = [t["name"] for t in tracks]
    random.shuffle(order)
    ctx = {"weather": None, "headlines": []}
    # city may be a callable (tk.StringVar) so the GUI can change it live
    get_city = city if callable(city) else lambda: city
    # news_enabled may be a callable (tk.BooleanVar.get) so the checkbox toggles live
    get_news = news_enabled if callable(news_enabled) else lambda: news_enabled
    threading.Thread(target=refresh_context, args=(get_city, news_url, ctx, wake_event, on_weather,
                                                   on_headlines, get_news),
                     daemon=True).start()

    order_pos = 0
    while not (stop_event and stop_event.is_set()):
        remaining = order[order_pos:]
        if next_track_holder is not None:
            next_track_holder[0] = order[(order_pos + 1) % len(order)]
        events, _ = build_events(tracks, remaining, ctx, station, model, voice_dir,
                                 news_enabled=get_news())
        print(f"set ready — {len(remaining)} tracks — playing", flush=True)
        try:
            if on_started:
                on_started()
            play(events, None, stop_at, device, voice_dir, tracks, ctx, station, model,
                 stop_event, skip_event, pause_event, volume_control)
        except Exception as e:
            print(f"play error: {e}; retrying in 1s…", flush=True)
            time.sleep(1)
            continue
        if stop_at and time.time() >= stop_at:
            break
        if skip_event.is_set():
            order_pos = (order_pos + 1) % len(order)  # skip: advance 1 track, wrap at end
            skip_event.clear()
        else:
            random.shuffle(order)  # reshuffle each pass so repeats feel fresh
            order_pos = 0  # loop the playlist continuously like a radio station

    outro = voice(f"Thanks for listening to {station}.", voice_dir / "outro.wav")
    if outro is None:
        print(f"Thanks for listening to {station}.")
    print("station off air.")


# Radio-station palette
_BG = "#0f0f0f"       # near-black background
_PANEL = "#1a1a1a"    # slightly lighter panel
_ACCENT = "#00d4ff"   # neon cyan
_DJ_PINK = "#ff0066"  # neon pink for the DJ
_OK_GREEN = "#00ff88" # green for on-air
_WARN_RED = "#ff4444" # red for off-air / stop
_TEXT = "#e0e0e0"     # off-white text
_SUBTEXT = "#888888"  # dim secondary text


def launch_gui(music_dir, station, model, city, news_url, hours, device=None,
               news_enabled=False):
    """tkinter window: start/stop the station and show now playing."""
    import tkinter as tk
    from tkinter import ttk, filedialog

    print(f"launch_gui: starting, music_dir={music_dir}, station={station}", flush=True)
    # prefer saved city / music folder over CLI defaults
    saved = load_config()
    if saved.get("music_dir"):
        music_dir = saved["music_dir"]
    if saved.get("city"):
        city = saved["city"]
    if "news_enabled" in saved:
        news_enabled = bool(saved["news_enabled"])

    root = tk.Tk()
    root.title(f"{station} — AI Radio")
    root.resizable(False, False)
    root.configure(bg=_BG)

    stop_event = threading.Event()
    skip_event = threading.Event()
    pause_event = threading.Event()
    wake_event = threading.Event()      # set when the city changes → re-fetch weather now
    saved_volume = saved.get("volume", 0.8)
    volume_control = {"value": float(saved_volume)}
    state = {"playing": False}

    music_dir = [music_dir]
    next_track_holder = ["—"]  # updated by run_station each pass

    print(f"launch_gui: scanning {music_dir[0]}", flush=True)
    try:
        tracks = scan(music_dir[0])
    except Exception as e:
        print(f"launch_gui: scan failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        tracks = []
    print(f"launch_gui: scanned {len(tracks)} tracks", flush=True)
    track_lookup = {t["name"]: t for t in tracks}

    info_var = tk.StringVar(value=f"{len(tracks)} tracks loaded" if tracks else "no audio files found")

    # station name
    ttk.Label(root, text=station, font=("Helvetica", 24, "bold"),
              foreground=_ACCENT, background=_BG).pack(pady=(18, 2))
    ttk.Label(root, text="AI Radio Station", font=("Helvetica", 11),
              foreground=_SUBTEXT, background=_BG).pack(pady=(0, 10))

    # on-air indicator light
    air_dot = tk.Label(root, text="● OFF AIR", font=("Helvetica", 12, "bold"),
                       foreground=_WARN_RED, background=_BG)
    air_dot.pack(pady=(0, 14))

    # music folder
    folder_var = tk.StringVar(value=str(music_dir[0]))
    folder_entry = ttk.Entry(root, textvariable=folder_var, width=50)
    folder_entry.pack(pady=(0, 2))
    ttk.Label(root, text="music folder", font=("Helvetica", 8),
              foreground=_SUBTEXT, background=_BG).pack(pady=(0, 4))

    city_var = tk.StringVar(value=city)
    city_entry = ttk.Entry(root, textvariable=city_var, width=50)
    city_entry.pack(pady=(0, 2))
    ttk.Label(root, text="city (weather)", font=("Helvetica", 8),
              foreground=_SUBTEXT, background=_BG).pack(pady=(0, 2))
    weather_var = tk.StringVar(value="—")
    ttk.Label(root, textvariable=weather_var, font=("Helvetica", 10, "bold"),
              foreground=_TEXT, background=_BG).pack(pady=(0, 2))
    headlines_var = tk.StringVar(value="")
    ttk.Label(root, textvariable=headlines_var, font=("Helvetica", 9),
              foreground=_SUBTEXT, background=_BG, wraplength=460,
              justify="center").pack(pady=(0, 2))

    news_var = tk.BooleanVar(value=news_enabled)

    def air_color():
        # On-air dot: green when news is on, cyan when news is off, red when off.
        return _OK_GREEN if news_var.get() else _ACCENT

    def on_news_toggle():
        save_config({"city": city_var.get(), "music_dir": music_dir[0],
                     "volume": volume_control["value"],
                     "news_enabled": news_var.get()})
        # Reflect the news toggle live on the on-air indicator.
        if state["playing"]:
            air_dot.config(text="● ON AIR", foreground=air_color())

    ttk.Checkbutton(root, text="Play news headlines", variable=news_var,
                    command=on_news_toggle).pack(pady=(0, 8))

    def show_weather(w):
        root.after(0, lambda: weather_var.set(w))

    def show_headlines(hs):
        root.after(0, lambda: headlines_var.set(" | ".join(hs) if hs else ""))

    city_timer = {}

    def on_city_change(*_a):
        # persist the city right away so it's remembered across restarts
        save_config({"city": city_var.get(), "music_dir": music_dir[0]})
        # debounce only the weather re-fetch, not the save
        if "id" in city_timer:
            root.after_cancel(city_timer["id"])
        city_timer["id"] = root.after(600, lambda: wake_event.set())

    city_var.trace_add("write", on_city_change)

    def add_folder():
        chosen = filedialog.askdirectory(title="Choose music folder",
                                         initialdir=folder_var.get() or str(Path.home()))
        if not chosen:
            return
        music_dir[0] = chosen
        folder_var.set(chosen)
        try:
            new_tracks = scan(chosen)
        except Exception as e:
            track_var.set("—")
            info_var.set(f"could not scan: {e}")
            return
        nonlocal tracks, track_lookup
        tracks = new_tracks
        track_lookup = {t["name"]: t for t in tracks}
        info_var.set(f"{len(new_tracks)} tracks loaded" if new_tracks else "no audio files found")
        save_config({"city": city_var.get(), "music_dir": music_dir[0]})

    status_var = tk.StringVar(value="Off air")
    ttk.Label(root, textvariable=status_var, font=("Helvetica", 11, "bold"),
              foreground=_SUBTEXT, background=_BG).pack(pady=(0, 10))

    ttk.Label(root, text="Now playing:", font=("Helvetica", 10),
              foreground=_SUBTEXT, background=_BG).pack()
    track_var = tk.StringVar(value="—")
    ttk.Label(root, textvariable=track_var, font=("Helvetica", 16, "bold"),
              foreground=_ACCENT, background=_BG, wraplength=460,
              justify="center").pack()
    ttk.Label(root, textvariable=info_var, font=("Helvetica", 10),
              foreground=_TEXT, background=_BG).pack(pady=(0, 6))

    ttk.Label(root, text="Up next:", font=("Helvetica", 10),
              foreground=_SUBTEXT, background=_BG).pack()
    next_track_var = tk.StringVar(value="—")
    ttk.Label(root, textvariable=next_track_var, font=("Helvetica", 13),
              foreground=_ACCENT, background=_BG, wraplength=460,
              justify="center").pack(pady=(0, 12))

    ctl = tk.Frame(root, bg=_BG)
    ctl.pack(pady=(0, 8))

    def start():
        if state["playing"]:
            return
        try:
            print("GUI: start clicked", flush=True)
            state["playing"] = True
            stop_event.clear()
            skip_event.clear()
            pause_event.clear()
            status_var.set("Curating…")
            track_var.set("starting…")
            air_dot.config(text="● ON AIR", foreground=air_color())
            start_btn.config(state="disabled")
            stop_btn.config(state="normal")
            skip_btn.config(state="normal")
            pause_btn.config(state="normal")
            volume_scale.config(state="normal")
            print("GUI: launching station thread", flush=True)
            threading.Thread(target=_run, args=(music_dir[0], station, model, city_var.get, news_url, hours,
                                                device, stop_event, skip_event, pause_event,
                                                volume_control, wake_event, show_weather, show_headlines),
                             daemon=True).start()
        except Exception as e:
            print(f"GUI start error: {e}", flush=True)
            import traceback
            traceback.print_exc()

    def stop():
        if not state["playing"]:
            return
        stop_event.set()
        pause_event.clear()
        state["playing"] = False
        status_var.set("Off air")
        air_dot.config(text="● OFF AIR", foreground=_WARN_RED)
        track_var.set("—")
        info_var.set("")
        start_btn.config(state="normal")
        stop_btn.config(state="disabled")
        skip_btn.config(state="disabled")
        pause_btn.config(state="disabled", text="Pause")
        volume_scale.config(state="disabled")

    def skip():
        skip_event.set()

    def toggle_pause():
        if pause_event.is_set():
            pause_event.clear()
            pause_btn.config(text="Pause")
            status_var.set("On air")
            air_dot.config(text="● ON AIR", foreground=air_color())
        else:
            pause_event.set()
            pause_btn.config(text="Resume")
            status_var.set("Paused")
            air_dot.config(text="● PAUSED", foreground=_DJ_PINK)

    def on_volume(val):
        volume_control["value"] = float(val) / 100.0
        save_config({"city": city_var.get(), "music_dir": music_dir[0],
                     "volume": volume_control["value"]})

    def _style_btn(btn, fg, bg):
        btn.config(foreground=fg, background=bg,
                   activeforeground=fg, activebackground=bg,
                   highlightthickness=0, bd=0,
                   font=("Helvetica", 10, "bold"))

    pause_btn = tk.Button(ctl, text="⏸ Pause", command=toggle_pause,
                          foreground=_TEXT, background=_PANEL)
    _style_btn(pause_btn, _TEXT, _PANEL)
    pause_btn.pack(side=tk.LEFT, padx=4)

    ttk.Label(ctl, text="Vol", foreground=_SUBTEXT, background=_BG).pack(side=tk.LEFT, padx=(12, 2))
    volume_scale = ttk.Scale(ctl, from_=0, to=100, value=80,
                             orient=tk.HORIZONTAL, command=on_volume,
                             length=120)
    volume_scale.pack(side=tk.LEFT, padx=4)

    btns = tk.Frame(root, bg=_BG)
    btns.pack(pady=(0, 14))

    add_btn = tk.Button(btns, text="Add music folder", command=add_folder,
                        foreground=_TEXT, background=_PANEL)
    _style_btn(add_btn, _TEXT, _PANEL)
    add_btn.pack(side=tk.LEFT, padx=6)

    ttk.Label(root, text="Tip: type /home/bryce/Downloads in the folder box, then Add music folder",
              font=("Helvetica", 8), foreground=_SUBTEXT, background=_BG).pack(pady=(0, 6))

    start_btn = tk.Button(btns, text="Go on air", command=start,
                          foreground=_OK_GREEN, background=_PANEL)
    _style_btn(start_btn, _OK_GREEN, _PANEL)
    start_btn.pack(side=tk.LEFT, padx=6)
    stop_btn = tk.Button(btns, text="Off air", command=stop,
                         foreground=_WARN_RED, background=_PANEL, state="disabled")
    _style_btn(stop_btn, _WARN_RED, _PANEL)
    stop_btn.pack(side=tk.LEFT, padx=6)
    skip_btn2 = tk.Button(btns, text="Skip", command=skip,
                          foreground=_ACCENT, background=_PANEL, state="disabled")
    _style_btn(skip_btn2, _ACCENT, _PANEL)
    skip_btn2.pack(side=tk.LEFT, padx=6)

    # keep skip_btn / skip_btn2 in sync — use skip_btn2 as the active one
    skip_btn = skip_btn2

    def _run(mdir, stn, mdl, cty, nws, hrs, dev, ev, sk, pu, vc, wk, ow, oh):
        def on_playing():
            root.after(0, lambda: (status_var.set("On air"),
                                   air_dot.config(text="● ON AIR", foreground=air_color())))
        try:
            run_station(mdir, stn, mdl, cty, nws, hrs, dev, ev, sk, pu, vc,
                        on_started=on_playing, wake_event=wk, on_weather=ow,
                        on_headlines=oh, next_track_holder=next_track_holder,
                        news_enabled=news_var.get)
        except SystemExit:
            pass
        except Exception as e:
            print(f"station thread error: {type(e).__name__}: {e}", flush=True)
        finally:
            state["playing"] = False
            root.after(0, lambda: (status_var.set("Off air"),
                                   air_dot.config(text="● OFF AIR", foreground=_WARN_RED),
                                   track_var.set("—"),
                                   info_var.set(""),
                                   start_btn.config(state="normal"),
                                   stop_btn.config(state="disabled"),
                                   skip_btn.config(state="disabled"),
                                   pause_btn.config(state="disabled", text="Pause"),
                                   volume_scale.config(state="disabled")))

    def _info(t):
        parts = []
        if t.get("artist"):
            parts.append(t["artist"])
        if t.get("album"):
            parts.append(t["album"])
        if t.get("year"):
            parts.append(t["year"])
        if t.get("genre"):
            parts.append(t["genre"])
        return " • ".join(parts)

    def poll():
        if state["playing"] and current_track:
            t = track_lookup.get(current_track, {})
            track_var.set(current_track)
            info_var.set(_info(t) or "—")
            next_track_var.set(next_track_holder[0] or "—")
        else:
            track_var.set("—")
            info_var.set("")
            next_track_var.set("—")
        root.after(300, poll)

    poll()
    root.mainloop()


def show_error(title, message):
    """Show a tkinter error dialog — used when Terminal=false hides tracebacks."""
    import tkinter as tk
    from tkinter import messagebox

    root = tk._default_root
    created = False
    if root is None:
        root = tk.Tk()
        root.withdraw()
        created = True

    try:
        if created:
            messagebox.showerror(title, message)
        else:
            # A GUI is already running — use a Toplevel so we never create a
            # second Tk() instance, which can hard-crash the windowing system.
            dialog = tk.Toplevel(root)
            dialog.withdraw()
            messagebox.showerror(title, message, parent=dialog)
            dialog.destroy()
    finally:
        if created:
            root.destroy()


def main():
    ap = argparse.ArgumentParser(description="Local AI radio station with a live DJ")
    ap.add_argument("music_dir", nargs="?", default=None)
    ap.add_argument("--demo", action="store_true",
                    help="generate demo tracks in ~/Music/radio-demo and run the station")
    ap.add_argument("--gui", action="store_true",
                    help="open a window to start/stop the station")
    ap.add_argument("--station", default=DEFAULT_STATION, help="station name for voice IDs")
    ap.add_argument("--model", default="llama3.2", help="ollama model for DJ intros")
    ap.add_argument("--hours", type=float, default=0,
                    help="stop after this many hours (0 = run forever)")
    ap.add_argument("--city", default=DEFAULT_CITY, help="city for the weather forecast")
    ap.add_argument("--news", default=DEFAULT_NEWS, help="RSS feed for news headlines")
    ap.add_argument("--device", type=int, default=None,
                    help="audio output device number (see --list-devices)")
    ap.add_argument("--no-news", action="store_true",
                    help="skip news headlines voice events")
    ap.add_argument("--list-devices", action="store_true",
                    help="list audio output devices and exit")
    args = ap.parse_args()
    news_enabled = not args.no_news

    try:
        if args.list_devices:
            for i, d in enumerate(sd.query_devices()):
                if d["max_output_channels"] > 0:
                    print(f"{i}: {d['name']} ({d['max_output_channels']} ch)")
            return

        if args.demo:
            args.music_dir = demo(os.path.expanduser("~/Music/radio-demo"))

        if args.music_dir is None:
            args.music_dir = default_music_dir()

        music_dir = Path(args.music_dir)
        if not music_dir.is_dir():
            sys.exit(f"music dir not found: {music_dir}")

        if args.gui:
            launch_gui(music_dir, args.station, args.model, args.city, args.news,
                       args.hours, args.device, news_enabled=news_enabled)
            return

        print(f"Station {args.station} on air — {music_dir}")
        run_station(music_dir, args.station, args.model, args.city, args.news,
                    args.hours, args.device, news_enabled=news_enabled)
    except KeyboardInterrupt:
        print("station off air.")
    except Exception as e:
        show_error("Bryce FM — failed to start", f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
