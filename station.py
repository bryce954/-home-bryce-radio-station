#!/usr/bin/env python3
"""
Local AI radio station with a live DJ.

Scans a music folder, fetches the current weather (Open-Meteo, no API key)
and news headlines (RSS, no API key), then asks a local LLM (ollama) for a
short DJ intro before each track that mentions the weather, the news, and the
song coming up. Intros are voiced with Piper TTS. Loops until stopped.

By default audio plays to the local output device (speakers/headphones).
With --stream, the same mix is also encoded by ffmpeg and pushed to an
Icecast server so anyone on the internet can tune in. Everything — LLM,
TTS, weather, news — runs locally; nothing leaves the machine except the
audio stream you choose to broadcast.

Usage:
    python3 station.py [music_dir]           # play locally (defaults to ~/Music, then ~/Downloads)
    python3 station.py --demo                # synthetic demo tracks in ~/Music/radio-demo
    python3 station.py --stream              # also broadcast to Icecast (needs ffmpeg + icecast2)
    python3 station.py --city Austin --hours 2
    python3 station.py --station "Bryce FM" --news https://feeds.bbci.co.uk/news/rss.xml
    python3 station.py --list-devices
"""

import argparse
import datetime
import html
import json
import os
import queue
import random
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import nullcontext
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
# Piper TTS model + config bundled in this repo's piper/ folder.
_REPO_DIR = Path(__file__).resolve().parent
PIPER_MODEL = str(_REPO_DIR / "piper" / "en_US-lessac-medium.onnx")
PIPER_CFG = PIPER_MODEL + ".json"
DEFAULT_STATION = "Bryce FM"
NORM_TARGET = 0.85   # peak level each song is normalized to
WEATHER_REFRESH = 900  # seconds between weather/news background refreshes
LOOKAHEAD = 6.0      # seconds before an event to load/voice it
BEAT_ANALYZE_SECONDS = 120   # seconds of audio loaded for beat/tempo analysis;
                             # bounds RAM so a long "Full Album" track can't spike
                             # memory and trip the OOM killer.
DEFAULT_CITY = "Portland"
DEFAULT_NEWS = "http://feeds.bbci.co.uk/news/rss.xml"
CONFIG_PATH = Path.home() / ".radio-station.json"  # saved city + music folder
MB_CACHE_PATH = Path.home() / ".radio_mb_cache.json"  # MusicBrainz + ollama lookups, persists across runs

MB_SEARCH = (
    "https://musicbrainz.org/ws/2/recording/?query={query}&fmt=json&limit=5"
)
UA = "RadioStation/1.0 ( https://example.local )"
MB_RATE_LIMIT = 1.1  # seconds between MusicBrainz requests (~1 req/s)
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2"

_MB_CACHE = {}       # (artist, title) -> lookup dict or None
_LLM_CACHE = {}      # filename -> {"artist":..., "title":...} or None
_MB_LAST = 0.0       # last MusicBrainz request time, for rate limit
_MB_LOCK = threading.Lock()


def learning_path():
    return Path.home() / ".radio_learning.json"  # track feedback + genre prefs, survives restarts


def load_learning():
    try:
        data = json.loads(learning_path().read_text())
    except (OSError, json.JSONDecodeError):
        return {"tracks": {}, "genres": {}, "intro_memory": [], "artists": {}}
    if not isinstance(data, dict):
        return {"tracks": {}, "genres": {}, "intro_memory": [], "artists": {}}
    data.setdefault("tracks", {})
    data.setdefault("genres", {})
    data.setdefault("intro_memory", [])
    data.setdefault("artists", {})
    return data


def save_learning(learning):
    try:
        learning_path().write_text(json.dumps(learning, indent=1))
    except OSError as e:
        print(f"(could not save learning: {e})", flush=True)


def record_feedback(learning, name, genre, kind, artist=None):
    """kind: "played" or "skipped". Counts per track, per genre, and per artist,
    then persists; skip_streak counts consecutive skips and clears on any play."""
    genre = genre or "unknown"
    key = "plays" if kind == "played" else "skips"
    tr = learning.setdefault("tracks", {}).setdefault(name, {"plays": 0, "skips": 0, "genre": genre})
    tr["genre"] = genre
    tr[key] = tr.get(key, 0) + 1
    gp = learning.setdefault("genres", {}).setdefault(genre, {"plays": 0, "skips": 0})
    gp[key] = gp.get(key, 0) + 1
    artist = artist or "unknown artist"
    ap = learning.setdefault("artists", {}).setdefault(artist, {"plays": 0, "skips": 0})
    ap[key] = ap.get(key, 0) + 1
    if kind == "skipped":
        learning["skip_streak"] = int(learning.get("skip_streak", 0)) + 1
    else:
        learning["skip_streak"] = 0
    save_learning(learning)

# Format clock (repeatable blueprint for one broadcast hour)
INTRO_EVERY = 2      # DJ intro every N tracks (alternates with sweepers)
SWEEPER_EVERY = 2    # short station drop every N tracks (alternates with intros)
WEATHER_AT = (15, 45)  # minutes past the hour to voice a weather check
NEWS_AT = (0, 30)      # minutes past the hour to read headlines
STATION_ID_AT = (0,)   # minutes past the hour to run a station ID break

# Canned DJ intros used when ollama is offline — rotated so the fallback
# never repeats the same line twice in a row. Written to sound like a real
# person on the air, not a robot.
_CANNED_INTROS = [
    "It's {now} on {station}. {weather_text}. {news_bit} Coming up next, we've got {track_line}.",
    "{now} on {station}. {weather_text} out there. {news_bit} Up next is {track_line}.",
    "You're listening to {station}, it's {now}. {weather_text}. {news_bit} Here's {track_line} — stay with us.",
    "{station}, {now}. {weather_text}. {news_bit} Next up on the air: {track_line}.",
    "It's {now} and you're tuned to {station}. {weather_text}. {news_bit} We're playing {track_line} next.",
]
_canned_idx = 0


def load_config():
    try:
        return json.loads(CONFIG_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(cfg):
    try:
        serializable = {k: (str(v) if isinstance(v, Path) else v)
                        for k, v in cfg.items()}
        CONFIG_PATH.write_text(json.dumps(serializable))
    except OSError as e:
        print(f"(could not save config: {e})", flush=True)


def genre_time_path():
    return Path.home() / ".radio-genre-time.json"  # hour → genre rules, survives restarts


def load_genre_time():
    try:
        data = json.loads(genre_time_path().read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}


def save_genre_time(gt):
    try:
        genre_time_path().write_text(json.dumps(gt, indent=1))
    except OSError as e:
        print(f"(could not save genre-time: {e})", flush=True)


def _parse_hour_spec(spec):
    """Parse '20' or '8-10' into an inclusive (start, end) hour pair, 0-23."""
    spec = str(spec).strip()
    if not spec:
        raise ValueError("empty hour spec (use 0-23, or a range like 8-10)")
    if "-" in spec:
        parts = spec.split("-", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"invalid hour range {spec!r} (use 0-23, or a range like 8-10)")
        try:
            start = int(parts[0])
            end = int(parts[1])
        except ValueError:
            raise ValueError(
                f"invalid hour range {spec!r} (use 0-23, or a range like 8-10)")
    else:
        try:
            start = end = int(spec)
        except ValueError:
            raise ValueError(
                f"invalid hour {spec!r} (use 0-23, or a range like 8-10)")
    if not (0 <= start <= 23) or not (0 <= end <= 23) or start > end:
        raise ValueError(f"hour out of range 0-23: {spec!r}")
    return start, end


def _hour_matches(spec, hour):
    start, end = _parse_hour_spec(spec)
    return start <= hour <= end


current_track = None  # now-playing track name, set by play() for the GUI
pending_request = None  # listener's conversational request; consumed once per pass


def take_request():
    """Return the pending request and clear it (a request is one-shot per pass)."""
    global pending_request
    req = pending_request
    pending_request = None
    return req


def set_request(text):
    """Called by the GUI "Request" button; stored until the next pass consumes it."""
    global pending_request
    pending_request = (text or "").strip()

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

    # Load only a bounded window so a long "Full Album" track doesn't load the
    # whole file into RAM and spike memory past the OOM killer.
    audio, _ = librosa.load(str(path), sr=SR, mono=True,
                            offset=0.0, duration=BEAT_ANALYZE_SECONDS)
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


# ---------------------------------------------------------------- library


def default_music_dir():
    for d in [Path.home() / "Music", Path.home() / "Downloads", Path.home()]:
        if d.is_dir() and any(p.suffix.lower() in AUDIO_EXTS for p in d.iterdir() if p.is_file()):
            return d
    return Path.home() / "Music"


def scan(music_dir, write_tags=False):
    load_mb_cache()  # reused MusicBrainz + ollama lookups, persists across runs
    files = sorted(p for p in Path(music_dir).rglob("*")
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
            # backfill genre from the artist when a stale cache entry lacks it
            if not meta.get("genre") and meta.get("artist"):
                meta["genre"] = infer_genre(meta["artist"])
        tracks.append({"path": p, "name": p.name, **meta})
    if cache:
        cache_path.write_text(json.dumps(cache, indent=1))
    # Fix bad names + unknown genres from the filename via MusicBrainz / local AI
    # on a background thread so the station starts right away; tracks are updated
    # in place as each lookup finishes.
    threading.Thread(target=_refresh_metadata,
                     args=(tracks, music_dir, write_tags), daemon=True).start()
    return tracks


def _refresh_metadata(tracks, music_dir, write_tags=False):
    """Background MusicBrainz/ollama lookup for tracks missing genre/artist/title.

    Mutates each track dict in place as lookups finish, then rewrites the
    per-directory cache so re-scans are instant. Rate-limited to ~1 req/s so
    MusicBrainz isn't hammered."""
    cache_path = Path(music_dir) / CACHE
    try:
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        cache = {}
    dirty = False
    for t in tracks:
        if t.get("genre") and t.get("artist") and t.get("title"):
            continue
        try:
            result = lookup_track(t["path"])
        except (OSError, mutagen.MutagenError, json.JSONDecodeError) as ex:
            print(f"(metadata lookup skipped for {t['name']}: {ex})", flush=True)
            continue
        changed = False
        for k in ("artist", "title", "album", "year", "genre"):
            v = result.get(k, "") or ""
            if v and t.get(k) != v:
                t[k] = v
                changed = True
        if result.get("source") and result["source"] not in ("tags",):
            t["_meta_source"] = result["source"]
            changed = True
        cache[t["name"]] = {k: t.get(k, "") for k in
                            ("artist", "title", "album", "year", "genre", "tempo", "duration", "beats")}
        if changed:
            dirty = True
            if write_tags:
                write_meta(t["path"], {k: t.get(k) for k in
                                       ("artist", "title", "album", "year", "genre")})
    if dirty:
        try:
            cache_path.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    save_mb_cache()
    # Rewrite the saved crate report now that genres/names are known, so the
    # file reflects real genres instead of "unknown".
    try:
        learning = load_learning()
        suggestions = suggest_downloads(tracks, learning)
        write_crate_report(tracks, learning, suggestions=suggestions)
    except (OSError, json.JSONDecodeError):
        pass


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
        tempo, beats, _duration = analyze(track["path"])
        track["tempo"] = float(tempo)
        track.setdefault("duration", float(_duration))
        beats_list = track.setdefault("beats", [])
        beats_list.clear()
        beats_list.extend(float(b) for b in beats)
        cache_path = Path(track["path"]).parent / CACHE
        try:
            cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        except (OSError, json.JSONDecodeError):
            cache = {}
        cache[track.get("track") or track["name"]] = {
            "tempo": track["tempo"], "beats": list(track["beats"]),
            "duration": track["duration"],
            "artist": track.get("artist", ""), "title": track.get("title", ""),
            "album": track.get("album", ""), "year": track.get("year", ""),
            "genre": track.get("genre", ""),
        }
        cache_path.write_text(json.dumps(cache, indent=1))
    except (OSError, sf.LibsndfileError, ValueError) as ex:
        print(f"(beat analysis skipped for {track.get('track') or track['name']}: {ex})", flush=True)
        track.setdefault("beats", [])


_FILENAME_SUFFIXES = ["(Official Video)", "(Full Album)", "(Explicit)", "(4K Remaster)",
                      "(Official Audio)", "(Lyrics)", "(Live)", "(Remastered)",
                      "(HD)", "(HQ)"]

# Artist-name → genre hints, used to guess a genre when ID3 tags are missing.
# Matched case-insensitively as a substring of the artist name; first match wins.
# Nothing leaves the machine — these are just search keywords, not lookups.
_ARTIST_GENRE_HINTS = [
    # specific multi-word artist names first so they win over generic keywords
    (("daft punk", "aphex twin"), "Electronic"),
    (("bloodhound",), "Hip Hop"),
    (("foo fighters",), "Rock"),
    (("oasis", "rush", "beatles", "pink floyd", "black sabbath"), "Rock"),
    (("troye sivan",), "Pop"),
    (("miles davis", "john coltrane", "nina simone", "marvin gaye"), "R&B"),
    (("mxpx", "nofx", "offspring", "punk"), "Punk"),
    (("bob dylan",), "Folk"),
    (("johnny cash",), "Country"),
    (("bob marley",), "Reggae"),
    (("wu-tang", "tribe called quest"), "Hip Hop"),
    (("mozart", "beethoven"), "Classical"),
    (("blues brothers",), "Blues"),
    (("buena vista",), "Latin"),
]


def infer_genre(artist):
    """Guess a genre from the artist name when ID3 tags carry none.

    Returns a genre string, or "" when nothing matches. Kept intentionally small
    — it's a hint table of artist-name keywords, not an online lookup."""
    if not artist:
        return ""
    name = artist.lower()
    for keywords, genre in _ARTIST_GENRE_HINTS:
        if any(k in name for k in keywords):
            return genre
    return ""


def _mb_rate_limit():
    """MusicBrainz allows ~1 request per second; space them out."""
    global _MB_LAST
    now = time.time()
    wait = MB_RATE_LIMIT - (now - _MB_LAST)
    if wait > 0:
        time.sleep(wait)
    _MB_LAST = time.time()


def search_mb(artist, title):
    """Look up a track on MusicBrainz by artist + title.

    Returns {"artist", "title", "album", "year", "genre"} or None.
    Results are cached so re-scans don't hit the network. Everything runs
    locally except the MusicBrainz query (no key required, ~1 req/s).
    """
    key = (artist, title)
    with _MB_LOCK:
        if key in _MB_CACHE:
            return _MB_CACHE[key]
    for query in (
        f'artist:"{artist}" AND recording:"{title}"',
        f'recording:"{title}"',
        f'artist "{artist}" recording "{title}"',
    ):
        _mb_rate_limit()
        url = MB_SEARCH.format(query=urllib.parse.quote(query))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read())
        except (OSError, json.JSONDecodeError):
            continue
        for rec in data.get("recordings", []):
            credit = (rec.get("artist-credit") or [{}])[0]
            artist_name = (credit.get("artist") or {}).get("name") or credit.get("name")
            if not artist_name:
                continue
            if artist and artist.lower() not in artist_name.lower():
                continue
            releases = rec.get("releases") or []
            album = ""
            year = ""
            if releases:
                album = releases[0].get("title", "")
                date = releases[0].get("date", "")
                year = date[:4] if date else ""
            result = {
                "artist": artist_name.strip(),
                "title": rec.get("title", "").strip(),
                "album": album.strip(),
                "year": year,
                "genre": "",
            }
            with _MB_LOCK:
                _MB_CACHE[key] = result
            return result
    with _MB_LOCK:
        _MB_CACHE[key] = None
    return None


def llm_parse_filename(filename):
    """Ask the local ollama LLM to extract artist + title from a messy filename.

    Returns {"artist": ..., "title": ...} or None if ollama is unavailable.
    Everything runs locally — nothing leaves the machine.
    """
    if filename in _LLM_CACHE:
        return _LLM_CACHE[filename]
    prompt = (
        "Extract the music artist and song title from this filename. "
        "Ignore album names, years, video quality tags, live/remaster markers, "
        "and URLs. Return ONLY JSON: {\"artist\": \"...\", \"title\": \"...\"}. "
        "If unsure, give your best guess. If truly impossible, return empty strings.\n"
        'Examples: " - Rush ~ Time Stand Still ~ Time Machine [HD].mp3" -> '
        '{"artist": "Rush", "title": "Time Stand Still"}\n'
        '"Bloodhoundgangtheroof.mp3" -> {"artist": "Bloodhound Gang", "title": "The Roof"}\n'
        f'Filename: {filename}'
    )
    try:
        body = json.dumps({
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
        }).encode()
        req = urllib.request.Request(OLLAMA_URL, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            reply = json.loads(r.read())["message"]["content"]
        data = json.loads(reply)
        result = {
            "artist": (data.get("artist") or "").strip(),
            "title": (data.get("title") or "").strip(),
        }
        _LLM_CACHE[filename] = result
        return result
    except (OSError, json.JSONDecodeError):
        _LLM_CACHE[filename] = None
        return None


def load_mb_cache():
    """Persisted MusicBrainz + ollama lookups, loaded once at startup."""
    global _MB_CACHE, _LLM_CACHE
    try:
        data = json.loads(MB_CACHE_PATH.read_text())
        _MB_CACHE = {tuple(k.split("|||")): v for k, v in data.get("mb", {}).items()}
        _LLM_CACHE = {k: v for k, v in data.get("llm", {}).items()}
    except (OSError, json.JSONDecodeError):
        pass


def save_mb_cache():
    """Persist lookups to disk so re-scans don't re-hit the network."""
    try:
        data = {
            "mb": {f"{a}|||{t}": v for (a, t), v in _MB_CACHE.items()},
            "llm": _LLM_CACHE,
        }
        MB_CACHE_PATH.write_text(json.dumps(data))
    except OSError:
        pass


def lookup_track(path):
    """Best-effort artist/title/genre for one file.

    Order: ID3 tags -> filename parse -> MusicBrainz lookup -> local ollama LLM.
    Returns a dict possibly containing artist, title, album, year, genre, source.
    """
    tags = meta_for(path)
    artist = tags.get("artist", "") or ""
    title = tags.get("title", "") or ""
    source = "tags" if (artist or title) else ""

    if not (artist and title):
        fb = filename_meta(path)
        if fb.get("artist") or fb.get("title"):
            artist = fb.get("artist", "") or artist
            title = fb.get("title", "") or title
            source = "filename"
        # filename parse gave only one side (or nothing) → ask the local LLM
        if not (artist and title):
            parsed = llm_parse_filename(path.name)
            if parsed and parsed.get("artist") and parsed.get("title"):
                artist = parsed["artist"]
                title = parsed["title"]
                source = "llm"

    lookup = None
    if artist and title:
        lookup = search_mb(artist, title)

    if lookup:
        artist = lookup["artist"]
        title = lookup["title"]
        source = "musicbrainz"
        album = lookup.get("album", "") or ""
        year = lookup.get("year", "") or ""
        genre = lookup.get("genre", "") or tags.get("genre", "") or infer_genre(artist)
    else:
        album = tags.get("album", "") or ""
        year = tags.get("year", "") or ""
        genre = tags.get("genre", "") or infer_genre(artist)

    return {
        "artist": artist,
        "title": title,
        "album": album,
        "year": year,
        "genre": genre,
        "source": source,
    }


def filename_meta(path):
    """Parse artist and title from a filename when ID3 tags are missing.

    Handles "Artist - Title", "Artist ~ Title", "Title by Artist", and a
    leading " - ". Strips common suffixes like "(Official Video)".
    Returns a dict with artist and/or title when they can be guessed.
    """
    name = path.stem
    for suffix in _FILENAME_SUFFIXES:
        if suffix.lower() in name.lower():
            name = name.replace(suffix, "").strip()
    name = name.strip(" -_")

    artist = ""
    title = ""

    if " - " in name:
        parts = name.split(" - ", 1)
        artist = parts[0].strip()
        title = parts[1].strip()
    elif " ~ " in name:
        parts = name.split(" ~ ", 1)
        artist = parts[0].strip()
        title = parts[1].strip()
    elif " by " in name:
        parts = name.split(" by ", 1)
        title = parts[0].strip()
        artist = parts[1].strip()
    elif name.startswith("- "):
        title = name[2:].strip()
    else:
        title = name.strip()

    result = {}
    if artist:
        result["artist"] = artist
    if title:
        result["title"] = title
    return result


def meta_for(path):
    try:
        m = mutagen.File(str(path), easy=True)
        if m is not None:
            get = lambda k: (m.get(k) or [""])[0]
            tags = {
                "artist": get("artist"),
                "title": get("title"),
                "album": get("album"),
                "year": (get("date") or "")[:4],
                "genre": get("genre"),
            }
            # Untagged files: fall back to parsing the filename for artist/title.
            fb = filename_meta(path)
            if not tags.get("artist") and fb.get("artist"):
                tags["artist"] = fb["artist"]
            if not tags.get("title") and fb.get("title"):
                tags["title"] = fb["title"]
            # Guess genre from the artist name when tags carry none.
            if not tags.get("genre") and tags.get("artist"):
                tags["genre"] = infer_genre(tags["artist"])
            return tags
    except mutagen.MutagenError:
        pass
    # mutagen failed entirely — fall back to filename only, then guess genre.
    tags = filename_meta(path)
    if not tags.get("genre") and tags.get("artist"):
        tags["genre"] = infer_genre(tags["artist"])
    return tags


def write_meta(path, meta):
    """Write artist/title/album/year/genre back to a file's ID3 tags.

    Creates the tag block if the file is untagged. Only writes non-empty fields,
    so a lookup never clobbers an existing tag with a blank. Returns True on
    success, False otherwise (caller keeps using the cache/report instead).
    """
    try:
        m = mutagen.File(str(path), easy=True)
        if m is None:
            return False
        if meta.get("artist"):
            m["artist"] = meta["artist"]
        if meta.get("title"):
            m["title"] = meta["title"]
        if meta.get("album"):
            m["album"] = meta["album"]
        if meta.get("year"):
            m["date"] = meta["year"]
        if meta.get("genre"):
            m["genre"] = meta["genre"]
        m.save()
        return True
    except Exception as e:  # any failure -> False, never a crash on bad tags
        print(f"(could not write tags to {path.name}: {e})", flush=True)
        return False


# Spoken-word forms for year suffixes, so Piper TTS says "nineteen ninety-two"
# instead of "nineteen hundred and ninety-two" for a 4-digit year like 1992.
_YEAR_SUFFIX = {
    "00": "", "01": "oh one", "02": "oh two", "03": "oh three", "04": "oh four",
    "05": "oh five", "06": "oh six", "07": "oh seven", "08": "oh eight", "09": "oh nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen",
    "15": "fifteen", "16": "sixteen", "17": "seventeen", "18": "eighteen", "19": "nineteen",
    "20": "twenty", "21": "twenty-one", "22": "twenty-two", "23": "twenty-three",
    "24": "twenty-four", "25": "twenty-five", "26": "twenty-six", "27": "twenty-seven",
    "28": "twenty-eight", "29": "twenty-nine", "30": "thirty", "31": "thirty-one",
    "32": "thirty-two", "33": "thirty-three", "34": "thirty-four", "35": "thirty-five",
    "36": "thirty-six", "37": "thirty-seven", "38": "thirty-eight", "39": "thirty-nine",
    "40": "forty", "41": "forty-one", "42": "forty-two", "43": "forty-three",
    "44": "forty-four", "45": "forty-five", "46": "forty-six", "47": "forty-seven",
    "48": "forty-eight", "49": "forty-nine", "50": "fifty", "51": "fifty-one",
    "52": "fifty-two", "53": "fifty-three", "54": "fifty-four", "55": "fifty-five",
    "56": "fifty-six", "57": "fifty-seven", "58": "fifty-eight", "59": "fifty-nine",
    "60": "sixty", "61": "sixty-one", "62": "sixty-two", "63": "sixty-three",
    "64": "sixty-four", "65": "sixty-five", "66": "sixty-six", "67": "sixty-seven",
    "68": "sixty-eight", "69": "sixty-nine", "70": "seventy", "71": "seventy-one",
    "72": "seventy-two", "73": "seventy-three", "74": "seventy-four", "75": "seventy-five",
    "76": "seventy-six", "77": "seventy-seven", "78": "seventy-eight", "79": "seventy-nine",
    "80": "eighty", "81": "eighty-one", "82": "eighty-two", "83": "eighty-three",
    "84": "eighty-four", "85": "eighty-five", "86": "eighty-six", "87": "eighty-seven",
    "88": "eighty-eight", "89": "eighty-nine", "90": "ninety", "91": "ninety-one",
    "92": "ninety-two", "93": "ninety-three", "94": "ninety-four", "95": "ninety-five",
    "96": "ninety-six", "97": "ninety-seven", "98": "ninety-eight", "99": "ninety-nine",
}


def _year_spoken(text):
    """Convert 4-digit years (1900-2099) to spoken form so Piper TTS says
    'nineteen ninety-two' instead of 'nineteen hundred and ninety-two'."""
    import re

    def repl(m):
        y = m.group(0)
        prefix = {"19": "nineteen", "20": "twenty"}.get(y[:2])
        if not prefix:
            return y
        suffix = _YEAR_SUFFIX.get(y[2:], y[2:])
        return f"{prefix} {suffix}".strip() if suffix else prefix

    return re.sub(r"\b(19|20)\d{2}\b", repl, text)


def _track_line(t):
    bits = [t["name"]]
    if t.get("artist"):
        bits.append(f"by {t['artist']}")
    if t.get("album"):
        bits.append(f"from {t['album']}")
    if t.get("year"):
        bits.append(str(t["year"]))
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


def llm_intro(track_line, ctx, station, model, news_enabled=True, intro_memory=None,
              prev_track=None, on_ollama=None):
    """One short DJ paragraph: weather + optional news + next track; falls back canned.

    intro_memory: recent intro strings. The LLM is told not to repeat phrases or
    themes from them, so the DJ doesn't sound like a broken record.
    prev_track: the previous track's line; the DJ segues from it naturally.
    on_ollama: optional callback(ok) reporting whether the ollama call succeeded
    (used for the offline indicator dot). Runs on whichever thread calls this."""
    now = datetime.datetime.now().strftime("%I:%M %p")
    weather_text = ctx.get("weather") or f"the weather in {DEFAULT_CITY}"
    headlines = ctx.get("headlines") or [] if news_enabled else []
    news_bit = ""
    if headlines:
        news_bit = f"Headlines: {headlines[0]}."
        if len(headlines) > 1:
            news_bit += f" Also, {headlines[1]}."
    prev_bit = ""
    if prev_track:
        prev_bit = (f" The previous track was {prev_track}; segue smoothly from it. ")
    memory_bit = ""
    if intro_memory:
        mem = "; ".join(intro_memory)
        memory_bit = (f"\nAvoid repeating phrases or themes from these recent intros: {mem}. "
                      f"Come up with fresh wording.")
    prompt = (
        f"You are a warm, conversational radio DJ on {station}. It's {now}. "
        f"Say one or two short, spoken sentences to introduce the next song — sound like a real "
        f"person on the air, not a newscast or a robot. Use contractions and casual, friendly "
        f"phrasing (like 'coming up next' or 'you're gonna hear'). "
        f"Mention the weather ({weather_text}) and this news ({news_bit}) briefly and naturally, "
        f"then tee up the song coming up ({track_line}), weaving its album, year and genre in "
        f"naturally. Say the year in a natural spoken way — like 'from 1992', 'released in "
        f"1992', 'that '92 classic', or 'a 1992 release' — never read it as raw digits. "
        f"{prev_bit}{memory_bit} "
        f"Keep it punchy and energetic. No bullet points, no quotes, no emojis, no stage "
        f"directions.\n"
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
        with urllib.request.urlopen(req, timeout=15) as r:
            reply = json.loads(r.read())["message"]["content"]
        ctx["ollama_ok"] = True
        if on_ollama is not None:
            on_ollama(True)
        return reply.strip().strip('"')
    except (OSError, json.JSONDecodeError) as e:
        print(f"(ollama unavailable: {e}; canned intro)", flush=True)
        ctx["ollama_ok"] = False
        if on_ollama is not None:
            on_ollama(False)
        global _canned_idx
        template = _CANNED_INTROS[_canned_idx % len(_CANNED_INTROS)]
        _canned_idx += 1
        return template.format(now=now, station=station, weather_text=weather_text,
                               news_bit=news_bit, track_line=track_line)


def dj_chat(listener_text, station, model, tracks=None, learning=None):
    """Ask the local ollama LLM for a short DJ confirmation to a listener's
    message/request. Returns a short spoken-sounding reply, or a canned one
    when ollama is offline. Nothing leaves the machine."""
    now = datetime.datetime.now().strftime("%I:%M %p")
    tracks = tracks or []
    learning = learning or {}
    streak = int(learning.get("skip_streak", 0))
    streak_bit = f" The listener has skipped {streak} tracks in a row." if streak >= 3 else ""
    library_bit = ""
    if tracks:
        genres = {}
        artists = {}
        for t in tracks:
            g = t.get("genre") or "unknown"
            genres[g] = genres.get(g, 0) + 1
            a = t.get("artist") or "unknown artist"
            artists[a] = artists.get(a, 0) + 1
        top_g = max(genres, key=genres.get) if genres else "unknown"
        thin = sorted(artists, key=artists.get)[:2]
        library_bit = (
            f" Your library is {top_g}-heavy ({genres[top_g]} of {len(tracks)} tracks); "
            f"thin artists include {', '.join(thin)}."
        )
    prompt = (
        f"You are a warm, conversational radio DJ on {station}. It's {now}. "
        f"A listener just said: \"{listener_text}\".{library_bit}{streak_bit} "
        f"Chat back naturally like a real DJ on the air would — answer their "
        f"question, talk about the music, and sound like a person, not a robot. "
        f"If they asked what you can do, tell them honestly: play music, take "
        f"requests, give download recommendations, chat about the weather or news. "
        f"If they asked for a song or artist to hear next, confirm you'll play it. "
        f"If they ask for a recommendation or what music to download or add to the "
        f"crate, you MUST give them a concrete suggestion — name a specific genre, "
        f"artist, or style to get (e.g. 'Try some 90s punk rock' or 'Add some "
        f"classic blues'). Never ask them what they want; you are the one "
        f"recommending. Never reflect their question back at them. "
        f"If a year comes up, say it naturally (like 'from 1992' or 'that '92 "
        f"classic'), never as raw digits. "
        f"No bullet points, no quotes, no emojis, no stage directions, no "
        f"mentioning you're an AI.\n"
    )
    try:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            OLLAMA_URL, data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            reply = json.loads(r.read())["message"]["content"]
        return reply.strip().strip('"')
    except (OSError, json.JSONDecodeError) as e:
        print(f"(ollama unavailable for chat: {e}; canned reply)", flush=True)
        return f"You got it — I'll get that on the air next on {station}."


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
    except (subprocess.CalledProcessError, OSError, sf.LibsndfileError):
        return None


def _voice_event(event, track_line, ctx, station, model, voice_dir,
                 intro_memory=None, on_ollama=None):
    if event["audio"] is not None:
        return
    kind = event["kind"]
    if kind == "intro":
        text = llm_intro(track_line, ctx, station, model,
                         event.get("news_enabled", True),
                         intro_memory=intro_memory,
                         prev_track=event.get("prev_track"),
                         on_ollama=on_ollama)
    elif kind == "station_id" or kind == "sweeper":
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
        text = f"You're listening to {station}, your local AI radio station."
    event["intro_text"] = text if kind == "intro" else None
    out_path = voice_dir / f"voice-{id(event)}.wav"
    v = voice(_year_spoken(text), out_path)
    if v is not None:
        event["audio"] = fade_edges(v)
    else:
        event["audio"] = np.zeros((int(0.5 * SR), 2), dtype=np.float32)


# ---------------------------------------------------------------- playback


class Mixer:
    """Callback mixer: overlays tracks + voice, each with its own gain curve."""

    def __init__(self, sr, sink=None):
        self.sr = sr
        self.pos = 0
        self.sources = []
        self.master_gain = 1.0
        self.paused = False  # when True, silence both local output and the streamer
        self.peak_level = 0.0  # 0..1 peak of the mixed output, for a level meter
        self.sink = sink  # optional callable(bytes) -> None, fed the mixed output

    def set_sink(self, sink):
        # Swap the streamer sink on the fly without restarting the audio
        # stream. callback() reads self.sink on every invocation, so the new
        # sink takes effect on the next audio frame. Called from the GUI
        # thread when "Start stream"/"Stop stream" is clicked.
        self.sink = sink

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
        # Track peak level for a GUI level meter (before gain/silence so it
        # reflects the mix level, not the local volume knob).
        self.peak_level = float(np.abs(outdata).max()) if frames else 0.0
        if self.paused:
            # Paused: silence both local output and the streamer, and hold the
            # playback position so resuming picks up exactly where it left off.
            outdata[:] = 0.0
            if self.sink is not None:
                try:
                    self.sink(np.ascontiguousarray(outdata, dtype=np.float32).tobytes())
                except OSError:
                    pass
            return
        # Feed the streamer the full-level mix — the local volume knob must not
        # quiet the broadcast for listeners.
        if self.sink is not None:
            try:
                self.sink(np.ascontiguousarray(outdata, dtype=np.float32).tobytes())
            except OSError:
                pass
        # Apply local volume only to what comes out of the speakers.
        outdata *= self.master_gain
        np.tanh(outdata, out=outdata)
        self.pos += frames


class Streamer:
    """Encodes the local mix to MP3 and pushes it to an Icecast server.

    Receives raw float32 stereo PCM from the mixer callback, encodes to MP3
    via ffmpeg, and SOURCEs it to Icecast so anyone on the internet can tune
    in. Runs on its own thread; drops audio (never blocks) if the encode
    falls behind, so local playback never glitches.
    """

    def __init__(self, host="localhost", port=8000, mount="/station",
                 password="hackme", bitrate=128):
        self.host = host
        self.port = port
        self.mount = mount if mount.startswith("/") else f"/{mount}"
        self.password = password
        self.bitrate = bitrate
        self.proc = None
        self._q = queue.Queue(maxsize=16)
        self._thread = None
        self._stop = threading.Event()

    def start(self):
        cmd = [
            "ffmpeg",
            "-hide_banner", "-loglevel", "error",
            "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
            "-codec:a", "libmp3lame", "-ab", f"{self.bitrate}k",
            "-content_type", "audio/mpeg",
            "-method", "SOURCE",
            "-password", self.password,
            f"icecast://source:{self.password}@{self.host}:{self.port}{self.mount}",
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise RuntimeError(
                "ffmpeg is not installed. Install it (e.g. `sudo apt install ffmpeg`)"
                " and an Icecast server (e.g. `sudo apt install icecast2`), "
                "then start icecast2 before using --stream."
            )
        self._stop.clear()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()
        print(f"streaming to icecast {self.host}:{self.port}{self.mount} "
              f"(@{self.bitrate}kbps)", flush=True)

    def _drain(self):
        while not self._stop.is_set() or not self._q.empty():
            try:
                chunk = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            if self.proc is None or self.proc.stdin is None:
                continue
            try:
                self.proc.stdin.write(chunk)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                break

    def write(self, audio_bytes):
        try:
            self._q.put_nowait(audio_bytes)
        except queue.Full:
            pass  # drop rather than glitch local playback

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self.proc is not None and self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except OSError:
                self.proc.kill()


class SimpleStreamer:
    """Built-in HTTP streamer — serves the MP3 stream directly, no Icecast needed.

    Encodes the local mix to MP3 via ffmpeg and serves it over HTTP so anyone
    can tune in at http://<host>:<port>/. No separate server, no config file,
    no system service — just run `python3 station.py --stream`.
    """

    def __init__(self, port=8000, bitrate=128):
        # 128kbps default: clear for speech/radio; bump down if your
        # connection struggles to keep up.
        self.port = port
        self.bitrate = bitrate
        self._pcm_q = queue.Queue(maxsize=64)    # PCM input queue: mixer callback -> ffmpeg stdin
        # Per-client output queues: each HTTP handler gets its own bounded
        # queue so _drain() broadcasts the identical MP3 byte stream to every
        # listener. When a listener stalls (spotty WiFi), _drain() drops the
        # oldest chunk and keeps the newest — a stalled listener can't grow
        # RAM forever, and dropped MP3 frames are rare (only under backlog).
        self._client_queues = []
        self._client_max = 16  # MP3 chunks (~4 KB each) per listener queue
        self._clients_lock = threading.Lock()
        self._proc = None
        self._thread = None
        self._feed_thread = None
        self._httpd = None
        self._stop = threading.Event()
        # MP3 bytes actually handed to client queues (never counted for dropped
        # chunks) — /stats reports this so the broadcaster can see delivery.
        self._bytes_sent = 0
        self._stats_lock = threading.Lock()

    @property
    def listener_count(self):
        with self._clients_lock:
            return len(self._client_queues)

    @property
    def bytes_sent(self):
        with self._stats_lock:
            return self._bytes_sent

    def start(self):
        cmd = [
            "ffmpeg",
            "-hide_banner", "-loglevel", "error",
            "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
            "-codec:a", "libmp3lame", "-ab", f"{self.bitrate}k",
            "-f", "mp3", "-flush_packets", "1", "-",
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise RuntimeError(
                "ffmpeg is not installed. Install it (e.g. `sudo apt install ffmpeg`)"
                " then use --stream again."
            )
        self._stop.clear()
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()
        self._feed_thread = threading.Thread(target=self._feed, daemon=True)
        self._feed_thread.start()
        self._serve()
        print(f"streaming to http://0.0.0.0:{self.port}/ (@{self.bitrate}kbps) "
              f"— listeners tune to http://<this-computer>: {self.port}/", flush=True)

    def _drain(self):
        # Read MP3 from ffmpeg stdout and broadcast to every client queue.
        # We do NOT inject ICY metadata blocks into the MP3 stream: ffmpeg's
        # live HTTP MP3 decoder misparses them as MP3 frame headers ("Header
        # missing") and produces jumbled audio. Track titles are available
        # separately via /nowplaying instead.
        #
        # Use select + os.read instead of stdout.read(4096): the buffered
        # read blocks until 4096 bytes accumulate (~0.5s at 128kbps), during
        # which the output queues drain dry and HTTP clients hit gaps.
        # Non-blocking reads push whatever ffmpeg has produced so far, so
        # MP3 bytes flow to listeners continuously with no stall periods.
        #
        # Each client queue is unbounded, so put_nowait() never fails and
        # we never drop MP3 bytes. Dropped bytes split MP3 frames mid-stream
        # and players like VLC decode them as garbage (jumbled audio). Since
        # _drain() runs on a background thread (not the sounddevice callback),
        # broadcasting to all queues here does not affect local speaker output.
        fd = self._proc.stdout.fileno()
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
            except (OSError, ValueError):
                break
            if not ready:
                continue
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            with self._clients_lock:
                for q in self._client_queues:
                    try:
                        q.put_nowait(chunk)
                        # count bytes actually delivered (never dropped ones)
                        with self._stats_lock:
                            self._bytes_sent += len(chunk)
                    except queue.Full:
                        # listener is stalled — drop the oldest chunk so the
                        # queue can't grow without bound, then queue the fresh one
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass
                        q.put_nowait(chunk)

    def _serve(self):
        import http.server
        import socketserver

        stop = self._stop

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                if self.path in ("/", "/stream", "/station", "/stream.mp3"):
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Icecast-Streams", "1")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()  # send headers immediately; don't wait for audio
                    # Each client gets its own bounded queue so _drain() can drop
                    # old chunks when a listener stalls instead of growing RAM.
                    streamer = self.server.streamer
                    my_q = queue.Queue(maxsize=streamer._client_max)
                    with streamer._clients_lock:
                        streamer._client_queues.append(my_q)
                    try:
                        while not stop.is_set():
                            try:
                                chunk = my_q.get(timeout=0.5)
                            except queue.Empty:
                                continue
                            try:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with streamer._clients_lock:
                            try:
                                streamer._client_queues.remove(my_q)
                            except ValueError:
                                pass
                elif self.path in ("/nowplaying", "/current-track", "/title"):
                    # Separate text endpoint for the current track title.
                    # Keeping this off the MP3 audio stream avoids injecting
                    # ICY metadata blocks, which ffmpeg/VLC misparse as MP3
                    # frame headers and produce jumbled audio.
                    title = globals().get("current_track") or ""
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(title.encode("utf-8"))
                elif self.path == "/stats":
                    # JSON stats: listener count + bytes delivered so far.
                    streamer = self.server.streamer
                    stats = json.dumps({"listeners": streamer.listener_count,
                                        "bytes_sent": streamer.bytes_sent}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(stats)
                else:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"Not found")

            def log_message(self, fmt, *args):
                pass  # silence access logs

        class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = ThreadedHTTPServer(("0.0.0.0", self.port), Handler)
        self._httpd.streamer = self  # let handlers access streamer config (bitrate)
        http_thread = threading.Thread(target=self._httpd.serve_forever,
                                       daemon=True)
        http_thread.start()

    def write(self, audio_bytes):
        # Push PCM to a bounded queue (never blocks the sounddevice callback).
        # The _feed thread drains it to ffmpeg stdin, dropping on full so local
        # playback never glitches even if the streamer falls behind.
        try:
            self._pcm_q.put_nowait(audio_bytes)
        except queue.Full:
            pass  # drop rather than glitch local playback

    def _feed(self):
        # Read PCM from the queue and write to ffmpeg stdin on a background
        # thread so the mixer callback never blocks on a full pipe buffer.
        while not self._stop.is_set() or not self._pcm_q.empty():
            try:
                chunk = self._pcm_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._proc is None or self._proc.stdin is None:
                continue
            try:
                self._proc.stdin.write(chunk)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                break

    def stop(self):
        self._stop.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._feed_thread is not None:
            self._feed_thread.join(timeout=2)
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def stream_setup_instructions():
    """Print a short, copy-pasteable setup guide for internet streaming."""
    print("=== Internet radio setup (one time) ===", flush=True)
    print("1. Install deps:  sudo apt install ffmpeg icecast2", flush=True)
    print("2. Edit /etc/icecast2/icecast.xml:", flush=True)
    print("   - set <source-password> to your chosen password", flush=True)
    print("   - set <hostname> to your server's public name/IP", flush=True)
    print("3. Start icecast:  sudo systemctl start icecast2", flush=True)
    print("4. Open port 8000 on your firewall/router.", flush=True)
    print("5. Run:  python3 station.py --stream --stream-password <your-password>", flush=True)
    print("   Listeners tune to:  http://<your-host>:8000/station", flush=True)
    print("================================", flush=True)


def write_default_icecast_config(path="/etc/icecast2/icecast.xml",
                                 password="hackme", hostname="localhost"):
    """Write a minimal Icecast config so `python3 station.py --stream` just works.

    Only writes if the file doesn't already exist (never clobbers your config).
    Returns the path written, or None if it already existed.
    """
    p = Path(path)
    if p.exists():
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    config = f"""<icecast>
    <location>Earth</location>
    <admin>radio@localhost</admin>

    <limits>
        <clients>100</clients>
        <sources>2</sources>
        <queue-size>524288</queue-size>
        <client-timeout>30</client-timeout>
        <source-timeout>10</source-timeout>
        <burst-on-connect>1</burst-on-connect>
        <burst-size>65535</burst-size>
    </limits>

    <authentication>
        <source-password>{password}</source-password>
        <relay-password>{password}</relay-password>
        <admin-user>admin</admin-user>
        <admin-password>{password}</admin-password>
    </authentication>

    <hostname>{hostname}</hostname>
    <listen-socket>
        <port>8000</port>
        <bind-address>0.0.0.0</bind-address>
        <shoutcast-mount>/stream</shoutcast-mount>
    </listen-socket>

    <fileserve>1</fileserve>

    <paths>
        <basedir>/usr/share/icecast2</basedir>
        <logdir>/var/log/icecast2</logdir>
        <webroot>/usr/share/icecast2/web</webroot>
        <adminroot>/usr/share/icecast2/admin</adminroot>
        <alias source="/" destination="/status.xsl"/>
    </paths>

    <logging>
        <accesslog>access.log</accesslog>
        <errorlog>error.log</errorlog>
        <loglevel>3</loglevel>
        <logsize>10000</logsize>
    </logging>

    <security>
        <chroot>0</chroot>
    </security>
</icecast>
"""
    try:
        p.write_text(config)
        print(f"wrote default icecast config to {p}", flush=True)
        return p
    except PermissionError:
        print(f"(could not write {p} — run with sudo or write it yourself)", flush=True)
        return None


def format_clock_events(from_t, to_t, station, ctx, news_enabled=True):
    """Voice events for format-clock boundaries in (from_t, to_t).

    Real radio runs to a clock: news at :00/:30, weather at :15/:45,
    station ID at :00. Returns events keyed by elapsed seconds since play start.
    Weather fires independently of the news setting, so a listener with news
    off still gets weather checks at :15/:45.
    """
    events = []
    mark = ((from_t // 900) + 1) * 900  # first 15-min mark after from_t
    while mark < to_t:
        minute = (mark // 60) % 60
        if minute in NEWS_AT and news_enabled:
            events.append({"event_type": "voice", "kind": "news", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        if minute in WEATHER_AT:  # weather fires independently of news
            events.append({"event_type": "voice", "kind": "weather", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        if minute in STATION_ID_AT:
            events.append({"event_type": "voice", "kind": "station_id", "track": None,
                           "track_line": "", "start": float(mark), "gain": VOICE_GAIN,
                           "is_voice": True, "audio": None})
        mark += 900
    return events


def build_events(tracks, order, ctx, station, model, voice_dir,
                 news_enabled=True, intro_memory=None):
    by_name = {t["name"]: t for t in tracks}
    events = []
    t = 0.0          # elapsed seconds since play start
    prev = None
    prev_line = None  # track_line of the previous track, for intro segues
    for track_count, name in enumerate(order, 1):
        tr = by_name[name]
        # start the next track exactly when the previous one ends — no overlap,
        # nothing cut off early. Each track plays its full natural duration.
        start = 0.0 if prev is None else prev["start"] + prev["duration"]
        # the track itself — every track plays at full gain to its natural end
        track_event = {"event_type": "track", "path": tr["path"], "start": start,
                       "track": name, "audio": None,
                       "gain": 1.0,
                       "duration": tr["duration"], "beats": tr["beats"]}
        events.append(track_event)
        # voice: alternate DJ intro and station sweeper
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
            voice_event["intro_memory"] = intro_memory
            voice_event["prev_track"] = prev_line  # segue from the previous track
        events.append(voice_event)
        t = start + tr["duration"]
        prev = {"start": start, "duration": tr["duration"], "beats": tr["beats"]}
        prev_line = _track_line(tr)  # previous track for the next intro's segue

    # format-clock breaks across the whole pass (news :00/:30, weather :15/:45,
    # station ID :00). They overlay on the music through the mixer's ducking, so
    # nothing gets cut off. Generating them across the full timeline (instead of
    # between tracks where t == start always produced none) makes them actually fire.
    events.extend(format_clock_events(0.0, t, station, ctx, news_enabled))
    events.sort(key=lambda e: e.get("start", 0.0))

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


def check_startup_deps():
    """Validate runtime dependencies before the GUI opens.

    Returns (fatal, warnings):
      fatal   — missing deps that prevent the station from running at all;
                the GUI must not open (call show_error with these).
      warnings — missing optional deps; local playback still works but the
                stream won't (e.g. ffmpeg).
    """
    fatal = []
    warnings = []

    # ffmpeg — only needed to encode/broadcast the stream; local play works
    # without it, so it's a warning, not a blocker.
    if shutil.which("ffmpeg") is None:
        warnings.append("ffmpeg not found — install it to broadcast (e.g. `sudo apt install ffmpeg`); local playback still works")

    # ollama — the DJ can't speak without it.
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags",
                                     headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=3) as r:
            r.read(1)
    except OSError:
        fatal.append("ollama not reachable at http://localhost:11434 — start ollama so the DJ can speak")

    # Piper model + config — TTS won't work without them.
    if not Path(PIPER_MODEL).exists():
        fatal.append(f"Piper model missing: {PIPER_MODEL}")
    if not Path(PIPER_CFG).exists():
        fatal.append(f"Piper config missing: {PIPER_CFG}")

    # sounddevice output device — no audio output without one.
    try:
        devices = sd.query_devices()
        if not any(d.get("max_output_channels", 0) > 0 for d in devices):
            fatal.append("no sounddevice output device found")
    except sd.PortAudioError:
        fatal.append("sounddevice output device unavailable")

    return fatal, warnings


def _load_track(event):
    if event["audio"] is not None:
        return
    event["audio"] = normalize(load(event["path"]))
    _ensure_beats(event)


def _free_done_sources(mixer):
    """Release decoded audio for mixer sources that have finished playing.

    Keeps memory bounded to roughly one pass instead of letting every track's
    decoded audio accumulate for the whole session. Safe to call from the
    play() loop: once a source is ``done`` the mixer callback skips it, so
    dropping its audio cannot corrupt in-flight rendering.
    """
    for s in mixer.sources:
        if s["done"] and s["event"].get("audio") is not None:
            s["event"]["audio"] = None


def _try_output_device(events, mixer, deadline, started, stop_event, dev,
                       skip_event=None, pause_event=None, volume_control=None,
                       headless=False):
    """Run the mix loop until stop/skip/deadline/all-done.

    When `headless` is True (we're broadcasting), the local soundcard is never
    opened — the mixer callback is pumped manually at ~real time and feeds
    only the streamer sink — leaving the soundcard free for VLC (or anything
    else). Otherwise audio plays locally through `sd.OutputStream` as before.
    """
    global current_track
    if not headless:
        print(f"play(): opening audio stream on device {dev}…", flush=True)
    ctx = (sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                           device=dev, callback=mixer.callback)
           if not headless else nullcontext())
    with ctx:
        # Re-anchor the clock to the moment audio actually starts rendering.
        # `started` (from play()) is captured before the stream opens, so
        # elapsed would run ahead of the mixer's real render position and the
        # GUI would show the next track before the audio switches to it.
        started = time.time()
        if not headless:
            print("play(): audio stream open, playing…", flush=True)
        last_track = None
        if headless:
            # Drive the mixer callback ourselves so the streamer sink receives
            # a continuous mix at ~real time without a sounddevice stream.
            chunk = 1024  # frames per pump (~23 ms at 44.1 kHz)
            buf = np.zeros((chunk, 2), dtype="float32")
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
                _free_done_sources(mixer)
                if pause_event is not None and pause_event.is_set():
                    mixer.paused = True
                    mixer.master_gain = 0.0
                else:
                    mixer.paused = False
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
                if headless:
                    # Pump catch-up frames so mixer position tracks real time;
                    # each pump feeds self.sink (the streamer) full-level mix.
                    target = int((time.time() - started) * SR)
                    pumped = 0
                    while mixer.pos < target:
                        n = min(chunk, target - mixer.pos)
                        mixer.callback(buf[:n], n, None, None)
                        pumped += 1
                        if pumped > 5000:
                            raise RuntimeError(f"headless pump runaway: pos={mixer.pos} target={target} elapsed={time.time()-started:.2f}")
            except Exception as ex:  # noqa: BLE001 — any pump error must not kill the broadcast
                import traceback
                traceback.print_exc()
                print(f"play loop iteration error: {ex}", flush=True)
            sd.sleep(50 if not headless else 15)


def play(events, total_sec, stop_at, device=None, voice_dir=None, tracks=None,
         ctx=None, station=None, model=None, stop_event=None, skip_event=None,
         pause_event=None, volume_control=None, streamer=None, on_mixer=None,
         on_ollama=None):
    global current_track
    deadline = time.time() + total_sec if stop_at else None
    started = time.time()
    # Signalled when play()'s main loop has exited so the background preload
    # thread stops loading audio instead of keeping the whole events list (and
    # every track's decoded audio) alive across passes — that was the OOM.
    preload_done = threading.Event()
    preferred = _output_device(device)
    sink = streamer.write if streamer is not None else None
    print(f"play(): {len(events)} events, device={preferred}, "
          f"stream={'on' if streamer else 'off'}, opening stream…", flush=True)

    # clear skip so a previous stop() doesn't kill this play
    if skip_event is not None:
        skip_event.clear()

    current_track = events[0].get("track")
    # load/voice everything in the background preload thread instead of blocking
    # here — opening the audio stream must not wait on librosa/ollama/Piper.

    def make_mixer():
        mixer = Mixer(SR, sink=sink)
        for e in events:
            mixer.add(e, start=e.get("start", 0.0), gain=e.get("gain", 1.0),
                      gain_fn=e.get("gain_fn"))
        return mixer

    def preload():
        for e in events:
            if preload_done.is_set():
                return
            if stop_event is not None and stop_event.is_set():
                return
            if skip_event is not None and skip_event.is_set():
                return
            elapsed = time.time() - started
            while elapsed < e.get("start", 0) - LOOKAHEAD:
                if preload_done.is_set():
                    return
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
                    _voice_event(e, e.get("track_line", ""), ctx, station, model, voice_dir,
                                 on_ollama=on_ollama)
                else:
                    _load_track(e)
            except (OSError, mutagen.MutagenError, ValueError, subprocess.CalledProcessError,
                     sf.LibsndfileError) as ex:
                print(f"preload error on {e.get('track', e.get('kind', '?'))}: {ex}", flush=True)

    threading.Thread(target=preload, daemon=True).start()

    # Broadcasting (streamer wired): do not open the local soundcard — leave
    # it free for VLC (or anything else). The mixer loop pumps the mix into
    # the streamer sink at ~real time instead. Not streaming: local output
    # uses the soundcard exactly as before.
    if streamer is not None:
        mixer = make_mixer()
        if on_mixer is not None:
            on_mixer(mixer)
        try:
            _try_output_device(events, mixer, deadline, started, stop_event,
                               None, skip_event, pause_event, volume_control,
                               headless=True)
        finally:
            preload_done.set()
        return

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
        # Hand the mixer to the GUI (level meter, etc.) before opening the
        # device so peak_level is readable while playing, not just after.
        if on_mixer is not None:
            on_mixer(mixer)
        try:
            try:
                _try_output_device(events, mixer, deadline, started, stop_event, dev,
                                   skip_event, pause_event, volume_control)
            finally:
                preload_done.set()
            return
        except sd.PortAudioError as e:
            last_error = e
            print(f"play(): device {dev} failed: {e}", flush=True)
            continue
    preload_done.set()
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
            ctx["weather_ok"] = True
            print(f"(weather: {ctx['weather']})", flush=True)
            if on_weather:
                on_weather(ctx["weather"])
        except (OSError, ValueError) as e:
            print(f"(weather unavailable: {e})", flush=True)
            ctx["weather"] = None
            ctx["weather_ok"] = False
        if get_news():
            try:
                ctx["headlines"] = news(news_url)
                ctx["news_ok"] = True
                print(f"(news: {len(ctx['headlines'])} headlines)", flush=True)
                if on_headlines:
                    on_headlines(ctx["headlines"])
            except (OSError, ET.ParseError) as e:
                print(f"(news unavailable: {e})", flush=True)
                ctx["headlines"] = []
                ctx["news_ok"] = False
        else:
            # News is off — clear any stale headlines so no news voice events
            # can be built from a previously fetched feed.
            ctx["headlines"] = []
            ctx["news_ok"] = None  # news is disabled, not offline
        if wake_event is not None:
            wake_event.wait(WEATHER_REFRESH)
            wake_event.clear()
        else:
            time.sleep(WEATHER_REFRESH)


# ---------------------------------------------------------------- main


def _genre_order(tracks, learning=None, genre_time=None, now=None, request=None,
                 same_genre=False):
    """Order track names so well-liked genres and tracks (more plays than skips)
    play before ones that get skipped. Groups tracks by genre.

    With same_genre=False (default) it round-robins one track from each genre
    group so the same genre doesn't repeat back to back. With same_genre=True it
    chains every track of a genre together so the next song matches the previous
    one's genre until that genre block runs out, then moves on to the next genre.
    Learning is optional.

    When the current hour matches a genre-time rule (genre_time maps hour specs
    like "20" or "8-10" to genre names), that genre's tracks lead the pass;
    ties within the genre stay shuffled and learning weights still apply within
    it. Once that genre's tracks are exhausted, fall back to normal genre-aware
    round-robin. If the configured genre has no tracks in the library, fall back
    to normal ordering (the caller prints a note).

    A conversational request (artist or track name) moves matching tracks to the
    front of the pass so the listener hears what they asked for next. The request
    is consumed here: pass None to read it from the module-level pending request
    and clear it."""
    learning = learning or {}
    if request is None:
        request = take_request()
    by_genre = {}
    by_name = {}
    for t in tracks:
        by_genre.setdefault(t.get("genre") or "unknown", []).append(t)
        by_name[t["name"]] = t
    genres = learning.get("genres", {})
    track_l = learning.get("tracks", {})
    artists = learning.get("artists", {})

    def genre_score(g):
        gp = genres.get(g, {})
        return gp.get("plays", 0) - gp.get("skips", 0)

    def artist_score(a):
        ap = artists.get(a, {})
        return ap.get("plays", 0) - ap.get("skips", 0)

    def track_score(t):
        tr = track_l.get(t["name"], {})
        a = t.get("artist") or "unknown artist"
        # a track by a much-skipped artist sinks below tracks by fresher artists
        return (tr.get("plays", 0) - tr.get("skips", 0)) + artist_score(a)

    for names in by_genre.values():
        random.shuffle(names)
        names.sort(key=track_score, reverse=True)  # stable: ties keep shuffle order

    ordered_genres = sorted(by_genre, key=genre_score, reverse=True)

    # Time-of-day rule: when the current hour matches a configured rule, that
    # genre leads the pass first, then we fall back to normal ordering.
    target_genre = None
    if genre_time:
        hour = (now or datetime.datetime.now()).hour
        for spec, genre in genre_time.items():
            if _hour_matches(spec, hour):
                target_genre = genre
                break

    order = []
    if target_genre is not None:
        names = by_genre.pop(target_genre, None)
        if names:
            ordered_genres = [g for g in ordered_genres if g != target_genre]
            order.extend(n["name"] for n in names)
        else:
            # configured genre has no tracks in the library → normal ordering
            target_genre = None

    if same_genre:
        # Chain whole genre blocks together: every track of one genre plays
        # back to back, so the next song matches the previous one's genre,
        # then the next genre block starts.
        for g in ordered_genres:
            order.extend(n["name"] for n in by_genre[g])
    else:
        # Round-robin one track from each genre group so the same genre never
        # repeats back to back.
        while any(by_genre.values()):
            for g in ordered_genres:
                names = by_genre[g]
                if names:
                    order.append(names.pop(0)["name"])

    # Conversational request: move matching track(s)/artist(s) to the front so
    # the listener hears what they asked for next. Consumed once per pass.
    if request:
        req = request.lower()
        front, rest = [], []
        for name in order:
            tr = by_name[name]
            if req in name.lower() or req in (tr.get("artist") or "").lower():
                front.append(name)
            else:
                rest.append(name)
        order = front + rest
    return order


# Offline catalog of well-known albums, keyed by genre, used to suggest
# specific music to download when the crates are thin. Nothing leaves the
# machine — these are just search terms the user can look up wherever they buy music.
_DOWNLOAD_CATALOG = [
    {"artist": "Miles Davis", "album": "Kind of Blue", "genre": "Jazz", "year": 1959},
    {"artist": "John Coltrane", "album": "A Love Supreme", "genre": "Jazz", "year": 1965},
    {"artist": "The Beatles", "album": "Abbey Road", "genre": "Rock", "year": 1969},
    {"artist": "Pink Floyd", "album": "The Dark Side of the Moon", "genre": "Rock", "year": 1973},
    {"artist": "Nina Simone", "album": "I Put a Spell on You", "genre": "R&B", "year": 1965},
    {"artist": "Marvin Gaye", "album": "What's Going On", "genre": "R&B", "year": 1971},
    {"artist": "Daft Punk", "album": "Discovery", "genre": "Electronic", "year": 2001},
    {"artist": "Aphex Twin", "album": "Selected Ambient Works 85-92", "genre": "Electronic", "year": 1992},
    {"artist": "Bob Dylan", "album": "Highway 61 Revisited", "genre": "Folk", "year": 1965},
    {"artist": "Johnny Cash", "album": "At Folsom Prison", "genre": "Country", "year": 1968},
    {"artist": "Bob Marley & The Wailers", "album": "Legend", "genre": "Reggae", "year": 1984},
    {"artist": "Wu-Tang Clan", "album": "Enter the Wu-Tang (36 Chambers)", "genre": "Hip Hop", "year": 1993},
    {"artist": "A Tribe Called Quest", "album": "The Low End Theory", "genre": "Hip Hop", "year": 1991},
    {"artist": "Mozart", "album": "Requiem", "genre": "Classical", "year": 1791},
    {"artist": "Beethoven", "album": "Symphony No. 9", "genre": "Classical", "year": 1824},
    {"artist": "Black Sabbath", "album": "Paranoid", "genre": "Metal", "year": 1970},
    {"artist": "The Blues Brothers", "album": "Briefs and Fullness", "genre": "Blues", "year": 1980},
    {"artist": "Buena Vista Social Club", "album": "Buena Vista Social Club", "genre": "Latin", "year": 1997},
]


def library_summary(tracks):
    """What's in the crates: track count, genre + artist distribution, and the
    genres the library is missing or thin on (from the download catalog)."""
    n = len(tracks)
    genre_counts = {}
    artist_counts = {}
    for t in tracks:
        g = (t.get("genre") or "unknown").strip()
        genre_counts[g] = genre_counts.get(g, 0) + 1
        a = (t.get("artist") or "unknown artist").strip()
        artist_counts[a] = artist_counts.get(a, 0) + 1
    missing = [c["genre"] for c in _DOWNLOAD_CATALOG
               if genre_counts.get(c["genre"], 0) == 0]
    thin = [c["genre"] for c in _DOWNLOAD_CATALOG
            if 0 < genre_counts.get(c["genre"], 0) <= 1]
    return {
        "n": n,
        "genre_counts": genre_counts,
        "artist_counts": artist_counts,
        "missing": sorted(set(missing)),
        "thin": sorted(set(thin)),
    }


def _canned_suggestions(tracks, learning, limit=6):
    """Hardcoded fallback: expand genres already in the crates (thin ones
    first), then fill missing genres, then single-track artists. Used when
    ollama is unavailable so the station still offers download ideas."""
    summary = library_summary(tracks)
    n = summary["n"]
    if n == 0:
        return []
    catalog_genres = {c["genre"] for c in _DOWNLOAD_CATALOG}
    suggestions = []
    seen = set()
    present_genres = sorted(
        [g for g in summary["genre_counts"] if g in catalog_genres],
        key=lambda g: summary["genre_counts"][g],
    )
    for genre in present_genres:
        if genre in seen:
            continue
        seen.add(genre)
        picks = [c for c in _DOWNLOAD_CATALOG if c["genre"] == genre]
        if not picks:
            continue
        c = picks[0]
        count = summary["genre_counts"][genre]
        if count == 1:
            reason = f"only 1 {genre} track — add more like it"
        else:
            reason = f"you play {count} {genre} tracks — add more"
        suggestions.append({
            "artist": c["artist"],
            "album": c["album"],
            "genre": genre,
            "year": c["year"],
            "reason": reason,
        })
        if len(suggestions) >= limit:
            return suggestions
    for genre in summary["missing"]:
        if genre in seen:
            continue
        seen.add(genre)
        picks = [c for c in _DOWNLOAD_CATALOG if c["genre"] == genre]
        if not picks:
            continue
        c = picks[0]
        suggestions.append({
            "artist": c["artist"],
            "album": c["album"],
            "genre": genre,
            "year": c["year"],
            "reason": f"no {genre} in the crates",
        })
        if len(suggestions) >= limit:
            return suggestions
    if len(suggestions) < limit:
        for artist, count in sorted(summary["artist_counts"].items(), key=lambda kv: kv[1]):
            if artist == "unknown artist" or count > 1:
                continue
            if artist in seen:
                continue
            seen.add(artist)
            suggestions.append({
                "artist": artist,
                "album": "more from this artist",
                "genre": "—",
                "year": None,
                "reason": f"only 1 track by {artist}",
            })
            if len(suggestions) >= limit:
                break
    return suggestions[:limit]


def suggest_downloads(tracks, learning, limit=6):
    """Ask the local LLM what music to download next, based on the library
    profile (genres, artists, play/skip history from ~/.radio_learning.json).
    Returns a list of {artist, album, genre, year, reason} dicts, never more
    than `limit`. Falls back to canned suggestions when ollama is unavailable."""
    summary = library_summary(tracks)
    n = summary["n"]
    if n == 0:
        return []
    prompt = (
        "You are a radio station manager choosing what music to download next. "
        "Here is the current library profile:\n"
        f"- {n} tracks total\n"
        f"- Genres and counts: {summary['genre_counts']}\n"
        f"- Artists and counts: {summary['artist_counts']}\n"
        f"- Play/skip feedback per genre: {learning.get('genres', {})}\n"
        f"- Play/skip feedback per artist: {learning.get('artists', {})}\n"
        f"- Genres missing entirely: {summary['missing']}\n"
        f"- Thin genres (1 track): {summary['thin']}\n"
        f"Recommend up to {limit} specific albums or artists to download. "
        "Priority: first fill genres missing entirely, then thin genres (1 track), "
        "then genres the listener skips most. Do NOT suggest genres that already "
        "dominate the library. Name concrete genres/artists/styles (e.g. 'Add some "
        "90s punk rock', 'Try more classic blues'). "
        "Return ONLY JSON: "
        '[{"artist": "...", "album": "...", "genre": "...", "year": ..., "reason": "..."}].\n'
        "Year is the release year (or null if unknown). Keep reasons short — "
        "one sentence, no bullet points.\n"
    )
    try:
        body = json.dumps({
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
        }).encode()
        req = urllib.request.Request(OLLAMA_URL, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            reply = json.loads(r.read())["message"]["content"]
        data = json.loads(reply)
        if not isinstance(data, list):
            return _canned_suggestions(tracks, learning, limit)
        out = []
        for item in data[:limit]:
            out.append({
                "artist": str(item.get("artist", "") or "").strip(),
                "album": str(item.get("album", "") or "").strip(),
                "genre": str(item.get("genre", "") or "").strip(),
                "year": item.get("year"),
                "reason": str(item.get("reason", "") or "").strip(),
            })
        good = [s for s in out if s["artist"] or s["album"]]
        return good[:limit] if good else _canned_suggestions(tracks, learning, limit)
    except (OSError, json.JSONDecodeError) as e:
        print(f"(ollama unavailable for download suggestions: {e}; canned suggestions)", flush=True)
        return _canned_suggestions(tracks, learning, limit)


def crate_report(tracks, learning, suggestions=None):
    """Human-readable inventory of the crates plus download suggestions.
    Printed at startup (CLI) and shown in the GUI. `suggestions` is computed
    once by the caller so the AI isn't asked twice (once for the console, once
    for the browser window)."""
    summary = library_summary(tracks)
    n = summary["n"]
    lines = [f"Crate report — {n} track{'s' if n != 1 else ''}"]
    if n:
        top = sorted(summary["genre_counts"].items(), key=lambda kv: -kv[1])[:4]
        lines.append("Genres: " + ", ".join(f"{g} ({c})" for g, c in top))
        streak = int(learning.get("skip_streak", 0))
        if streak:
            lines.append(f"Skips in a row: {streak}")
    if suggestions is None:
        suggestions = suggest_downloads(tracks, learning)
    if suggestions:
        lines.append("Suggested to download:")
        for s in suggestions:
            year = f" ({s['year']})" if s["year"] else ""
            lines.append(f"  • {s['artist']} — {s['album']}{year} [{s['genre']}] ({s['reason']})")
    else:
        lines.append("Library looks well rounded — no suggestions.")
    return "\n".join(lines)


def write_crate_report(tracks, learning, path=None, suggestions=None):
    """Write the crate report + download suggestions to a file so they can be
    copied and pasted from there instead of hunting through terminal output."""
    path = path or Path.home() / ".radio_crate_report.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # best effort; write_text will surface a clearer error if it still fails
    try:
        path.write_text(crate_report(tracks, learning, suggestions=suggestions) + "\n")
    except OSError as e:
        print(f"(could not write crate report to {path}: {e})", flush=True)
    return path


def run_station(music_dir, station, model, city, news_url, hours, device=None,
                stop_event=None, skip_event=None, pause_event=None,
                volume_control=None, on_started=None, wake_event=None,
                on_weather=None, on_headlines=None, next_track_holder=None,
                on_mixer=None, news_enabled=True, stream=False,
                stream_host="localhost", stream_port=8000,
                stream_mount="/station", stream_password="hackme",
                stream_bitrate=128, icecast=False, external_streamer=None,
                on_prompt=None, genre_time=None, write_tags=False,
                same_genre=False, after_tracks=0, on_ollama=None):
    stop_at = time.time() + hours * 3600 if hours else None
    voice_dir = Path(tempfile.gettempdir()) / "radio-voice"
    voice_dir.mkdir(exist_ok=True)

    tracks = scan(music_dir, write_tags=write_tags)
    if not tracks:
        sys.exit(f"no audio files in {music_dir} (try: python3 station.py --demo)")
    track_lookup = {t["name"]: t for t in tracks}
    learning = load_learning()
    # "Never play again" ban list: banned track names are kept out of every pass.
    banned = set(learning.get("banned", []))
    if banned:
        tracks = [t for t in tracks if t["name"] not in banned]
        track_lookup = {t["name"]: t for t in tracks}
        print(f"(banned {len(banned)} track(s) from playback)", flush=True)
    # intro_memory: recent DJ intro texts used to avoid repeating phrases/themes
    intro_memory = list(learning.get("intro_memory", []))
    INTRO_MEMORY_LEN = 8  # keep the last 8 intros in rotation memory
    genre_time = load_genre_time() if genre_time is None else dict(genre_time)
    now = datetime.datetime.now()
    tracks_played = 0  # counts tracks played across passes (for --after-tracks)
    target_genre = None
    if genre_time:
        for spec, genre in genre_time.items():
            if _hour_matches(spec, now.hour):
                target_genre = genre
                break
    if target_genre and not any(t.get("genre") == target_genre for t in tracks):
        print(f"(genre-time rule {now.hour}:{target_genre} — no {target_genre} "
              f"tracks in library; normal ordering)", flush=True)
    order = _genre_order(tracks, learning, genre_time=genre_time, now=now,
                         same_genre=same_genre)
    ctx = {"weather": None, "headlines": [], "weather_ok": None, "news_ok": None,
           "ollama_ok": None}
    # Crate report + download suggestions are heavy (ollama call). Compute them
    # in the background so the station starts playing immediately instead of
    # blocking startup on the LLM.
    def _crate_report_bg():
        try:
            suggs = suggest_downloads(tracks, learning)
            report = crate_report(tracks, learning, suggestions=suggs)
            print(report, flush=True)
            report_path = write_crate_report(tracks, learning, suggestions=suggs)
            print(f"Crate report saved to {report_path} (you can copy the suggestions from there)",
                  flush=True)
        except (OSError, json.JSONDecodeError) as e:
            print(f"(crate report failed: {e})", flush=True)

    threading.Thread(target=_crate_report_bg, daemon=True).start()

    # city may be a callable (tk.StringVar) so the GUI can change it live
    get_city = city if callable(city) else lambda: city
    # news_enabled may be a callable (tk.BooleanVar.get) so the checkbox toggles live
    get_news = news_enabled if callable(news_enabled) else lambda: news_enabled
    threading.Thread(target=refresh_context, args=(get_city, news_url, ctx, wake_event, on_weather,
                                                   on_headlines, get_news),
                     daemon=True).start()

    # The GUI owns the streamer lifecycle (one "Start stream" button). Use it if
    # provided; otherwise (CLI mode) create one when --stream is given.
    streamer = external_streamer
    if streamer is None and stream:
        if icecast:
            # Icecast mode: needs a separate icecast2 server + config.
            streamer = Streamer(host=stream_host, port=stream_port,
                                mount=stream_mount, password=stream_password,
                                bitrate=stream_bitrate)
            try:
                streamer.start()
            except RuntimeError:
                stream_setup_instructions()
                raise
        else:
            # Built-in HTTP streamer: no separate server, no config, just works.
            streamer = SimpleStreamer(port=stream_port, bitrate=stream_bitrate)
            try:
                streamer.start()
            except RuntimeError as e:
                print(e, flush=True)
                raise
    own_streamer = streamer is not None and external_streamer is None

    order_pos = 0
    while not (stop_event and stop_event.is_set()):
        if after_tracks and tracks_played >= after_tracks:
            print(f"after-tracks limit reached ({tracks_played}/{after_tracks}) — off air",
                  flush=True)
            break
        request = take_request()  # conversational request, consumed once per pass
        remaining = order[order_pos:]
        if next_track_holder is not None:
            next_track_holder[0] = order[(order_pos + 1) % len(order)]
        events, _ = build_events(tracks, remaining, ctx, station, model,
                                 voice_dir, news_enabled=get_news(),
                                 intro_memory=intro_memory)
        print(f"set ready — {len(remaining)} tracks — playing", flush=True)
        try:
            if on_started:
                on_started()
            play(events, None, stop_at, device, voice_dir, tracks, ctx, station, model,
                 stop_event, skip_event, pause_event, volume_control, streamer=streamer,
                 on_mixer=on_mixer, on_ollama=on_ollama)
        except sd.PortAudioError as e:
            print(f"play error: {e}; retrying in 1s…", flush=True)
            time.sleep(1)
            continue
        tracks_played += len(remaining)
        # Fold this pass's intro texts into intro_memory so the DJ doesn't
        # repeat phrases or themes on the next pass. Persist to learning.
        spoken = [e.get("intro_text") for e in events
                  if e.get("event_type") == "voice" and e.get("kind") == "intro"
                  and e.get("intro_text")]
        intro_memory = (intro_memory + spoken)[-INTRO_MEMORY_LEN:]
        learning["intro_memory"] = intro_memory
        save_learning(learning)
        if stop_at and time.time() >= stop_at:
            break
        if skip_event.is_set():
            skipped = current_track or order[order_pos]
            record_feedback(learning, skipped,
                            track_lookup.get(skipped, {}).get("genre", ""), "skipped",
                            track_lookup.get(skipped, {}).get("artist", ""))
            order_pos = (order_pos + 1) % len(order)  # skip: advance 1 track, wrap at end
            skip_event.clear()
        else:
            for name in remaining:
                record_feedback(learning, name,
                                track_lookup.get(name, {}).get("genre", ""), "played",
                                track_lookup.get(name, {}).get("artist", ""))
            order = _genre_order(tracks, learning, genre_time=genre_time, now=now,
                                 request=request, same_genre=same_genre)  # re-genre-order each pass so repeats feel fresh
            order_pos = 0  # loop the playlist continuously like a radio station

    # Only stop the streamer if run_station created it (CLI mode). In GUI mode
    # the streamer is owned by the "Start stream" button and stopped separately.
    if own_streamer and streamer is not None:
        streamer.stop()

    outro = voice(f"Thanks for listening to {station}.", voice_dir / "outro.wav")
    if outro is None:
        print(f"Thanks for listening to {station}.")
    print("station off air.")
    # clean up spoken voice WAVs so they don't accumulate in /tmp forever
    for f in voice_dir.glob("voice-*.wav"):
        try:
            f.unlink()
        except OSError:
            pass


# Radio-station palette — Winamp-classic dark gray/silver chassis with
# neon radio accents (cyan/pink/green) for the Bryce FM branding.
# ---- Polished neon radio-station palette ----
# Dark chassis with vibrant neon accents (cyan / pink / green / red / gold).
_BG = "#1e1e24"        # near-black chassis background
_PANEL = "#2a2a33"     # transport strip / header panel (slightly lighter than chassis)
_CARD_BG = "#25252e"   # card background, a touch lighter than chassis
_CARD_BORDER = "#444455"  # card border, subtle depth
_ACCENT = "#00e5ff"    # neon cyan — primary accent (brighter than before)
_ACCENT_DIM = "#007a99"   # darker cyan for hover / depth
_DJ_PINK = "#ff0066"   # neon pink for the DJ / hot meter
_OK_GREEN = "#0aff7a"  # green for on-air / levels (more vibrant)
_WARN_RED = "#ff3333"  # red for off-air / stop
_TEXT = "#f0f0f0"      # near-white primary text
_SUBTEXT = "#b0b0c0"   # dim secondary text
_METER_BG = "#0d0d0f"    # VU meter face (very dark)
_METER_OUTLINE = "#444455"  # VU meter border
_LEVEL_LOW = "#2a2a33"   # idle meter segment
_LEVEL_MID = _ACCENT     # active meter segment (cyan)
_LEVEL_HIGH = _DJ_PINK   # hot meter segment (pink)
_STREAM_LIVE = "#ffd700"  # gold — streaming live indicator

# Button presets — neon transport look with clear hover states.
# fg = text color, bg = rest color, accent = hover color.
BTN_PRIMARY = {"fg": _TEXT, "bg": _PANEL, "accent": _ACCENT}
BTN_ACCENT = {"fg": _ACCENT, "bg": _PANEL, "accent": "#00a8cc"}
BTN_GO = {"fg": "#000000", "bg": _OK_GREEN, "accent": "#66ffb3"}
BTN_STOP = {"fg": "#ffffff", "bg": _WARN_RED, "accent": "#ff7a7a"}
BTN_STREAM = {"fg": "#000000", "bg": _OK_GREEN, "accent": "#66ffb3"}
BTN_STREAM_LIVE = {"fg": "#000000", "bg": _STREAM_LIVE, "accent": "#ffe066"}
BTN_TRANSPORT = {"fg": _ACCENT, "bg": _PANEL, "accent": _ACCENT}


# ---------------------------------------------------------------------------
# PySide6 GUI port (replaces the Tkinter launch_gui / _style_btn / _card /
# _vu_meter / show_error block). All non-GUI station logic is untouched.
# ---------------------------------------------------------------------------
import math
import random
import threading
import time

from PySide6.QtCore import (
    QSize, Qt, QTimer, QMetaObject, Q_ARG, Signal, QObject
)
from PySide6.QtGui import (
    QColor, QFont, QPainter, QPen, QBrush, QLinearGradient,
    QPainterPath, QAction
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QScrollArea, QFrame, QLabel, QPushButton, QLineEdit,
    QTextEdit, QListWidget, QCheckBox, QSlider, QFileDialog,
    QMessageBox, QDialog, QSizePolicy, QSpacerItem
)

# Marshaling helper: run `fn` on the Qt GUI thread from the station thread.
def q_app_instance():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app

class _Invoker(QObject):
    run = Signal(object)
    def __init__(self):
        super().__init__()
        self.run.connect(lambda fn: fn())

_invoker = _Invoker()

def gui_call(fn):
    """Invoke `fn` on the Qt GUI thread, safely from any thread."""
    _invoker.run.emit(fn)

# ---------------------------------------------------------------------------
# Colors (kept identical to the Tkinter version so the neon theme survives).
# ---------------------------------------------------------------------------
_BG = "#1e1e24"
_PANEL = "#2a2a33"
_CARD_BG = "#25252e"
_CARD_BORDER = "#444455"
_ACCENT = "#00e5ff"
_ACCENT_DIM = "#007a99"
_DJ_PINK = "#ff0066"
_OK_GREEN = "#0aff7a"
_WARN_RED = "#ff3333"
_TEXT = "#f0f0f0"
_SUBTEXT = "#b0b0c0"
_METER_BG = "#0d0d0f"
_METER_OUTLINE = "#444455"
_LEVEL_LOW = "#2a2a33"
_LEVEL_MID = _ACCENT
_LEVEL_HIGH = _DJ_PINK
_STREAM_LIVE = "#ffd700"

BTN_PRIMARY = {"fg": _TEXT, "bg": _PANEL, "accent": _ACCENT}
BTN_ACCENT = {"fg": _ACCENT, "bg": _PANEL, "accent": "#00a8cc"}
BTN_GO = {"fg": "#000000", "bg": _OK_GREEN, "accent": "#66ffb3"}
BTN_STOP = {"fg": "#ffffff", "bg": _WARN_RED, "accent": "#ff7a7a"}
BTN_STREAM = {"fg": "#000000", "bg": _OK_GREEN, "accent": "#66ffb3"}
BTN_STREAM_LIVE = {"fg": "#000000", "bg": _STREAM_LIVE, "accent": "#ffe066"}
BTN_TRANSPORT = {"fg": _ACCENT, "bg": _PANEL, "accent": _ACCENT}


def _qcolor(hexstr, alpha=255):
    c = QColor(hexstr)
    c.setAlpha(alpha)
    return c


def _style_btn(btn, preset):
    """Apply the neon Winamp button look with a hover state (PySide6)."""
    fg = preset["fg"]; bg = preset["bg"]; accent = preset["accent"]
    btn.setStyleSheet(
        f"QPushButton {{"
        f"color: {fg}; background: {bg}; border: 2px solid {_CARD_BORDER};"
        f"border-radius: 4px; font-weight: bold; font-family: Helvetica;"
        f"font-size: 11px; padding: 6px 14px; }}"
        f"QPushButton:hover {{ background: {accent}; border-color: {accent}; }}"
        f"QPushButton:pressed {{ background: {_ACCENT_DIM}; }}"
        f"QPushButton:disabled {{ color: #666666; background: #222222; }}"
        f"QPushButton:disabled:hover {{ background: #222222; border-color: #444455; }}"
    )
    btn.setCursor(Qt.PointingHandCursor)


def _card(parent, title=None, accent=_ACCENT):
    """A section card: bordered panel with subtle depth and an optional title.
    Returns the inner body QWidget to add content to."""
    outer = QFrame(parent)
    outer.setObjectName("cardOuter")
    outer.setStyleSheet(f"QFrame#cardOuter {{ background: {_CARD_BORDER}; border-radius: 6px; }}")
    outer_lay = QVBoxLayout(outer)
    outer_lay.setContentsMargins(1, 1, 1, 1)
    outer_lay.setSpacing(0)

    fr = QFrame(outer)
    fr.setObjectName("cardFrame")
    fr.setStyleSheet(f"QFrame#cardFrame {{ background: {_CARD_BG}; border: 1px solid {_CARD_BORDER}; border-radius: 5px; }}")
    fr_lay = QVBoxLayout(fr)
    fr_lay.setContentsMargins(0, 0, 0, 0)
    fr_lay.setSpacing(4)

    if title:
        bar = QWidget(fr)
        bar_lay = QVBoxLayout(bar)
        bar_lay.setContentsMargins(14, 9, 14, 4)
        bar_lay.setSpacing(0)
        t = QLabel(title, bar)
        t.setStyleSheet(f"color: {accent}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
        bar_lay.addWidget(t)
        rule = QFrame(fr)
        rule.setFixedHeight(2)
        rule.setStyleSheet(f"background: {accent}; border: none;")
        fr_lay.addWidget(bar)
        fr_lay.addWidget(rule)

    body = QWidget(fr)
    body.setStyleSheet("background: transparent;")
    body_lay = QVBoxLayout(body)
    body_lay.setContentsMargins(14, 0, 14, 10)
    body_lay.setSpacing(6)
    fr_lay.addWidget(body)

    outer_lay.addWidget(fr)
    return body


class VUMeter(QWidget):
    """A single analog-style VU meter: fill bar rising from the bottom,
    tick marks, a level readout, and a label. Updated by poll()."""
    def __init__(self, label, parent=None):
        super().__init__(parent)
        self.label_text = label
        self.peak = 0.0
        self.active = False
        self.setMinimumSize(72, 90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set_level(self, peak, active):
        self.peak = peak
        self.active = active
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = self.width()
        h = self.height()
        # label
        p.setPen(_qcolor(_SUBTEXT))
        f = QFont("Helvetica", 10, QFont.Bold)
        p.setFont(f)
        p.drawText(0, 0, w, 18, Qt.AlignHCenter | Qt.AlignTop, self.label_text)
        # meter face rect
        mx = (w - 72) // 2
        my = 22
        mw = 72
        mh = 64
        # background
        p.fillRect(mx, my, mw, mh, _qcolor(_METER_BG))
        # bezel
        p.setPen(QPen(_qcolor(_METER_OUTLINE), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(mx + 2, my + 2, mw - 4, mh - 4)
        # inner face
        p.setPen(QPen(_qcolor("#333333"), 1))
        p.drawRect(mx + 6, my + 6, mw - 12, mh - 12)
        # tick marks
        p.setPen(QPen(_qcolor(_ACCENT), 1))
        for i in range(0, 101, 25):
            ty = my + 6 + (mh - 12) - i * 0.58
            p.drawLine(mx + 60, int(ty), mx + 65, int(ty))
        # fill bar
        height = int(self.peak * 47) if self.active else 0
        if height > 0:
            if self.peak > 0.5:
                color = _qcolor(_DJ_PINK)
            elif self.peak > 0.15:
                color = _qcolor(_ACCENT)
            else:
                color = _qcolor("#333333")
            p.fillRect(mx + 10, my + 51 - height, 52, height, color)
        # level text
        p.setPen(_qcolor(_TEXT))
        f = QFont("Helvetica", 10, QFont.Bold)
        p.setFont(f)
        p.drawText(mx + 10, my + 51, 52, 14, Qt.AlignCenter, f"{self.peak * 100:3.0f}%")
        p.end()


class ScopeCanvas(QWidget):
    """Winamp-style oscilloscope: 60 vertical jumpy lines reacting to mixer peak."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.peak = 0.0
        self.active = False
        self.phase = 0.0
        self.setMinimumHeight(55)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(100)
        self.listener_count = 0

    def set_peak(self, peak, active):
        self.peak = peak
        self.active = active
        self.update()

    def set_listeners(self, n):
        self.listener_count = n

    def _tick(self):
        self.phase += 0.25
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = self.width()
        h = self.height()
        base = h - 5
        p.fillRect(0, 0, w, h, QColor(0, 0, 0))
        for i in range(60):
            x0 = 4 + i * 10
            if x0 > w:
                break
            if self.active:
                hh = self.peak * 42 * (0.5 + 0.5 * math.sin(self.phase + i * 0.7))
                hh = max(2, min(hh, 45))
                if self.peak > 0.15:
                    col = _ACCENT if self.peak > 0.5 else _DJ_PINK
                else:
                    col = "#333333"
            else:
                hh = 0
                col = "#222222"
            p.setPen(QPen(_qcolor(col), 2))
            p.drawLine(x0, base, x0, base - int(hh))
        p.end()

# ===========================================================================
# launch_gui — PySide6 window (replaces the Tkinter version)
# ===========================================================================
def launch_gui(music_dir, station, model, city, news_url, hours, device=None,
               news_enabled=False, stream=False, stream_host="localhost",
               stream_port=8000, stream_mount="/station", stream_password="hackme",
               stream_bitrate=128, icecast=False, genre_time=None):
    """PySide6 window: start/stop the station and show now playing."""
    # Validate runtime dependencies before opening the window.
    fatal, warnings = check_startup_deps()
    if fatal:
        show_error("Bryce FM — can't start",
                   "Missing dependencies:\n• " + "\n• ".join(fatal))
        return
    stream_ok = not any("ffmpeg" in w for w in warnings)
    if warnings:
        print("launch_gui: " + " | ".join(warnings), flush=True)

    # Prefer saved city / music folder over CLI defaults.
    saved = load_config()
    if saved.get("music_dir"):
        music_dir = saved["music_dir"]
    if saved.get("city"):
        city = saved["city"]
    if "news_enabled" in saved:
        news_enabled = bool(saved["news_enabled"])
    if "stream" in saved:
        stream = bool(saved["stream"])
    if "icecast" in saved:
        icecast = bool(saved["icecast"])
    genre_time = load_genre_time() if genre_time is None else dict(genre_time)

    # --- QApplication / main window ---
    app = q_app_instance()
    app.setApplicationName(station)
    win = QMainWindow()
    win.setWindowTitle(f"{station} — AI Radio")
    win.resize(1150, 700)
    win.setMinimumSize(900, 560)
    win.setStyleSheet(f"QMainWindow {{ background: {_BG}; }}")

    central = QWidget(win)
    central.setStyleSheet(f"background: {_BG};")
    win.setCentralWidget(central)
    root_lay = QVBoxLayout(central)
    root_lay.setContentsMargins(0, 0, 0, 0)
    root_lay.setSpacing(0)

    # ---- top header bar: Winamp-style title bar ----
    header = QFrame()
    header.setFixedHeight(60)
    header.setStyleSheet(f"background: {_PANEL};")
    header_lay = QHBoxLayout(header)
    header_lay.setContentsMargins(16, 10, 16, 10)
    header_lay.setSpacing(8)

    station_lbl = QLabel(station)
    station_lbl.setStyleSheet(f"color: {_ACCENT}; background: transparent; font-weight: bold; font-size: 24px; font-family: Helvetica;")
    station_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    header_lay.addWidget(station_lbl, alignment=Qt.AlignLeft)

    sub_lbl = QLabel("AI Radio Station")
    sub_lbl.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
    sub_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    header_lay.addWidget(sub_lbl, alignment=Qt.AlignLeft)

    header_lay.addStretch(1)

    # Offline indicator dots: ollama / weather / news, then on-air indicator far right.
    status_dots = {}

    def _dot(letter, name):
        lbl = QLabel(f"●{letter}")
        lbl.setStyleSheet(f"color: #666666; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header_lay.addWidget(lbl)
        status_dots[name] = lbl
        return lbl

    def _set_dot(name, ok):
        lbl = status_dots.get(name)
        if lbl is None:
            return
        if ok is True:
            lbl.setStyleSheet(f"color: {_OK_GREEN}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
        elif ok is False:
            lbl.setStyleSheet(f"color: {_WARN_RED}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
        else:
            lbl.setStyleSheet(f"color: #666666; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")

    _dot("N", "news")
    _dot("W", "weather")
    _dot("O", "ollama")

    air_dot = QLabel("● OFF AIR")
    air_dot.setStyleSheet(f"color: {_WARN_RED}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
    air_dot.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    header_lay.addWidget(air_dot)

    root_lay.addWidget(header)

    # ---- fixed transport strip at the bottom ----
    transport = QFrame()
    transport.setFixedHeight(70)
    transport.setStyleSheet(f"background: {_PANEL};")
    transport_lay = QHBoxLayout(transport)
    transport_lay.setContentsMargins(16, 10, 16, 10)
    transport_lay.setSpacing(6)

    # State holders (mirror the Tkinter version's mutable lists/dicts).
    state = {"playing": False}
    music_dir_holder = [music_dir]
    next_track_holder = ["—"]
    station_thread = [None]
    mixer_holder = [None]
    gui_streamer = [None]

    stop_event = threading.Event()
    skip_event = threading.Event()
    pause_event = threading.Event()
    wake_event = threading.Event()

    # volume control
    saved_volume = saved.get("volume", 0.8)
    volume_control = {"value": float(saved_volume)}

    # Track lookup + learning (filled after scan).
    track_lookup = {}
    learning = {}
    tracks = []

    current_track = None  # set by play() via on_started / now-playing updates

    # ------------------------------------------------------------------
    # Transport button factory
    # ------------------------------------------------------------------
    def _transport_btn(text, cmd, preset, width_chars=3):
        b = QPushButton(text)
        b.setFixedWidth(40 + width_chars * 7)
        _style_btn(b, preset)
        b.clicked.connect(cmd)
        return b

    def toggle_air():
        if state["playing"]:
            stop()
        else:
            start()

    def toggle_pause():
        if pause_event.is_set():
            pause_event.clear()
            pause_btn.setText("Pause")
            status_var.setText("On air")
            air_dot.setText("● ON AIR")
            air_dot.setStyleSheet(f"color: {air_color()}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
        else:
            pause_event.set()
            pause_btn.setText("Resume")
            status_var.setText("Paused")
            air_dot.setText("● PAUSED")
            air_dot.setStyleSheet(f"color: {_DJ_PINK}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")

    def start():
        if state["playing"]:
            return
        try:
            print("GUI: start clicked", flush=True)
            state["playing"] = True
            stop_event.clear()
            skip_event.clear()
            pause_event.clear()
            status_var.setText("Curating…")
            track_var.setText("starting…")
            air_dot.setText("● ON AIR")
            air_dot.setStyleSheet(f"color: {air_color()}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
            air_btn.setText("● ON AIR")
            air_btn.setStyleSheet(_btn_stylesheet(BTN_GO))
            skip_btn.setEnabled(True)
            pause_btn.setEnabled(True)
            volume_scale.setEnabled(True)
            print("GUI: launching station thread", flush=True)
            station_thread[0] = threading.Thread(target=_run, args=(
                music_dir_holder[0], station, model, city_var.text(), news_url, hours,
                device, stop_event, skip_event, pause_event, volume_control,
                wake_event, show_weather, show_headlines,
                stream_var.isChecked(),
                stream_host_var.text(), stream_port_var.text(),
                stream_mount_var.text(), stream_pass_var.text(),
                stream_bitrate_var.text(), icecast_var.isChecked(),
                gui_streamer[0], genre_time,
                write_tags_var.isChecked(), same_genre_var.isChecked(),
            ), daemon=True)
            station_thread[0].start()
        except RuntimeError as e:
            print(f"GUI start error: {e}", flush=True)
            import traceback
            traceback.print_exc()

    def stop():
        if not state["playing"]:
            return
        stop_event.set()
        pause_event.clear()
        state["playing"] = False
        status_var.setText("Off air")
        air_dot.setText("● OFF AIR")
        air_dot.setStyleSheet(f"color: {_WARN_RED}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
        track_var.setText("—")
        info_var.setText("")
        air_btn.setText("● OFF AIR")
        air_btn.setStyleSheet(_btn_stylesheet(BTN_GO))
        skip_btn.setEnabled(False)
        pause_btn.setEnabled(False)
        pause_btn.setText("Pause")
        volume_scale.setEnabled(False)

    def skip():
        skip_event.set()

    def ban_track():
        name = current_track or (next_track_holder[0] if next_track_holder[0] != "—" else None)
        if not name:
            return
        banned = set(learning.get("banned", []))
        banned.add(name)
        learning["banned"] = sorted(banned)
        save_learning(learning)
        info_var.setText(f"banned: {name}")
        print(f"banned {name}", flush=True)
        skip()

    def on_volume(val):
        volume_control["value"] = float(val) / 100.0
        save_config({"city": city_var.text(), "music_dir": music_dir_holder[0],
                     "volume": volume_control["value"]})

    def air_color():
        return _OK_GREEN if news_var.isChecked() else _ACCENT

    def _btn_stylesheet(preset):
        fg = preset["fg"]; bg = preset["bg"]; accent = preset["accent"]
        return (f"QPushButton {{ color: {fg}; background: {bg}; "
                f"border: 2px solid {_CARD_BORDER}; border-radius: 4px; "
                f"font-weight: bold; font-family: Helvetica; font-size: 11px; "
                f"padding: 6px 14px; }}"
                f"QPushButton:hover {{ background: {accent}; border-color: {accent}; }}"
                f"QPushButton:pressed {{ background: {_ACCENT_DIM}; }}")

    # Left group: transport
    prev_btn = _transport_btn("⏮", lambda: None, BTN_TRANSPORT, 3)
    prev_btn.setEnabled(False)
    transport_lay.addWidget(prev_btn)

    play_pause_btn = _transport_btn("▶ Play", toggle_air, BTN_GO, 7)
    transport_lay.addWidget(play_pause_btn)

    pause_btn = _transport_btn("⏸ Pause", toggle_pause, BTN_TRANSPORT, 3)
    pause_btn.setEnabled(False)
    transport_lay.addWidget(pause_btn)

    stop_btn_t = _transport_btn("⏹ Stop", stop, BTN_STOP, 3)
    transport_lay.addWidget(stop_btn_t)

    skip_btn = _transport_btn("⏭ Skip", skip, BTN_TRANSPORT, 3)
    skip_btn.setEnabled(False)
    transport_lay.addWidget(skip_btn)

    ban_btn = _transport_btn("🚫 Ban", ban_track, BTN_TRANSPORT, 3)
    transport_lay.addWidget(ban_btn)

    transport_lay.addSpacing(18)

    # Volume
    vol_lbl = QLabel("Vol")
    vol_lbl.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
    transport_lay.addWidget(vol_lbl)

    volume_scale = QSlider(Qt.Horizontal)
    volume_scale.setRange(0, 100)
    volume_scale.setValue(int(saved.get("volume", 0.8) * 100))
    volume_scale.setFixedWidth(160)
    volume_scale.setEnabled(False)
    volume_scale.valueChanged.connect(on_volume)
    volume_scale.setStyleSheet(f"""
        QSlider::groove:horizontal {{ background: #444455; height: 6px; border-radius: 3px; }}
        QSlider::handle:horizontal {{ background: {_ACCENT}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
        QSlider::sub-page:horizontal {{ background: {_ACCENT}; border-radius: 3px; }}
    """)
    transport_lay.addWidget(volume_scale)

    transport_lay.addStretch(1)

    # Time
    time_var = QLabel("0:00 / 0:00")
    time_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-weight: bold; font-size: 10px; font-family: Helvetica;")
    transport_lay.addWidget(time_var)

    air_btn = _transport_btn("● OFF AIR", toggle_air, BTN_GO, 10)
    transport_lay.addWidget(air_btn)

    root_lay.addWidget(transport)

    # ------------------------------------------------------------------
    # Scrollable main content area
    # ------------------------------------------------------------------
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet(f"QScrollArea {{ background: {_BG}; border: none; }}")
    scroll.setFrameShape(QFrame.NoFrame)
    root_lay.addWidget(scroll, stretch=1)

    content = QWidget()
    content.setStyleSheet(f"background: {_BG};")
    content_lay = QVBoxLayout(content)
    content_lay.setContentsMargins(10, 6, 10, 6)
    content_lay.setSpacing(8)
    scroll.setWidget(content)

    tracked = []       # [(widget, base_point_size)] for font scaling
    wrap_labels = []   # labels whose width tracks the window
    last_size = [0, 0]
    ref_width = [980]
    ref_height = [700]

    def scale_content():
        v = scroll.viewport()
        w = v.width()
        h = v.height()
        if w <= 1 or h <= 1:
            return
        if w == last_size[0] and h == last_size[1]:
            return
        last_size[0], last_size[1] = w, h
        scale = max(0.5, min(2.5, min(w / ref_width[0], h / ref_height[0])))
        for widget, base_size in tracked:
            try:
                f = widget.font()
                f.setPointSizeF(max(7, base_size * scale))
                widget.setFont(f)
            except Exception:
                pass
        wr = max(180, w - 30)
        for lbl in wrap_labels:
            lbl.setFixedWidth(wr)

    def section(title):
        return _card(content, title)

    scroll.viewport().installEventFilter(win)
    def _viewport_resize(evt):
        scale_content()
        return False
    # Use a timer-driven resize check instead of event filter complexity.
    resize_timer = QTimer(win)
    resize_timer.timeout.connect(scale_content)
    resize_timer.start(200)
    win.resizeEvent = lambda e: (resize_timer.start(200), QMainWindow.resizeEvent(win, e))

    # ===== Hero: Now playing =====
    hero = QFrame()
    hero.setStyleSheet(f"background: {_METER_BG}; border: 2px solid {_ACCENT}; border-radius: 6px;")
    hero_lay = QVBoxLayout(hero)
    hero_lay.setContentsMargins(0, 0, 0, 0)
    hero_lay.setSpacing(2)
    content_lay.addWidget(hero)

    brand_lbl = QLabel(station.upper())
    brand_lbl.setStyleSheet(f"color: {_ACCENT}; background: transparent; font-weight: bold; font-size: 11px; font-family: Helvetica;")
    brand_lbl.setAlignment(Qt.AlignCenter)
    hero_lay.addWidget(brand_lbl)

    status_var = QLabel("Off air")
    status_var.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-weight: bold; font-size: 11px; font-family: Helvetica;")
    status_var.setAlignment(Qt.AlignCenter)
    hero_lay.addWidget(status_var)

    track_var = QLabel("—")
    track_var.setStyleSheet(f"color: {_ACCENT}; background: transparent; font-weight: bold; font-size: 30px; font-family: Helvetica;")
    track_var.setAlignment(Qt.AlignCenter)
    track_var.setWordWrap(True)
    wrap_labels.append(track_var)
    tracked.append((track_var, 30.0))
    hero_lay.addWidget(track_var)

    info_var = QLabel("")
    info_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
    info_var.setAlignment(Qt.AlignCenter)
    info_var.setWordWrap(True)
    wrap_labels.append(info_var)
    tracked.append((info_var, 14.0))
    hero_lay.addWidget(info_var)

    prompt_var = QLabel("")
    prompt_var.setStyleSheet(f"color: {_DJ_PINK}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
    prompt_var.setAlignment(Qt.AlignCenter)
    prompt_var.setWordWrap(True)
    wrap_labels.append(prompt_var)
    tracked.append((prompt_var, 12.0))
    hero_lay.addWidget(prompt_var)

    next_track_var = QLabel("—")
    next_track_var.setStyleSheet(f"color: {_ACCENT}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
    next_track_var.setAlignment(Qt.AlignCenter)
    next_track_var.setWordWrap(True)
    wrap_labels.append(next_track_var)
    tracked.append((next_track_var, 14.0))
    content_lay.addWidget(next_track_var)

    # ===== Visualizer / scope =====
    vis = ScopeCanvas()
    vis.setFixedHeight(55)
    vis.setStyleSheet(f"border: 1px solid {_METER_OUTLINE}; border-radius: 3px; background: #000000;")
    content_lay.addWidget(vis)

    # ===== Playlist =====
    playlist = QListWidget()
    playlist.setFixedHeight(150)
    playlist.setStyleSheet(f"""
        QListWidget {{ background: #1a1a1a; color: {_TEXT}; border: none; outline: none; font-family: Helvetica; font-size: 9px; }}
        QListWidget::item:selected {{ background: {_ACCENT}; color: #000000; }}
    """)
    content_lay.addWidget(playlist)

    def _highlight_playlist():
        try:
            name = current_track
        except NameError:
            name = None
        idx = None
        if name:
            for i in range(playlist.count()):
                if playlist.item(i).text() == name:
                    idx = i
                    break
        playlist.clearSelection()
        if idx is not None:
            playlist.item(idx).setSelected(True)
            playlist.scrollToItem(playlist.item(idx))

    highlight_timer = QTimer(win)
    highlight_timer.timeout.connect(_highlight_playlist)
    highlight_timer.start(1000)

    # ===== Library card =====
    lib_card = section("Library")
    folder_var = QLineEdit(str(music_dir_holder[0]))
    folder_var.setFixedWidth(340)
    lib_card.layout().addWidget(folder_var)

    def switch_folder():
        chosen = QFileDialog.getExistingDirectory(win, "Choose music folder",
                                                  folder_var.text() or str(Path.home()))
        if not chosen:
            return
        music_dir_holder[0] = chosen
        folder_var.setText(chosen)
        info_var.setText("scanning…")

        def _do_switch():
            nonlocal tracks, track_lookup
            try:
                new_tracks = scan(chosen)
            except (OSError, sf.LibsndfileError, json.JSONDecodeError) as e:
                msg = f"could not scan: {e}"
                gui_call(lambda: (
                    track_var.setText("—"),
                    info_var.setText(msg),
                    folder_var.setText(str(music_dir_holder[0])),
                ))
                return
            tracks = new_tracks
            track_lookup = {t["name"]: t for t in tracks}

            def _apply_switch():
                info_var.setText(f"{len(new_tracks)} tracks loaded" if new_tracks else "no audio files found")
                playlist.clear()
                for t in tracks:
                    playlist.addItem(t.get("name", "—"))
                playlist.clearSelection()
                save_config({"city": city_var.text(), "music_dir": music_dir_holder[0]})
            gui_call(_apply_switch)
            if state["playing"]:
                _restart_with(music_dir_holder[0])

        threading.Thread(target=_do_switch, daemon=True).start()

    switch_btn = QPushButton("Switch music folder")
    _style_btn(switch_btn, BTN_ACCENT)
    switch_btn.clicked.connect(switch_folder)
    lib_card.layout().addWidget(switch_btn)

    ttk_lbl = QLabel("music folder")
    ttk_lbl.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
    lib_card.layout().addWidget(ttk_lbl)

    city_var = QLineEdit(city)
    city_var.setFixedWidth(340)
    lib_card.layout().addWidget(city_var)

    city_lbl2 = QLabel("city (weather)")
    city_lbl2.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
    lib_card.layout().addWidget(city_lbl2)

    weather_var = QLabel("—")
    weather_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-weight: bold; font-size: 13px; font-family: Helvetica;")
    lib_card.layout().addWidget(weather_var)

    headlines_var = QLabel("")
    headlines_var.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    headlines_var.setWordWrap(True)
    wrap_labels.append(headlines_var)
    tracked.append((headlines_var, 9.0))
    lib_card.layout().addWidget(headlines_var)

    news_var = QCheckBox("Play news headlines")
    news_var.setChecked(news_enabled)
    news_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    lib_card.layout().addWidget(news_var)

    def on_news_toggle():
        save_config({"city": city_var.text(), "music_dir": music_dir_holder[0],
                     "volume": volume_control["value"],
                     "news_enabled": news_var.isChecked()})
        if state["playing"]:
            air_dot.setText("● ON AIR")
            air_dot.setStyleSheet(f"color: {air_color()}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")
    news_var.stateChanged.connect(lambda _: on_news_toggle())

    # ===== Broadcast card =====
    broadcast_card = section("Broadcast")

    def _hl_text(hs):
        return " | ".join(hs) if hs else ""
    headlines_var.setText(_hl_text([]))

    # ===== Chat with the DJ =====
    last_request_var = QLabel("Last request: —")
    last_request_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-style: italic; font-size: 9px; font-family: Helvetica;")
    last_request_var.setAlignment(Qt.AlignCenter)
    last_request_var.setWordWrap(True)
    wrap_labels.append(last_request_var)
    tracked.append((last_request_var, 9.0))

    request_var = QLineEdit("")
    request_var.setPlaceholderText("Type an artist or track…")

    def append_chat(who, text):
        chat_txt.append(f"{who}: {text}\n")

    def on_chat_send():
        text = request_var.text().strip()
        if not text:
            return
        append_chat("You", text)
        set_request(text)
        last_request_var.setText("Last request: " + text)
        request_var.clear()

        def _reply():
            try:
                reply = dj_chat(text, station, model, tracks=tracks, learning=learning)
            except (OSError, json.JSONDecodeError) as e:
                print(f"chat reply error: {e}", flush=True)
                reply = f"You got it — I'll get that on the air next on {station}."
            gui_call(lambda: append_chat("DJ", reply))

        threading.Thread(target=_reply, daemon=True).start()

    chat_card = section("Chat with the DJ")
    chat_frame = QWidget(chat_card)
    chat_frame.setStyleSheet(f"background: {_CARD_BG}; border-radius: 4px;")
    chat_lay = QVBoxLayout(chat_frame)
    chat_lay.setContentsMargins(0, 0, 0, 0)
    chat_lay.setSpacing(0)
    chat_card.layout().addWidget(chat_frame)

    chat_txt = QTextEdit()
    chat_txt.setFixedHeight(90)
    chat_txt.setReadOnly(True)
    chat_txt.setStyleSheet(f"""
        QTextEdit {{ background: #1a1a1a; color: {_TEXT}; border: none;
                     font-family: Helvetica; font-size: 10px; }}
    """)
    chat_lay.addWidget(chat_txt)

    append_chat("DJ", f"Hey, I'm your DJ on {station}. Send me a request — an artist or track you'd like to hear next.")

    req_row = QWidget()
    req_row.setStyleSheet(f"background: {_CARD_BG};")
    req_lay = QHBoxLayout(req_row)
    req_lay.setContentsMargins(0, 0, 0, 0)
    req_lay.setSpacing(4)
    request_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 4px; font-family: Helvetica; font-size: 10px;")
    req_lay.addWidget(request_var, stretch=1)
    send_btn = QPushButton("Send")
    _style_btn(send_btn, BTN_PRIMARY)
    send_btn.clicked.connect(on_chat_send)
    req_lay.addWidget(send_btn)
    chat_card.layout().addWidget(req_row)

    req_hint = QLabel("Type an artist or track to hear next — the DJ responds and plays it")
    req_hint.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
    req_hint.setAlignment(Qt.AlignCenter)
    chat_card.layout().addWidget(req_hint)

    # ===== Genre-time rules =====
    gt_hour_var = QLineEdit("")
    gt_hour_var.setFixedWidth(70)
    gt_genre_var = QLineEdit("")
    gt_genre_var.setFixedWidth(150)

    def on_gt_add():
        spec = gt_hour_var.text().strip()
        genre = gt_genre_var.text().strip()
        if not spec or not genre:
            return
        try:
            start, end = _parse_hour_spec(spec)
        except ValueError as e:
            show_error("Invalid genre-time rule", str(e))
            return
        for h in range(start, end + 1):
            genre_time[str(h)] = genre
        save_genre_time(genre_time)
        gt_hour_var.clear()
        gt_genre_var.clear()
        rebuild_gt_list()

    def on_gt_remove():
        items = gt_rules_list.selectedItems()
        if not items:
            return
        hour = items[0].text().split(":", 1)[0].strip()
        genre_time.pop(hour, None)
        save_genre_time(genre_time)
        rebuild_gt_list()

    def rebuild_gt_list():
        gt_rules_list.clear()
        if genre_time:
            for h, g in sorted(genre_time.items(), key=lambda kv: int(kv[0])):
                gt_rules_list.addItem(f"{h}: {g}")
        else:
            seen = set()
            for t in tracks:
                g = t.get("genre") or "unknown"
                if g not in seen:
                    seen.add(g)
                    gt_rules_list.addItem(g)
            if not seen:
                gt_rules_list.addItem("(no genres detected yet)")

    gt_card = section("Genre by time of day")
    gt_row = QWidget()
    gt_row.setStyleSheet(f"background: {_CARD_BG};")
    gt_lay = QHBoxLayout(gt_row)
    gt_lay.setContentsMargins(0, 0, 0, 0)
    gt_lay.setSpacing(4)
    gt_hour_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    gt_genre_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    gt_lay.addWidget(gt_hour_var)
    arrow = QLabel("→")
    arrow.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-family: Helvetica; font-size: 10px;")
    gt_lay.addWidget(arrow)
    gt_lay.addWidget(gt_genre_var)
    gt_add_btn = QPushButton("Add genre-time rule")
    _style_btn(gt_add_btn, BTN_ACCENT)
    gt_add_btn.clicked.connect(on_gt_add)
    gt_lay.addWidget(gt_add_btn)
    gt_card.layout().addWidget(gt_row)

    gt_rules_list = QListWidget()
    gt_rules_list.setFixedHeight(70)
    gt_rules_list.setStyleSheet(f"""
        QListWidget {{ background: #1a1a1a; color: {_TEXT}; border: none; outline: none;
                       font-family: Helvetica; font-size: 9px; }}
    """)
    gt_card.layout().addWidget(gt_rules_list)
    rebuild_gt_list()

    gt_rem_btn = QPushButton("Remove selected rule")
    _style_btn(gt_rem_btn, BTN_STOP)
    gt_rem_btn.clicked.connect(on_gt_remove)
    gt_card.layout().addWidget(gt_rem_btn)

    gt_hint = QLabel("e.g. 20 → Blues, 8 → Classical, 8-10 → Jazz")
    gt_hint.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
    gt_hint.setAlignment(Qt.AlignCenter)
    gt_card.layout().addWidget(gt_hint)

    # ===== Metadata card =====
    write_tags_card = section("Metadata")
    write_tags_var = QCheckBox("Write looked-up genres back to MP3 ID3 tags")
    write_tags_var.setChecked(False)
    write_tags_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    write_tags_card.layout().addWidget(write_tags_var)

    same_genre_var = QCheckBox("Play same-genre tracks back to back")
    same_genre_var.setChecked(False)
    same_genre_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    write_tags_card.layout().addWidget(same_genre_var)

    # ===== Internet stream card =====
    stream_var = QCheckBox("Stream to internet")
    stream_var.setChecked(bool(stream))
    stream_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")

    stream_host_var = QLineEdit(str(stream_host))
    stream_host_var.setFixedWidth(80)
    stream_port_var = QLineEdit(str(stream_port))
    stream_port_var.setFixedWidth(50)
    stream_mount_var = QLineEdit(str(stream_mount))
    stream_mount_var.setFixedWidth(60)
    stream_pass_var = QLineEdit(str(stream_password))
    stream_pass_var.setFixedWidth(80)
    stream_pass_var.setEchoMode(QLineEdit.Password)
    stream_bitrate_var = QLineEdit(str(stream_bitrate))
    stream_bitrate_var.setFixedWidth(40)
    icecast_var = QCheckBox("Icecast server")
    icecast_var.setChecked(bool(icecast))
    icecast_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")

    # remember saved stream settings
    if saved.get("stream_host"):
        stream_host_var.setText(saved["stream_host"])
    if saved.get("stream_port"):
        stream_port_var.setText(str(saved["stream_port"]))
    if saved.get("stream_mount"):
        stream_mount_var.setText(saved["stream_mount"])
    if saved.get("stream_password"):
        stream_pass_var.setText(saved["stream_password"])
    if saved.get("stream_bitrate"):
        stream_bitrate_var.setText(str(saved["stream_bitrate"]))

    def setup_stream():
        wrote = write_default_icecast_config(password=stream_pass_var.text())
        if wrote is not None:
            msg = f"Wrote default Icecast config to {wrote}\n\n"
        else:
            msg = "Icecast config already exists (not overwritten)\n\n"
        msg += ("1. sudo apt install ffmpeg icecast2\n"
                "2. Edit /etc/icecast2/icecast.xml: set source-password + hostname\n"
                "3. sudo systemctl start icecast2\n"
                "4. Open port 8000 on your firewall\n"
                "5. Turn on 'Stream to internet' and start the station\n"
                "Listeners tune to: http://<your-host>:8000/station")
        show_error("Internet radio setup", msg)

    def save_stream_cfg():
        save_config({"city": city_var.text(), "music_dir": music_dir_holder[0],
                     "volume": volume_control["value"],
                     "news_enabled": news_var.isChecked(),
                     "stream": stream_var.isChecked(),
                     "stream_host": stream_host_var.text(),
                     "stream_port": stream_port_var.text(),
                     "stream_mount": stream_mount_var.text(),
                     "stream_password": stream_pass_var.text(),
                     "stream_bitrate": stream_bitrate_var.text(),
                     "icecast": icecast_var.isChecked()})

    stream_btn = QPushButton("Start stream")
    _style_btn(stream_btn, BTN_STREAM)
    stream_status_var = QLabel("")
    stream_status_var.setStyleSheet(f"color: {_ACCENT}; background: transparent; font-weight: bold; font-size: 9px; font-family: Helvetica;")
    stream_status_var.setAlignment(Qt.AlignCenter)
    stream_status_var.setWordWrap(True)
    stream_listeners_var = QLabel("listeners: 0")
    stream_listeners_var.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    stream_listeners_var.setAlignment(Qt.AlignCenter)

    def start_stream():
        if gui_streamer[0] is not None:
            return
        try:
            port = int(stream_port_var.text() or 8000)
        except ValueError:
            stream_status_var.setText("stream failed: port must be a number")
            print("stream failed: port must be a number", flush=True)
            return
        try:
            bitrate = int(stream_bitrate_var.text() or 128)
        except ValueError:
            stream_status_var.setText("stream failed: bitrate must be a number")
            print("stream failed: bitrate must be a number", flush=True)
            return
        try:
            if icecast_var.isChecked():
                s = Streamer(host=stream_host_var.text() or "localhost",
                             port=port,
                             mount=stream_mount_var.text() or "/station",
                             password=stream_pass_var.text() or "hackme",
                             bitrate=bitrate)
            else:
                s = SimpleStreamer(port=port, bitrate=bitrate)
            try:
                s.start()
            except RuntimeError as e:
                stream_status_var.setText(f"stream failed: {e}")
                print(f"stream start error: {e}", flush=True)
                return
            was_playing = state["playing"]
            if was_playing:
                stop()
                th = station_thread[0]
                if th is not None:
                    th.join(timeout=5)
            gui_streamer[0] = s
            _style_btn(stream_btn, BTN_STREAM_LIVE)
            stream_btn.setText("Stop stream")
            stream_status_var.setText(f"Streaming: http://<this-computer>:{port}/")
            stream_listeners_var.setText("listeners: 0")
            print("stream started", flush=True)
            if was_playing:
                start()
            mixer = mixer_holder[0]
            if mixer is not None:
                mixer.set_sink(s.write)
                print("stream wired into live mixer", flush=True)
        except (OSError, RuntimeError) as e:
            import traceback
            traceback.print_exc()
            stream_status_var.setText(f"stream failed: {type(e).__name__}: {e}")
            print(f"stream start error: {type(e).__name__}: {e}", flush=True)

    def stop_stream():
        s = gui_streamer[0]
        if s is not None:
            was_playing = state["playing"]
            if was_playing:
                stop()
                th = station_thread[0]
                if th is not None:
                    th.join(timeout=5)
            try:
                mixer = mixer_holder[0]
                if mixer is not None:
                    mixer.set_sink(None)
                s.stop()
            except OSError as e:
                print(f"stream stop error: {e}", flush=True)
            gui_streamer[0] = None
            _style_btn(stream_btn, BTN_STREAM)
            stream_btn.setText("Start stream")
            stream_status_var.setText("")
            print("stream stopped", flush=True)
            if was_playing:
                start()
        else:
            _style_btn(stream_btn, BTN_STREAM)
            stream_btn.setText("Start stream")
            stream_status_var.setText("")
            print("stream stopped", flush=True)

    def toggle_stream():
        if gui_streamer[0] is None:
            start_stream()
        else:
            stop_stream()

    stream_btn.clicked.connect(toggle_stream)

    setup_btn = QPushButton("Setup")
    _style_btn(setup_btn, {"fg": _SUBTEXT, "bg": _PANEL, "accent": _ACCENT_DIM})
    setup_btn.clicked.connect(setup_stream)

    stream_chk = stream_var  # already created above

    stream_card = section("Internet stream")
    stream_card.layout().addWidget(stream_btn)
    stream_card.layout().addWidget(setup_btn)
    stream_card.layout().addWidget(stream_chk)

    st_row = QWidget()
    st_row.setStyleSheet(f"background: {_CARD_BG};")
    st_lay = QHBoxLayout(st_row)
    st_lay.setContentsMargins(0, 0, 0, 0)
    st_lay.setSpacing(4)
    def _tiny_lbl(t):
        l = QLabel(t)
        l.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
        return l
    st_lay.addWidget(_tiny_lbl("host"))
    stream_host_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    st_lay.addWidget(stream_host_var)
    st_lay.addWidget(_tiny_lbl("port"))
    stream_port_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    st_lay.addWidget(stream_port_var)
    st_lay.addWidget(_tiny_lbl("mount"))
    stream_mount_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    st_lay.addWidget(stream_mount_var)
    stream_card.layout().addWidget(st_row)

    st_row2 = QWidget()
    st_row2.setStyleSheet(f"background: {_CARD_BG};")
    st_lay2 = QHBoxLayout(st_row2)
    st_lay2.setContentsMargins(0, 0, 0, 0)
    st_lay2.setSpacing(4)
    st_lay2.addWidget(_tiny_lbl("pass"))
    stream_pass_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    st_lay2.addWidget(stream_pass_var)
    st_lay2.addWidget(_tiny_lbl("kbps"))
    stream_bitrate_var.setStyleSheet(f"color: {_TEXT}; background: #1a1a1a; border: 1px solid {_CARD_BORDER}; border-radius: 3px; padding: 2px; font-family: Helvetica; font-size: 10px;")
    st_lay2.addWidget(stream_bitrate_var)
    icecast_var.setStyleSheet(f"color: {_TEXT}; background: transparent; font-size: 9px; font-family: Helvetica;")
    st_lay2.addSpacing(10)
    st_lay2.addWidget(icecast_var)
    stream_card.layout().addWidget(st_row2)

    stream_status_var.setAlignment(Qt.AlignCenter)
    stream_card.layout().addWidget(stream_status_var)
    stream_listeners_var.setAlignment(Qt.AlignCenter)
    stream_card.layout().addWidget(stream_listeners_var)

    for _w in (stream_host_var, stream_port_var, stream_mount_var,
               stream_pass_var, stream_bitrate_var):
        _w.textChanged.connect(lambda _: save_stream_cfg())
    stream_var.stateChanged.connect(lambda _: save_stream_cfg())
    icecast_var.stateChanged.connect(lambda _: save_stream_cfg())

    if not stream_ok:
        stream_btn.setEnabled(False)
        stream_status_var.setText("Streaming unavailable — ffmpeg not installed")

    # ===== show_weather / show_headlines (marshal to GUI thread) =====
    def show_weather(w):
        gui_call(lambda: (weather_var.setText(w),
                          _set_dot("weather", bool(w))))

    def show_headlines(hs):
        gui_call(lambda: (headlines_var.setText(_hl_text(hs)),
                          _set_dot("news", bool(hs))))

    # city change debounce
    city_timer = {}
    def on_city_change():
        save_config({"city": city_var.text(), "music_dir": music_dir_holder[0]})
        if "id" in city_timer:
            city_timer["id"].stop()
            city_timer.pop("id", None)
        t = QTimer(win)
        t.setSingleShot(True)
        t.timeout.connect(lambda: (wake_event.set(), t.deleteLater()))
        city_timer["id"] = t
        t.start(600)
    city_var.textChanged.connect(lambda _: on_city_change())

    def _restart_with(mdir):
        stop_event.set()
        th = station_thread[0]
        if th is not None:
            th.join(timeout=60)
        stop_event.clear()
        skip_event.clear()
        pause_event.clear()
        state["playing"] = True
        gui_call(lambda: (status_var.setText("Curating…"),
                          track_var.setText("starting…"),
                          air_dot.setText("● ON AIR"),
                          air_dot.setStyleSheet(f"color: {air_color()}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;"),
                          air_btn.setText("● ON AIR"),
                          air_btn.setStyleSheet(_btn_stylesheet(BTN_GO)),
                          skip_btn.setEnabled(True),
                          pause_btn.setEnabled(True),
                          volume_scale.setEnabled(True)))
        station_thread[0] = threading.Thread(target=_run, args=(mdir, station, model,
                                                                city_var.text, news_url, hours,
                                                                device, stop_event, skip_event,
                                                                pause_event, volume_control,
                                                                wake_event, show_weather,
                                                                show_headlines,
                                                                stream_var.isChecked(),
                                                                stream_host_var.text(),
                                                                stream_port_var.text(),
                                                                stream_mount_var.text(),
                                                                stream_pass_var.text(),
                                                                stream_bitrate_var.text(),
                                                                icecast_var.isChecked(),
                                                                gui_streamer[0],
                                                                genre_time,
                                                                write_tags_var.isChecked(),
                                                                same_genre_var.isChecked()),
                                             daemon=True)
        station_thread[0].start()

    # ===== Dual analog VU meters =====
    meters_row = QWidget()
    meters_row.setStyleSheet(f"background: {_BG};")
    meters_lay = QHBoxLayout(meters_row)
    meters_lay.setContentsMargins(0, 0, 0, 0)
    meters_lay.setSpacing(8)
    content_lay.addWidget(meters_row)

    left_meter = VUMeter("LEFT")
    right_meter = VUMeter("RIGHT")
    meters_lay.addWidget(left_meter, stretch=1)
    meters_lay.addWidget(right_meter, stretch=1)
    vu_meters = [left_meter, right_meter]

    tip = QLabel("Tip: type /home/bryce/Downloads in the folder box, then Switch music folder to change the music live")
    tip.setStyleSheet(f"color: {_SUBTEXT}; background: transparent; font-size: 8px; font-family: Helvetica;")
    tip.setAlignment(Qt.AlignCenter)
    content_lay.addWidget(tip)

    # ===== _run closure =====
    def _run(mdir, stn, mdl, cty, nws, hrs, dev, ev, sk, pu, vc, wk, ow, oh,
             stm, stm_host, stm_port, stm_mount, stm_pass, stm_bitrate, stm_icecast, stm_external, gt, wt, sg):
        def on_playing():
            gui_call(lambda: (status_var.setText("On air"),
                              air_dot.setText("● ON AIR"),
                              air_dot.setStyleSheet(f"color: {air_color()}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;")))

        def on_ollama(ok):
            gui_call(lambda: _set_dot("ollama", ok))

        try:
            run_station(mdir, stn, mdl, cty, nws, hrs, dev, ev, sk, pu, vc,
                        on_started=on_playing, wake_event=wk, on_weather=ow,
                        on_headlines=oh, on_ollama=on_ollama,
                        next_track_holder=next_track_holder,
                        news_enabled=news_var.isChecked,
                        on_mixer=lambda m: mixer_holder.__setitem__(0, m),
                        stream=False, stream_host=stm_host, stream_port=stm_port,
                        stream_mount=stm_mount, stream_password=stm_pass,
                        stream_bitrate=stm_bitrate, icecast=stm_icecast,
                        external_streamer=stm_external,
                        genre_time=gt, write_tags=wt, same_genre=sg,
                        on_prompt=lambda m: gui_call(lambda: prompt_var.setText(m)))
        except SystemExit:
            pass
        except (OSError, sd.PortAudioError, RuntimeError, ValueError) as e:
            print(f"station thread error: {type(e).__name__}: {e}", flush=True)
        finally:
            state["playing"] = False
            gui_call(lambda: (status_var.setText("Off air"),
                              air_dot.setText("● OFF AIR"),
                              air_dot.setStyleSheet(f"color: {_WARN_RED}; background: transparent; font-weight: bold; font-size: 14px; font-family: Helvetica;"),
                              track_var.setText("—"),
                              info_var.setText(""),
                              air_btn.setText("● OFF AIR"),
                              air_btn.setStyleSheet(_btn_stylesheet(BTN_GO)),
                              skip_btn.setEnabled(False),
                              pause_btn.setEnabled(False),
                              pause_btn.setText("Pause"),
                              volume_scale.setEnabled(False)))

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

    # ===== poll timer (VU meters + now playing) =====
    def poll():
        global current_track
        if state["playing"] and current_track:
            t = track_lookup.get(current_track, {})
            track_var.setText(current_track)
            info_var.setText(_info(t) or "—")
            next_track_var.setText(next_track_holder[0] or "—")
        else:
            track_var.setText("—")
            info_var.setText("")
            next_track_var.setText("—")
        mixer = mixer_holder[0]
        peak = mixer.peak_level if mixer is not None else 0.0
        active = not (mixer is None or mixer.paused)
        import random as _r
        l_peak = peak if active else 0.0
        r_peak = peak * _r.uniform(0.85, 1.0) if active else 0.0
        left_meter.set_level(l_peak, active)
        right_meter.set_level(r_peak, active)
        s = gui_streamer[0]
        stream_listeners_var.setText(f"listeners: {s.listener_count}" if s is not None else "listeners: 0")

    poll_timer = QTimer(win)
    poll_timer.timeout.connect(poll)
    poll_timer.start(300)

    vis_timer = QTimer(win)
    vis_timer.timeout.connect(lambda: None)  # ScopeCanvas self-ticks
    # ScopeCanvas already has its own internal QTimer.

    # ===== initial scan =====
    print(f"launch_gui: scanning {music_dir_holder[0]}", flush=True)
    try:
        tracks = scan(music_dir_holder[0])
    except (OSError, sf.LibsndfileError, json.JSONDecodeError) as e:
        print(f"launch_gui: scan failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        tracks = []
    print(f"launch_gui: scanned {len(tracks)} tracks", flush=True)
    track_lookup = {t["name"]: t for t in tracks}
    try:
        learning = load_learning()
    except (OSError, json.JSONDecodeError):
        learning = {}
    info_var.setText(f"{len(tracks)} tracks loaded" if tracks else "no audio files found")
    for t in tracks:
        playlist.addItem(t.get("name", "—"))
    rebuild_gt_list()

    # ===== show window =====
    win.show()

    def on_close():
        try:
            stop_stream()
        except OSError:
            pass
        try:
            stop()
        except Exception:
            pass
        win.close()

    def _qt_close_event(event):
        try:
            stop_stream()
        except OSError:
            pass
        try:
            stop()
        except Exception:
            pass
        event.accept()

    win.closeEvent = _qt_close_event

    return win

def show_error(title, message):
    """Show a PySide6 error dialog — used when Terminal=false hides tracebacks."""
    app = q_app_instance()
    dlg = QMessageBox()
    dlg.setIcon(QMessageBox.Critical)
    dlg.setWindowTitle(title)
    dlg.setText(message)
    dlg.setStandardButtons(QMessageBox.Ok)
    dlg.exec()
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
    ap.add_argument("--stream", action="store_true",
                    help="also broadcast the mix to an Icecast server")
    ap.add_argument("--stream-host", default="localhost",
                    help="Icecast host (default: localhost)")
    ap.add_argument("--stream-port", type=int, default=8000,
                    help="Icecast port (default: 8000)")
    ap.add_argument("--stream-mount", default="/station",
                    help="Icecast mount point (default: /station)")
    ap.add_argument("--stream-password", default="hackme",
                    help="Icecast source password (default: hackme)")
    ap.add_argument("--stream-bitrate", type=int, default=128,
                    help="stream bitrate in kbps (default: 128)")
    ap.add_argument("--icecast", action="store_true",
                    help="use an Icecast server instead of the built-in HTTP streamer")
    ap.add_argument("--setup-stream", action="store_true",
                    help="write a default Icecast config and print setup steps, then exit")
    ap.add_argument("--genre-time", action="append", default=[],
                    metavar="HOUR:GENRE",
                    help="time-of-day genre rule: e.g. 20:Blues or 8-10:Classical (repeatable)")
    ap.add_argument("--list-genre-time", action="store_true",
                    help="print current hour→genre rules from ~/.radio-genre-time.json and exit")
    ap.add_argument("--write-tags", action="store_true",
                    help="write looked-up genres back to MP3 ID3 tags")
    ap.add_argument("--same-genre", action="store_true",
                    help="chain same-genre tracks together instead of round-robin")
    ap.add_argument("--volume", type=int, default=None,
                    help="output volume 0-100 (default: full / 100)")
    ap.add_argument("--after-tracks", type=int, default=0,
                    help="stop after this many tracks (0 = run forever)")
    args = ap.parse_args()
    news_enabled = not args.no_news

    if args.setup_stream:
        write_default_icecast_config(password=args.stream_password)
        stream_setup_instructions()
        return

    try:
        if args.list_devices:
            for i, d in enumerate(sd.query_devices()):
                if d["max_output_channels"] > 0:
                    print(f"{i}: {d['name']} ({d['max_output_channels']} ch)")
            return

        if args.list_genre_time:
            gt = load_genre_time()
            if gt:
                for hour in sorted(gt, key=int):
                    print(f"{hour}: {gt[hour]}")
            else:
                print("no hour→genre rules configured")
            return

        # Persist CLI --genre-time rules so they survive restarts.
        if args.genre_time:
            gt = load_genre_time()
            changed = False
            for spec in args.genre_time:
                try:
                    hour_str, genre = spec.split(":", 1)
                except ValueError:
                    print(f"invalid --genre-time {spec!r} (use HOUR:GENRE, e.g. 20:Blues)",
                          flush=True)
                    continue
                try:
                    start, end = _parse_hour_spec(hour_str)
                except ValueError as e:
                    print(f"invalid --genre-time {spec!r}: {e}", flush=True)
                    continue
                genre = genre.strip()
                if not genre:
                    print(f"invalid --genre-time {spec!r}: empty genre", flush=True)
                    continue
                for h in range(start, end + 1):
                    if gt.get(str(h)) != genre:
                        gt[str(h)] = genre
                        changed = True
            if changed:
                save_genre_time(gt)
                print(f"saved {sum(1 for s in args.genre_time)} genre-time rule(s) to "
                      f"{genre_time_path()}", flush=True)

        if args.demo:
            args.music_dir = demo(os.path.expanduser("~/Music/radio-demo"))

        if args.music_dir is None:
            args.music_dir = default_music_dir()

        music_dir = Path(args.music_dir)
        if not music_dir.is_dir():
            sys.exit(f"music dir not found: {music_dir}")

        if args.gui:
            # GUI owns the news default: off unless the user clicks the checkbox.
            # launch_gui restores a saved news_enabled from ~/.radio-station.json
            # if the user explicitly enabled it before.
            win = launch_gui(music_dir, args.station, args.model, args.city, args.news,
                       args.hours, args.device,
                       stream=args.stream, stream_host=args.stream_host,
                       stream_port=args.stream_port, stream_mount=args.stream_mount,
                       stream_password=args.stream_password,
                       stream_bitrate=args.stream_bitrate, icecast=args.icecast)
            if win is not None:
                app = q_app_instance()
                sys.exit(app.exec())
            return

        # CLI mode: validate runtime dependencies before starting so the user
        # gets a clear error instead of a silent station that can't speak.
        fatal, warnings = check_startup_deps()
        if fatal:
            sys.exit("missing dependencies:\n• " + "\n• ".join(fatal))
        if warnings:
            print("warning: " + " | ".join(warnings), file=sys.stderr, flush=True)

        print(f"Station {args.station} on air — {music_dir}")
        volume_control = {"value": args.volume / 100.0} if args.volume is not None else None
        run_station(music_dir, args.station, args.model, args.city, args.news,
                    args.hours, args.device, news_enabled=news_enabled,
                    volume_control=volume_control,
                    stream=args.stream, stream_host=args.stream_host,
                    stream_port=args.stream_port, stream_mount=args.stream_mount,
                    stream_password=args.stream_password,
                    stream_bitrate=args.stream_bitrate, icecast=args.icecast,
                    write_tags=args.write_tags, same_genre=args.same_genre,
                    after_tracks=args.after_tracks, on_prompt=print)
    except KeyboardInterrupt:
        print("station off air.")
    except (OSError, sd.PortAudioError, ValueError) as e:
        show_error("Bryce FM — failed to start", f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
