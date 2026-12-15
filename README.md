# Bryce FM — local AI radio station

A single-user AI radio station that runs entirely on one machine. It scans a music
folder, asks a local ollama LLM for a DJ intro before each track, voices intros and
station IDs with Piper TTS, and plays tracks back-to-back with talk-over ducking.

Nothing leaves the machine except the broadcast stream you choose to start
(local ollama + Piper + sounddevice only).

## Run it

```
python3 station.py [music_dir]      # local playback on the soundcard
python3 station.py --gui [music_dir]   # Winamp-style GUI window
python3 station.py --stream          # also broadcast at http://<this-computer>:8000/station
python3 station.py --demo            # generate demo tracks in ~/Music/ai-dj-demo
```

Options: `--city`, `--news <RSS>`, `--hours N`, `--device N`, `--list-devices`,
`--stream` / `--icecast`, `--genre-time HOUR:GENRE`, `--same-genre`.

## Dependencies

Python packages (see `requirements.txt`):

- mutagen, numpy, sounddevice, soundfile, librosa

System programs:

- **ffmpeg** — required for streaming (`--stream`). Local playback works without it.
- **ollama** — local LLM at `http://localhost:11434` (models: llama3.1 / llama3.2).
- **Piper TTS** — model + config at `piper/en_US-lessac-medium.onnx(.json)` (bundled in
  this repo's `piper/` folder; `station.py` points at it).

PIP is installed with `pip install --break-system-packages -r requirements.txt` if needed.

Streaming lets VLC (or any player) tune in at `http://<this-computer>:8000/station`
and leaves the local soundcard free. Without `--stream`, audio plays locally on the
soundcard as before.

## Files

- `station.py` — the station (CLI + GUI)
- `test_station.py` — assert-based self-checks (`python3 test_station.py`)
- `piper/` — Piper TTS model + config (~60 MB)
- `GATES.md` — gate ledger (G1–G18)
- `LESSONS.md` — project rules
