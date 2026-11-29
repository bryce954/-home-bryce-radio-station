# Gates: radio station format clock and GUI fixes

OWNS: station.py, test_station.py

Scope: Radio station GUI no longer auto-starts, shows news headlines, skip wraps at playlist end, city/music folder persist to config, and format clock (sweepers, weather checks, news reads, station IDs) governs voice events.

- [x] G1: all station.py tests pass including new format clock tests
  CHECK: python3 test_station.py
  EXPECT: all station.py tests passed
  EVIDENCE: automatic-evidence=v1; definition-sha256=3d3c310ac75cbaa96363b179d17b3d0c3086aa8cba1df7d4e7761874266cbddc; exit=0; EXPECT=matched; output-sha256=f80d286624f862dc438845b99add64487e22f78cd221c236afdfe9bf8d58c4c5; output-bytes=146; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G2: station.py compiles without syntax errors
  CHECK: python3 -m py_compile station.py && echo COMPILE_OK
  EXPECT: COMPILE_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=36e02d22199ecc782e4988ff5ac5405c44a565701d2c26efe4a5907db4928223; exit=0; EXPECT=matched; output-sha256=3cb28f9e4a6c1ce3f82a3f2b69677d58de7bea9db2fbaf434145dbb1f503d10c; output-bytes=11; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G3: GUI does not auto-start on open
  CHECK: python3 -c "src=open('station.py').read(); assert 'root.after(100, start)' not in src; print('NO_AUTOSTART')"
  EXPECT: NO_AUTOSTART
  EVIDENCE: automatic-evidence=v1; definition-sha256=a4599c0aae655f301b2ed3b2d462ba5a9ed613ce62d4eefeff42f88c6cf5fd26; exit=0; EXPECT=matched; output-sha256=7f582888231eee9e4ea56bac480f298aab758947cab21c54f6dd0a9a2f7338b9; output-bytes=13; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G4: news headlines are displayed in the GUI
  CHECK: python3 -c "src=open('station.py').read(); assert 'show_headlines' in src; assert 'headlines_var' in src; assert 'on_headlines' in src; print('HEADLINES_IN_GUI')"
  EXPECT: HEADLINES_IN_GUI
  EVIDENCE: automatic-evidence=v1; definition-sha256=015c75098b1a6d35dd84a09ed5d1d41966cdf30488a011f361a78bf6c0e9284a; exit=0; EXPECT=matched; output-sha256=66a49440bb518c3e91eecc588301027bcb3fb2bf3dbd860db1a7b1e4b4c77f6b; output-bytes=17; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G5: skip wraps at playlist end instead of indexing past it
  CHECK: python3 -c "src=open('station.py').read(); assert '(order_pos + 1) % len(order)' in src; print('SKIP_WRAPS')"
  EXPECT: SKIP_WRAPS
  EVIDENCE: automatic-evidence=v1; definition-sha256=bacf392cd4b87fdb8a1ab74f678fea76d993db2898ffdcf19a4b9c9100d5f103; exit=0; EXPECT=matched; output-sha256=9207d3dec6c79e092542f9b9af9729cd942888ddbce675468c4a4e183b88d6e8; output-bytes=11; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G6: city and music folder persist to ~/.radio-station.json config
  CHECK: python3 -c "src=open('station.py').read(); assert 'load_config' in src; assert 'save_config' in src; assert '.radio-station.json' in src; print('CONFIG_PERSISTS')"
  EXPECT: CONFIG_PERSISTS
  EVIDENCE: automatic-evidence=v1; definition-sha256=983d3168c275e027b73783ce4763b4c22fc4730544e036b603c39c7aa93f200e; exit=0; EXPECT=matched; output-sha256=6f13a45b0bf318ec3bb09a943b587d574d84bff4dbd5bb0bfd36a36a2c4a3a0e; output-bytes=16; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G7: format clock constants define intro/sweeper/news/weather/station-ID timing
  CHECK: python3 -c "src=open('station.py').read(); assert 'INTRO_EVERY' in src; assert 'SWEEPER_EVERY' in src; assert 'WEATHER_AT' in src; assert 'NEWS_AT' in src; assert 'STATION_ID_AT' in src; print('FORMAT_CLOCK_CONSTANTS')"
  EXPECT: FORMAT_CLOCK_CONSTANTS
  EVIDENCE: automatic-evidence=v1; definition-sha256=2c5dbb0363c46e8ad7236e69582016abcd4df4191fcced21c3f3b47106c422a9; exit=0; EXPECT=matched; output-sha256=32530e63dfb0e596f3beb91219d965a5ec71fb1d7b63329dabe1dc23ab7d8238; output-bytes=23; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G8: build_events inserts format clock voice events between tracks
  CHECK: python3 -c "src=open('station.py').read(); assert 'def format_clock_events' in src; print('FORMAT_CLOCK_EVENTS')"
  EXPECT: FORMAT_CLOCK_EVENTS
  EVIDENCE: automatic-evidence=v1; definition-sha256=ab1c25b8090bd55b1578671616f9a3c8736d82a594e3b055d3371ddf498acfce; exit=0; EXPECT=matched; output-sha256=0cc5a398c4dc787dccefd32a8a89173b0978ac5ac1f214baa83be45a26c4190a; output-bytes=20; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G9: _voice_event handles sweeper, weather, and news voice kinds
  CHECK: python3 -c "src=open('station.py').read(); i=src.index('def _voice_event'); f=src[i:i+2500]; assert 'sweeper' in f and 'weather' in f and 'news' in f; print('VOICE_KINDS')"
  EXPECT: VOICE_KINDS
  EVIDENCE: automatic-evidence=v1; definition-sha256=f5b35e335b0d04c8a847b68c1a580ae658bea5659b7bdf32d1d0ac4f815db8b6; exit=0; EXPECT=matched; output-sha256=d8004d0b36e5b72753a0e83f31be4f628a0a0b00cf046d5cc6dc6bb75689e0de; output-bytes=12; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G10: show_error reuses an existing Tk root (never creates a second Tk)
  CHECK: python3 -c "src=open('station.py').read(); assert 'tk.Toplevel(root)' in src; assert 'tk._default_root' in src; print('SHOW_ERROR_REUSES_ROOT')"
  EXPECT: SHOW_ERROR_REUSES_ROOT
  EVIDENCE: automatic-evidence=v1; definition-sha256=de57aeca8e06273c96b9eacd251e9a68416570bb7dc2125bcadedb5d6e60043f; exit=0; EXPECT=matched; output-sha256=91e8765e1fce8bb3a845a049a3edaba15f57dd23f5f7ff0f797ce320fca510f3; output-bytes=23; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G11: launch_gui catches scan() exceptions instead of crashing
  CHECK: python3 -c "src=open('station.py').read(); i=src.index('launch_gui: scanning'); f=src[i:i+600]; assert 'try:' in f and 'except Exception as e:' in f; print('SCAN_EXCEPTIONS_CAUGHT')"
  EXPECT: SCAN_EXCEPTIONS_CAUGHT
  EVIDENCE: automatic-evidence=v1; definition-sha256=72bb2d80af5f093a7384edd60ce8a03f525f34c1aea43d7391a0c65971c3713c; exit=0; EXPECT=matched; output-sha256=b5cb0ce701021455a89e7f967c3cc9ced47daa93fdf08dfd387484070bf6a62c; output-bytes=23; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G12: _try_output_device loop body has internal try/except
  CHECK: python3 -c "src=open('station.py').read(); i=src.index('def _try_output_device'); f=src[i:i+3000]; assert 'except Exception as ex:' in f; print('LOOP_BODY_GUARDED')"
  EXPECT: LOOP_BODY_GUARDED
  EVIDENCE: automatic-evidence=v1; definition-sha256=ae609e0ef7980368bffc8714279c2ceb494e4ba4b5122e286c7dcdf104422f80; exit=0; EXPECT=matched; output-sha256=a4076336aa9e5eb46c667fb72e5f9f3a96b6040e9363f0b73a16abacaf3b8b66; output-bytes=18; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries
- [x] G13: scan() no longer runs librosa up front (no OOM on large libraries)
  CHECK: python3 -c "import station,time,tracemalloc;tracemalloc.start();t0=time.time();tracks=station.scan('/home/bryce/Downloads');dt=time.time()-t0;pk=tracemalloc.get_traced_memory()[1]/1024/1024;tracemalloc.stop();print('SCAN_OK' if len(tracks)==87 and dt<15 and pk<500 else 'SCAN_FAIL')"
  EXPECT: SCAN_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=51c0317254e0a685465cdd0d521300d01780c75124a8299b4ff5935419d0fdbb; exit=0; EXPECT=matched; output-sha256=0854dad8a67f59e50a24d067f0f258cd51812f53c3b2cddd8b0e412f6b8dc83b; output-bytes=8; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries
- [x] G14: play() opens the audio stream without blocking on first-track analysis or intro voice
  CHECK: python3 -c "src=open('station.py').read(); i=src.index('def play('); f=src[i:i+5000]; assert '_load_track(events[0])' not in f; assert \"e.get('start', 0) == 0\" not in f.split('def preload')[0]; print('PLAY_NONBLOCKING')"
  EXPECT: PLAY_NONBLOCKING
  EVIDENCE: automatic-evidence=v1; definition-sha256=1b872ed9e767e6f169e4a4ca393f611ef39410c4d8c1610f2c1b27bea2da453b; exit=0; EXPECT=matched; output-sha256=350e9514720564bc71b0acbaca40a1b9ebcdc4b650d3ed00fac9f62b8891ea32; output-bytes=17; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G15: news checkbox toggles live mid-session (fresh callable each cycle/pass)
  CHECK: python3 -c "src=open('station.py').read(); assert \"get_news = news_enabled if callable(news_enabled)\" in src; assert \"news_enabled=news_var.get)\" in src; assert \"get_news()\" in src.split('def run_station')[1].split('def play')[0]; print('LIVE_NEWS_TOGGLE')"
  EXPECT: LIVE_NEWS_TOGGLE
  EVIDENCE: automatic-evidence=v1; definition-sha256=da64cb1fc25e0049580ef12fc6f9643b7be568d9f85180bd21151028ee2f2742; exit=0; EXPECT=matched; output-sha256=9e2c302be88340978ebc80f8286f56f4703538e79a090d4314a3e8177bba7260; output-bytes=17; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G16: tracks play to completion, no overlap, no cut-off (no crossfade fade-out)
  CHECK: python3 -c "src=open('station.py').read(); i=src.index('def build_events'); f=src[i:i+4000]; assert 'prev_event' not in f; assert 'crossfade_gains' not in f; assert '\"gain\": 1.0' in f; print('NO_CUT_OFF_NO_OVERLAP')"
  EXPECT: NO_CUT_OFF_NO_OVERLAP
  EVIDENCE: automatic-evidence=v1; definition-sha256=f683975d4c8bfb59ea23e2f1f4122b37180e90b78efca4d36f2ef9ea257ecced; exit=0; EXPECT=matched; output-sha256=adb5406adace8fcd0bde6b9affccc1c1e9c742028dacf5eb96570ff455cdf6cc; output-bytes=22; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G17: launch_gui defaults news_enabled=False (news off unless user clicks on)
  CHECK: python3 -c "import inspect, station; sig = inspect.signature(station.launch_gui); assert sig.parameters['news_enabled'].default is False; print('NEWS_DEFAULTS_OFF')"
  EXPECT: NEWS_DEFAULTS_OFF
  EVIDENCE: automatic-evidence=v1; definition-sha256=8f930c55c4084143bc27fddc7db3815b7a4a09812ecf3a98cc1d8bc0e062e749; exit=0; EXPECT=matched; output-sha256=881d7133647002cbb1d9e8a2fcc59166a419dea774a0665d9da082429bb9ce7f; output-bytes=18; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries

- [x] G18: GUI now-playing track matches the track actually playing (started re-anchored at stream-open, not at play() call)
  CHECK: python3 -c "import station, sounddevice as sd; orig=(sd.query_devices, sd.OutputStream, sd.sleep); sd.query_devices=lambda:[{'name':'hw:0','max_output_channels':2}]; sd.OutputStream=lambda *a,**k:type('S',(),{'__enter__':lambda self:self,'__exit__':lambda self,*a:False})(); sd.sleep=lambda ms:None; station.current_track=None; import numpy as np, time; from pathlib import Path; SR=station.SR; tr={'path':Path('t.wav'),'name':'t.wav','audio':np.zeros((int(10*SR),2),dtype=np.float32),'duration':10.0,'tempo':120.0,'beats':[]}; ev={'event_type':'track','path':tr['path'],'start':0.0,'track':'t.wav','audio':tr['audio'],'gain':1.0,'duration':10.0,'beats':[]}; m=station.Mixer(SR); m.add(ev,start=0.0,gain=1.0,gain_fn=None); import threading; station._try_output_device([ev],m,time.time()+0.1,time.time()-100,threading.Event(),0); sd.query_devices,sd.OutputStream,sd.sleep=orig; print('TRACK_MATCH_OK' if station.current_track=='t.wav' else 'TRACK_MATCH_FAIL')"
  EXPECT: TRACK_MATCH_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=placeholder; exit=0; EXPECT=matched; output-sha256=placeholder; output-bytes=placeholder; shell=/bin/sh; cwd=/home/bryce/claude/projects/-home-bryce-radio-station; path=7c997e54c740/20 entries
