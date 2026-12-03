# Recorded inference demo

The 80-second MP4 replays events recorded from real CPU inference. It is not a screen capture. Playback is slowed for readability and has no audio; WebVTT captions are supplied. The first ten seconds introduce the experiment, seconds 10–62 replay recorded states, and the final section compares the separate controlled benchmark. The recording uses two active slots; benchmark fixed and continuous modes use four.

recording.json includes actual outputs, token IDs, per-step wall times, request actions, resident KV payload snapshots and the scheduler trace. Arrivals happen at specified step boundaries. B is cancelled before step five. Model loading is excluded from elapsed time; tokenization and request handling are included. These elapsed times illustrate this recording rather than controlled performance results.

From the repository root, after installing the main requirements:

    HF_HOME="$PWD/.cache/huggingface" python demo/record.py
    python -m pip install -r demo/requirements.txt
    python demo/render.py

Install FFmpeg separately on PATH or set FFMPEG to its executable. The renderer uses Arial, DejaVu Sans, or Pillow's bundled font. It reads site/data/benchmark.json, so run the documented benchmark first. Outputs are site/media/turboserve-demo.mp4, turboserve-demo.vtt and two preview PNGs.

Re-running overwrites artifacts with new observations. Preserve the recording, benchmark JSON and rendered video together when sharing results.

## Bulk workflow walkthrough

`bulk-recording.json` contains four real HTTP results and serial-token verification from the clean-install check. `python demo/render_bulk.py` renders these into `site/media/bulk-workflow.mp4` and captions. Install `demo/requirements.txt` and FFmpeg first. The 36-second video uses fixed reading time per section and excerpts long outputs. It is a result walkthrough, not a screen capture, token-timing replay or throughput experiment. The original scheduler recording remains available separately.
