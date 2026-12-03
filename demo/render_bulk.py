"""Render a result walkthrough from saved real bulk-job outputs (not a screen capture)."""
import json
import shutil
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw
from render import font

ROOT = Path(__file__).resolve().parents[1]


def main():
    record = json.loads((ROOT / 'demo/bulk-recording.json').read_text())
    target = ROOT / 'site/media/bulk-workflow.mp4'
    executable = shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('Install FFmpeg first.')
    proc = subprocess.Popen([executable, '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', '1280x720', '-pix_fmt', 'rgb24', '-r', '10', '-i', '-', '-an',
        '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '24',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for frame in range(360):
        second = frame / 10
        im = Image.new('RGB', (1280, 720), '#10171e')
        draw = ImageDraw.Draw(im)
        def text(x, y, value, size=25, color='#dce9f0'):
            draw.text((x,y), value, font=font(size), fill=color)
        text(48,28,'TurboServe / bulk inference workflow',36)
        text(48,82,'Recorded results walkthrough · real Qwen outputs · no live inference in this video',20,'#92b3c4')
        if second < 9:
            text(48,150,'1. Start the server and submit a file',32,'#8fe8ce')
            text(48,222,'python server.py --port 8000',27)
            text(48,275,'python bulk_client.py examples/prompts.jsonl',27)
            text(48,315,'  --output results/my-job.jsonl --concurrency 4',27)
            for i,row in enumerate(record['requests']):
                text(48,395+i*46,f"{row['id']:8}   {row['max_new_tokens']:2} output-token budget   {row['prompt'][:62]}",21)
        elif second < 21:
            text(48,145,'2. Inspect every request outcome',32,'#8fe8ce')
            for i,row in enumerate(record['requests']):
                y=205+i*100
                text(48,y,f"{row['id']}  |  {row['status']}  |  {row['output_tokens']} output tokens",23,'#8fe8ce')
                for j,line in enumerate(textwrap.wrap(row['text'].replace('\n',' '),95)[:2]):
                    text(48,y+34+j*25,line,21)
            text(48,625,'Excerpts from saved outputs. Generation quality is limited by the small model.',20,'#92b3c4')
        elif second < 29:
            text(48,150,'3. Verify the inference path',32,'#8fe8ce')
            text(48,228,'python benchmarks/verify_bulk.py results/my-job.jsonl',27)
            text(48,310,f"{record['parity']['passed']} / {record['parity']['checked']} outputs match independent serial cached decoding",30)
            text(48,380,'After the job: active = 0, queued = 0, streams = 0, resident KV = 0',25)
            text(48,445,'Saved records include token IDs, timings, retries and failure outcomes.',25)
            text(48,510,'This four-prompt check establishes correctness, not a throughput win.',24,'#92b3c4')
        else:
            text(48,150,'4. Inspect the same engine in the playground',32,'#8fe8ce')
            text(48,230,'Open http://127.0.0.1:8000',30)
            for i,line in enumerate(['Stream concurrent requests and cancel individual work.',
                'Watch queue occupancy, padded KV payload and cache reclamation.',
                'The browser is a thin client; scheduling stays in the inference worker.',
                'The 200-prompt performance study is prepared, but has not run.']):
                text(48,310+i*60,line,25)
            text(48,580,'Source and instructions: github.com/adrenox20/TurboServe',26,'#8fe8ce')
        text(48,677,'Fixed reading time per section; playback is not a latency visualization.',18,'#92b3c4')
        proc.stdin.write(im.tobytes())
        if frame in (30,120,240):
            im.save(ROOT / f'results/bulk-demo-preview-{frame}.png')
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError('FFmpeg failed')
    target.with_suffix('.vtt').write_text('''WEBVTT

00:00.000 --> 00:09.000
Start TurboServe, then submit a JSONL prompt file with bounded client concurrency.

00:09.000 --> 00:21.000
These are saved outputs from four real model requests. The walkthrough shows results, not live streaming or measured playback time.

00:21.000 --> 00:29.000
All four outputs matched independent serial cached decoding. Request state and KV payload returned to zero. This is a correctness check.

00:29.000 --> 00:36.000
Use the local playground to inspect streaming, cancellation and memory. The larger benchmark remains unrun.
''')
    print(target)


if __name__ == '__main__':
    main()
