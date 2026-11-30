"""Render a disclosed, slowed event replay from actual inference and benchmark JSON."""
import json
from pathlib import Path
import subprocess
import shutil
import os
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'

def font(n):
    try:
        return ImageFont.truetype(FONT, n)
    except OSError:
        try:
            return ImageFont.truetype('DejaVuSans.ttf', n)
        except OSError:
            return ImageFont.load_default(size=n)

def main():
    rec = json.loads((ROOT / 'demo/recording.json').read_text())
    bench = json.loads((ROOT / 'site/data/benchmark.json').read_text())
    target = ROOT / 'site/media'
    target.mkdir(parents=True, exist_ok=True)
    duration = 80
    fps = 10
    executable = os.environ.get('FFMPEG') or shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('Install FFmpeg on PATH or set FFMPEG to its executable.')
    proc = subprocess.Popen([executable,
        '-y',
        '-f',
        'rawvideo',
        '-vcodec',
        'rawvideo',
        '-s',
        '1280x720',
        '-pix_fmt',
        'rgb24',
        '-r',
        str(fps),
        '-i',
        '-',
        '-an',
        '-c:v',
        'libx264',
        '-threads',
        '2',
        '-preset',
        'fast',
        '-crf',
        '25',
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        str(target / 'turboserve-demo.mp4')],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL)

    def draw_frame(second):
        im = Image.new('RGB', (1280, 720), '#0b1220')
        d = ImageDraw.Draw(im)

        def text(x, y, s, n=26, color='#e5edf9'):
            d.text((x, y), str(s), font=font(n), fill=color)
        text(48, 30, 'TurboServe / real inference replay', 38)
        subtitle = 'CPU · Qwen2.5-0.5B-Instruct · ' + ('continuous batching · batch limit 2' if second < 62 else 'separate controlled benchmark')
        text(48, 82, subtitle, 23, '#8fa7c4')
        if second < 10:
            text(48, 158, 'Four arrivals. Two active slots. One cancellation.', 34)
            for j, line in enumerate(['This is an event replay recorded from the real model,',
                'not a screen capture or a synthetic scheduler animation.',
                f"Actual recorded inference: {rec['total_seconds']:.2f} seconds.",
                'Playback is slowed to explain each state; no audio track.',
                'A and B start together. C queues. B is cancelled. D arrives.']):
                text(48, 232 + j * 57, line, 27)
        elif second < 62:
            idx = min(len(rec['frames']) - 1, int((second - 10) / 52 * len(rec['frames'])))
            f = rec['frames'][idx]
            text(48, 135, f"Step {f['tick'] + 1}  /  actual elapsed {f['elapsed_seconds']:.2f}s", 30)
            text(48,
                180,
                f"Active {f['active']}/2     Waiting {f['queued']}     KV payload {f['cache']['kv_bytes'] / 1048576:.2f} MiB",
                25,
                '#6de0be')
            text(48,
                220,
                ' · '.join(f['actions']) or 'Decode active requests; admit queued work when a slot opens',
                23,
                '#f5cf83')
            for i, r in enumerate(rec['requests']):
                y = 274 + i * 88
                d.rounded_rectangle((42, y - 8, 1238, y + 72), radius=12, fill='#162338')
                text(60, y, f"{r['id']} / {f['status'][r['id']]}", 22, '#6de0be')
                out = f['outputs'][r['id']].replace('\n', ' ')
                text(320, y, r['prompt'], 20, '#8fa7c4')
                text(320, y + 31, out[:79] + '…' if len(out) > 79 else out or 'Waiting for first token', 24)
            text(48,
                644,
                f"Last step: {f['step_seconds'] * 1000:.1f} ms. KV is dense padded cache, not paged attention.",
                21,
                '#8fa7c4')
        else:
            text(48, 145, 'Measured comparison / same CPU workload', 34)
            text(48, 205, 'Median generated tokens / second · 6 requests × 3 repeats', 25, '#8fa7c4')
            maximum = max((r['throughput_tokens_per_s'] for r in bench['results']))
            for i, r in enumerate(bench['results']):
                y = 265 + i * 84
                text(48, y, r['label'], 25)
                width = int(520 * r['throughput_tokens_per_s'] / maximum)
                d.rounded_rectangle((330, y, 330 + width, y + 30), radius=6, fill='#39bfa0')
                text(880, y, f"{r['throughput_tokens_per_s']:.2f} tok/s", 26, '#6de0be')
                text(330,
                    y + 37,
                    f"Observed range: {r['throughput_range'][0]:.2f}–{r['throughput_range'][1]:.2f} tok/s",
                    20,
                    '#8fa7c4')
            text(48, 524, 'Cached serial / fixed / continuous · batch caps 1 / 4 / 4', 23, '#8fa7c4')
            text(48, 570, 'Small CPU workload. Results are workload-specific; batching may be slower.', 24)
            text(48, 615, 'Source, raw samples, model revision and reproduction commands are included.', 22, '#8fa7c4')
        text(48, 684, f'{second:02d} / {duration}s  ·  Recorded event replay; playback timing is scaled', 17, '#6f86a4')
        return im
    for second in range(duration):
        pixels = draw_frame(second).tobytes()
        for _ in range(fps):
            proc.stdin.write(pixels)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('ffmpeg failed')
    draw_frame(30).save(target / 'demo-poster.png')
    draw_frame(70).save(target / 'demo-benchmark.png')
    captions = [(0,
        10,
        'Recorded real CPU inference. This is a slowed event replay, not a screen capture.'),
        (10,
        23,
        'Two requests begin together. A third request arrives while both slots are occupied.'),
        (23,
        45,
        'Request B is cancelled. Its cache row is released and queued work can enter.'),
        (45,
        62,
        'The remaining requests complete. Displayed text is actual greedy model output.'),
        (62,
        80,
        'Measured CPU comparison comes from the accompanying benchmark JSON. Results depend on workload and hardware.')]

    def stamp(s):
        return f'00:{s // 60:02d}:{s % 60:02d}.000'
    (target / 'turboserve-demo.vtt').write_text('WEBVTT\n\n' + '\n\n'.join((f'{stamp(a)} --> {stamp(b)}\n{t}' for a,
        b,
        t in captions)) + '\n')
    print(target / 'turboserve-demo.mp4')
if __name__ == '__main__':
    main()
