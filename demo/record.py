"""Record real CPU inference; run from repository root with the pinned environment."""
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from baseline import MODEL, REVISION
from turboserve import Engine

def main():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    stops = model.generation_config.eos_token_id
    engine = Engine(model, max_batch_size=2, max_queue_size=8, stop_ids=stops if isinstance(stops, list) else [stops])
    requests = [dict(id='A',
        prompt='What is a queue?',
        budget=12,
        arrival=0),
        dict(id='B',
        prompt='Explain why computers use a cache.',
        budget=24,
        arrival=0),
        dict(id='C',
        prompt='Name a primary color.',
        budget=8,
        arrival=2),
        dict(id='D',
        prompt='Say hello.',
        budget=4,
        arrival=5)]
    tokens = {r['id']: [] for r in requests}
    status = {r['id']: 'not arrived' for r in requests}
    frames = []
    start = time.perf_counter()
    tick = 0
    while tick < 40:
        actions = []
        for r in requests:
            if r['arrival'] == tick:
                ids = tokenizer.apply_chat_template([{'role': 'user',
                    'content': r['prompt']}],
                    add_generation_prompt=True,
                    return_tensors='pt')
                engine.submit(r['id'], ids[0].tolist(), r['budget'])
                status[r['id']] = 'submitted'
                actions.append(f"{r['id']} arrives")
        if tick == 4:
            assert engine.cancel('B')
            status['B'] = 'cancelled'
            actions.append('B cancelled; its KV row released')
        if not engine.has_work and tick > 5:
            break
        before = time.perf_counter()
        events = engine.step()
        duration = time.perf_counter() - before
        for event in events:
            name = event['request_id']
            tokens[name].append(event['token_id'])
            status[name] = event['finish_reason'] if event['finished'] else 'generating'
        frames.append(dict(tick=tick,
            elapsed_seconds=time.perf_counter() - start,
            step_seconds=duration,
            actions=actions,
            events=events,
            active=engine.active_count,
            queued=engine.queued_count,
            cache=engine.cache_stats,
            status=dict(status),
            outputs={k: tokenizer.decode(v,
            skip_special_tokens=True) for k,
            v in tokens.items()}))
        tick += 1
    recording = dict(kind='recorded_real_inference_event_replay',
        model=MODEL,
        revision=REVISION,
        device='cpu',
        dtype='float32',
        torch=torch.__version__,
        transformers=transformers.__version__,
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        requests=requests,
        frames=frames,
        trace=engine.trace,
        token_ids=tokens,
        total_seconds=time.perf_counter() - start)
    path = Path(__file__).with_name('recording.json')
    path.write_text(json.dumps(recording, indent=2) + '\n')
    print(f'Recorded {len(frames)} steps to {path}', flush=True)
if __name__ == '__main__':
    main()
