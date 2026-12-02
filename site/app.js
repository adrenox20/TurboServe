'use strict';
const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
let timer = null, tick = 0, schedules = [], requests = [];
const labels = { serial: 'Serial', fixed: 'Fixed batch', continuous: 'Continuous batch' };
function workload() {
    const lengths = { mixed: [3, 9, 2, 7, 4, 2, 8, 3], equal: [5, 5, 5, 5, 5, 5, 5, 5], longtail: [2, 14, 2, 3, 2, 3, 2, 2] }[$('lengths').value];
    return lengths.map((length, id) => ({ id, length, arrival: $('arrival').value === 'burst' ? 0 : id * 2 }));
}
function simulate(mode, capacity, items) {
    const pending = items.map(r => ({ ...r, remaining: r.length }));
    const count = mode === 'serial' ? 1 : capacity;
    const slots = Array(count).fill(null), timeline = [], finished = [];
    let step = 0;
    while (pending.length || slots.some(Boolean)) {
        if (mode !== 'fixed' || slots.every(r => !r)) {
            for (let s = 0; s < count; s++)
                if (!slots[s] && pending.length && pending[0].arrival <= step)
                    slots[s] = pending.shift();
        }
        timeline.push(slots.map(r => r ? r.id : null));
        slots.forEach((r, s) => { if (r && --r.remaining === 0) {
            finished.push({ id: r.id, latency: step + 1 - r.arrival });
            slots[s] = null;
        } });
        step++;
        if (step > 500)
            throw new Error('Simulation did not converge');
    }
    const used = items.reduce((sum, r) => sum + r.length, 0);
    return { mode, count, timeline, steps: step, utilization: used / (step * count), meanLatency: finished.reduce((sum, r) => sum + r.latency, 0) / finished.length };
}
function renderSimulation() {
    stop();
    tick = 0;
    requests = workload();
    const capacity = Number($('slots').value);
    $('slots-value').value = capacity;
    schedules = ['serial', 'fixed', 'continuous'].map(mode => simulate(mode, capacity, requests));
    const max = Math.max(...schedules.map(s => s.steps));
    $('schedulers').innerHTML = schedules.map(s => `<div class="scheduler"><div class="scheduler-heading"><h3>${labels[s.mode]}</h3><span>${s.steps} steps · ${Math.round(s.utilization * 100)}% slot utilization</span></div>${Array.from({ length: s.count }, (_, row) => `<div class="schedule-track" role="img" aria-label="${labels[s.mode]}, slot ${row + 1}; ${s.steps} total steps">${Array.from({ length: max }, (_, col) => { const id = s.timeline[col]?.[row]; const active = id !== null && id !== undefined; return `<span class="schedule-cell ${active ? 'active request-' + id : ''}" data-step="${col}" title="Step ${col + 1}, slot ${row + 1}: ${active ? 'request R' + (id + 1) : col < s.steps ? 'idle' : 'finished'}"></span>`; }).join('')}</div>`).join('')}<div class="schedule-axis"><span>0</span><span>${max} simulated decode steps →</span></div></div>`).join('');
    const fixed = schedules[1], continuous = schedules[2], saved = fixed.steps - continuous.steps;
    $('lab-insight').innerHTML = saved > 0 ? `<strong>${saved} fewer steps than fixed batching in this toy workload.</strong> Continuous scheduling reuses a slot as soon as a request finishes. These step counts are illustrative, not measured speedups.` : `<strong>These policies finish in the same number of steps for this workload.</strong> Continuous scheduling helps when request lengths and arrivals leave reusable gaps. These are simulated steps, not measured timings.`;
    $('workload-table').innerHTML = `<table><caption>Simulation inputs (8 requests)</caption><thead><tr><th scope="col">Request</th><th scope="col">Arrival step</th><th scope="col">Output tokens</th></tr></thead><tbody>${requests.map(r => `<tr><th scope="row">R${r.id + 1}</th><td>${r.arrival}</td><td>${r.length}</td></tr>`).join('')}</tbody></table>`;
    $('step-label').textContent = 'Full comparison shown · press play to animate';
}
function stop() { if (timer)
    clearInterval(timer); timer = null; $('play').textContent = '▶ Play simulation'; }
function updateTick() { document.querySelectorAll('.schedule-cell').forEach(cell => cell.classList.toggle('future', Number(cell.dataset.step) >= tick)); $('step-label').textContent = `Step ${tick} of ${Math.max(...schedules.map(s => s.steps))}`; }
$('play').addEventListener('click', () => { if (timer) {
    stop();
    $('play').textContent = '▶ Resume simulation';
    return;
} const max = Math.max(...schedules.map(s => s.steps)); if (tick >= max)
    tick = 0; $('play').textContent = 'Ⅱ Pause simulation'; updateTick(); timer = setInterval(() => { tick++; updateTick(); if (tick >= max) {
    stop();
    $('play').textContent = '↻ Replay simulation';
    $('step-label').textContent = `Complete · ${max} steps shown`;
} }, 180); });
$('reset').addEventListener('click', () => { stop(); tick = 0; updateTick(); $('step-label').textContent = 'Step 0 · ready to run'; });
['arrival', 'lengths', 'slots'].forEach(id => $(id).addEventListener('input', renderSimulation));
let cachePhase = 0;
const cacheStates = [{ blocks: [0, 0, 0, 0, 1, 1, 1, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null], note: 'R1 owns 4 blocks. R2 owns 3. The remaining 17 blocks are free.' }, { blocks: [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, null, null, null, null, null, null, null, null, null, null, null, null], note: 'R3 arrives and receives 5 free blocks. Existing ownership stays unchanged.' }, { blocks: [null, null, null, null, 1, 1, 1, 2, 2, 2, 2, 2, null, null, null, null, null, null, null, null, null, null, null, null], note: 'R1 finishes. Its 4 blocks return to the free pool.' }, { blocks: [0, 0, 0, null, 1, 1, 1, 2, 2, 2, 2, 2, null, null, null, null, null, null, null, null, null, null, null, null], note: 'A new request reuses 3 released blocks. Physical blocks can be recycled.' }];
function renderCache() { const state = cacheStates[cachePhase]; $('cache-grid').innerHTML = state.blocks.map((owner, i) => `<div class="cache-block ${owner === null ? '' : 'allocated-' + owner}" title="Block ${i}: ${owner === null ? 'free' : 'owned by request ' + (owner + 1)}">${owner === null ? String(i).padStart(2, '0') : 'R' + (owner + 1)}</div>`).join(''); $('cache-count').textContent = `${state.blocks.filter(v => v !== null).length} / 24 allocated`; $('cache-state').textContent = state.note; }
$('cache-cycle').addEventListener('click', () => { cachePhase = (cachePhase + 1) % cacheStates.length; renderCache(); });
function numeric(value, digits = 1) { return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—'; }
function renderPending(message) { $('pilot-result-status').textContent = 'Awaiting measured results'; $('benchmark-content').innerHTML = `<div class="benchmark-pending"><h3>No measurements to display yet.</h3><p>${escapeHTML(message || 'Run the benchmark and save its output to the published data artifact. No example performance numbers are substituted here.')}</p></div>`; }
async function loadBenchmark() {
    try {
        const response = await fetch('data/benchmark.json', { cache: 'no-store' });
        if (!response.ok)
            throw new Error('Artifact unavailable');
        const data = await response.json();
        if (data.status !== 'measured' || !Array.isArray(data.results) || !data.results.length) {
            renderPending(data.message);
            return;
        }
        const rows = [...data.results].sort((a, b) => ['serial', 'fixed', 'continuous'].indexOf(a.mode) - ['serial', 'fixed', 'continuous'].indexOf(b.mode));
        const env = data.environment || {}, work = data.workload || {}, max = Math.max(...rows.map(r => Number(r.throughput_tokens_per_s) || 0), 1);
        $('pilot-result-status').textContent = 'Measured benchmark · ' + (data.generated_at ? new Date(data.generated_at).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) : 'saved artifact');
        $('benchmark-content').innerHTML = `<div class="environment"><div><span>Device</span>${escapeHTML(env.device || 'Not recorded')}</div><div><span>Model</span>${escapeHTML(env.model || 'Not recorded')}</div><div><span>Runtime</span>${escapeHTML(env.runtime || 'Not recorded')}</div><div><span>Workload</span>${escapeHTML(work.requests ?? '—')} requests · seed ${escapeHTML(work.seed ?? '—')}</div></div><div class="benchmark-grid">${rows.map(r => `<article class="metric-card ${r.mode === 'continuous' ? 'highlight' : ''}"><h3>${escapeHTML(r.label || labels[r.mode] || r.mode)}</h3><div><div class="big-number">${numeric(r.throughput_tokens_per_s)}</div><div class="unit">median output tokens / second</div>${Array.isArray(r.throughput_range) ? `<p>Observed range: ${numeric(r.throughput_range[0])}–${numeric(r.throughput_range[1])} tok/s</p>` : ''}</div><div><p>Mean latency <strong>${numeric(r.mean_latency_ms)} ms</strong></p><p>P95 latency <strong>${numeric(r.p95_latency_ms)} ms</strong></p><p>Median total time <strong>${numeric(r.total_time_s, 2)} s</strong></p>${r.p50_ttft_ms !== undefined ? `<p>P50 TTFT <strong>${numeric(r.p50_ttft_ms)} ms</strong></p>` : ''}</div></article>`).join('')}</div><div class="chart"><h3>Output throughput <small style="font:11px 'DM Sans';color:var(--muted)">· higher is better</small></h3>${rows.map(r => `<div class="bar-row"><span>${escapeHTML(r.label || labels[r.mode] || r.mode)}</span><div class="bar-bg"><div class="bar" style="width:${Math.max(0, Math.min(100, (Number(r.throughput_tokens_per_s) || 0) / max * 100))}%" role="img" aria-label="${escapeHTML(r.label || labels[r.mode] || r.mode)}: ${numeric(r.throughput_tokens_per_s)} output tokens per second"></div></div><span class="bar-value">${numeric(r.throughput_tokens_per_s)} tok/s</span></div>`).join('')}</div><p class="benchmark-notes">Latency statistics describe this ${escapeHTML(work.requests ?? 'recorded')}-request workload. Small-sample percentiles are descriptive and should not be treated as stable production estimates.</p>${(data.notes || []).map(note => `<p class="benchmark-notes">${escapeHTML(note)}</p>`).join('')}${data.tests ? `<div class="test-status"><strong>Validation: ${escapeHTML(data.tests.passed ?? '—')} / ${escapeHTML(data.tests.total ?? '—')} checks passed.</strong> ${escapeHTML(data.tests.summary || '')}</div>` : ''}<p class="benchmark-notes" style="margin-top:20px"><a class="text-link" href="data/benchmark.json" download>Download benchmark JSON ↗</a> &nbsp; <a class="text-link" href="data/requests.jsonl" download>Download request records ↗</a></p>`;
    }
    catch (error) {
        renderPending(location.protocol === 'file:' ? 'Open this site through a local web server so the browser can load the saved measurements. From the repository, run: python -m http.server 8080 --directory site, then visit http://localhost:8080.' : 'The saved benchmark artifact could not be loaded. Reload the page or inspect the raw data link.');
    }
}
renderSimulation();
renderCache();
loadBenchmark();
