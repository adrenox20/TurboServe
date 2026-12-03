'use strict';
const $ = id => document.getElementById(id);
const requests = new Set();
let connections = 0; // Leave an HTTP/1 connection available for status and cancellation.
const terminal = new Set(['eos', 'length', 'cancelled', 'error', 'rejected']);
function render(r) {
    r.stateNode.textContent = r.state;
    r.output.textContent = r.text || (terminal.has(r.state) ? 'No output tokens.' : 'Waiting for output…');
    r.details.textContent = `${r.tokens} / ${r.limit} output tokens${r.first ? ` · first token ${(r.first / 1000).toFixed(2)} s` : ''}${r.end ? ` · elapsed ${((r.end-r.start)/1000).toFixed(2)} s` : ''}${r.id ? ` · ${r.id.slice(0,8)}` : ''}`;
    r.cancel.disabled = terminal.has(r.state) || r.cancelling;
    r.cancel.textContent = r.cancelling ? 'Cancelling…' : 'Cancel';
}
async function cancel(r) {
    r.cancelling = true; render(r);
    if (!r.id) return; // Headers may still be waiting for the inference worker.
    try {
        const response = await fetch(`/requests/${encodeURIComponent(r.id)}`, {method:'DELETE'});
        if (!response.ok && response.status !== 404) throw new Error('Cancellation failed');
    } catch (error) { r.message.textContent = error.message; r.cancelling = false; render(r); }
}
async function submit(prompt, limit) {
    if (requests.size >= 40) { alert('Clear finished requests before adding more (40 cards maximum).'); return; }
    const card = document.createElement('article');
    card.innerHTML = '<div class="request-head"><h3></h3><span class="badge"></span></div><p class="output"></p><p class="details"></p><p class="error" role="status"></p><button class="secondary" type="button">Cancel</button>';
    card.querySelector('h3').textContent = prompt;
    const r = {id:null, state:'submitting', tokens:0, text:'', limit, start:performance.now(), card,
        stateNode:card.querySelector('.badge'), output:card.querySelector('.output'), details:card.querySelector('.details'), message:card.querySelector('.error'), cancel:card.querySelector('button')};
    requests.add(r); $('requests').prepend(card); $('empty').hidden=true; $('count').textContent=requests.size;
    r.cancel.onclick=()=>cancel(r); render(r);
    let reader, acquired = false;
    try {
        while (connections >= 5) {
            r.state = "waiting in browser"; render(r);
            if (r.cancelling) { r.state="cancelled"; r.end=performance.now(); r.cancelling=false; render(r); return; }
            await new Promise(resolve=>setTimeout(resolve,100));
        }
        connections++; acquired=true;
        const response = await fetch('/generate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt,max_new_tokens:limit})});
        if (!response.ok) { r.state=response.status===429?'rejected':'error'; throw new Error((await response.json()).error || `HTTP ${response.status}`); }
        r.id=response.headers.get('X-Request-ID'); r.state='accepted'; render(r);
        if (r.cancelling) void cancel(r);
        reader=response.body.getReader(); const decoder=new TextDecoder(); let buffer='';
        function consume(line) {
            if (!line.trim()) return;
            const event=JSON.parse(line);
            if (event.token_id !== undefined) {r.tokens++; r.first ||= performance.now()-r.start; r.text=event.text; r.state='decoding';}
            if (event.finished) {r.state=event.finish_reason; r.end=performance.now(); r.cancelling=false; if(event.error)r.message.textContent=event.error;}
            render(r);
        }
        while (true) {
            const {value,done}=await reader.read();
            buffer+=decoder.decode(value,{stream:!done});
            let boundary; while((boundary=buffer.indexOf('\n'))>=0){consume(buffer.slice(0,boundary)); buffer=buffer.slice(boundary+1);}
            if(done){if(buffer.trim())consume(buffer);break;}
        }
        if(!terminal.has(r.state))throw new Error('Stream ended before completion.');
    } catch(error) {
        if(!terminal.has(r.state))r.state='error'; r.end=performance.now(); r.cancelling=false; r.message.textContent=error.message; render(r);
        if(r.id)void fetch(`/requests/${encodeURIComponent(r.id)}`,{method:'DELETE'}).catch(()=>{});
    } finally {if(acquired)connections--;if(reader){await reader.cancel().catch(()=>{}); reader.releaseLock();}}
}
$('request-form').onsubmit=event=>{event.preventDefault();const prompt=$('prompt').value.trim();if(prompt)void submit(prompt,Number($('tokens').value));};
$('example').onclick=()=>{for(const [prompt,limit] of [['Explain a KV cache in simple terms.',64],['What is a queue?',24],['Explain why batching helps inference.',64],['Name three sorting algorithms.',32],['What does greedy decoding mean?',48],['Describe CPU memory in one sentence.',24]])void submit(prompt,limit);};
$('clear').onclick=()=>{for(const r of requests)if(terminal.has(r.state)){r.card.remove();requests.delete(r);}$('count').textContent=requests.size;$('empty').hidden=requests.size>0;};
async function poll(){
    try {
        const response=await fetch('/status',{signal:AbortSignal.timeout(15000)});if(!response.ok)throw new Error('Server unavailable');
        const status=await response.json(),m=status.metrics;
        $('connection').textContent='Connected · CPU';$('active').textContent=`${m.active} / ${status.limits.active}`;$('queued').textContent=`${m.queued} / ${status.limits.queued}`;
        $('memory').textContent=`${(m.kv_bytes/1048576).toFixed(2)} MiB`;
        $('padding').textContent=m.allocated_token_slots?`${((1-m.cached_tokens/m.allocated_token_slots)*100).toFixed(1)}%`:'0%';
        $('config').textContent=`${status.model} · ${status.policy} batching · ${status.prefill_chunk_size?`${status.prefill_chunk_size}-token prefill chunks`:'full prefill'}`;
        $('counters').textContent=`${m.completed} completed · ${m.cancelled} cancelled · ${m.rejected} rejected · ${m.failed} failed`;
        for(const r of requests){const state=status.requests.find(x=>x.request_id===r.id);if(state&&!terminal.has(r.state)){r.state=state.state;render(r);}}
    }catch(error){$('connection').textContent='Disconnected / status delayed';for(const id of ['active','queued','memory','padding'])$(id).textContent='—';}
    finally{setTimeout(poll,700);}
}
void poll();
