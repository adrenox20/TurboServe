'use strict';
const $=id=>document.getElementById(id);
let tick, rows;
function reset(){tick=0;rows=[{id:'A',limit:2,prompt:'Say hello'},{id:'B',limit:5,prompt:'Explain a queue'},{id:'C',limit:3,prompt:'Name a colour'}].map(r=>({...r,state:'queued',tokens:0}));$('explanation').textContent='A and B enter first. C waits for a slot.';render();}
function render(){
    const active=rows.filter(r=>r.state==='decoding').length,queued=rows.filter(r=>r.state==='queued').length;
    $('active').textContent=`${active} / 2`;$('queued').textContent=queued;$('cache').textContent=active?'Rows retained':'Empty';$('step').textContent=tick;
    $('advance').textContent=tick?'Next decode step':'Start walkthrough';$('advance').disabled=!active&&!queued;
    $('requests').replaceChildren();
    for(const row of rows){const card=document.createElement('article');card.innerHTML='<div class="request-head"><h3></h3><span class="badge"></span></div><p class="output"></p><p class="details"></p><button class="secondary">Cancel</button>';
        card.querySelector('h3').textContent=`${row.id} · ${row.prompt}`;card.querySelector('.badge').textContent=row.state;
        card.querySelector('.output').textContent=row.tokens?Array.from({length:row.tokens},(_,i)=>`[${row.id}${i+1}]`).join(' '):'No output events yet.';
        card.querySelector('.details').textContent=`${row.tokens} / ${row.limit} illustrative tokens`;
        const cancel=card.querySelector('button');cancel.disabled=!['queued','decoding'].includes(row.state);cancel.onclick=()=>{row.state='cancelled';$('explanation').textContent=`${row.id} cancelled. Its queue entry or cache row is removed; admission resumes on the next step.`;render();};$('requests').append(card);
    }
}
$('advance').onclick=()=>{
    // Admission uses capacity at the start of a step, as in Engine.step().
    const capacity=2-rows.filter(r=>r.state==='decoding').length;
    const arrivals=rows.filter(r=>r.state==='queued').slice(0,capacity);
    for(const row of arrivals)row.state='decoding';
    tick++;
    for(const row of rows.filter(r=>r.state==='decoding')){row.tokens++;if(row.tokens===row.limit)row.state='finished';}
    $('explanation').textContent=arrivals.length?`${arrivals.map(r=>r.id).join(', ')} admitted: prompt prefill produces the first output event. Existing rows take a cached decode step. Finished rows are removed.`:'Active requests reuse their KV cache for the next token. Any slot released now can admit a waiting request on the next step.';render();
};
$('reset').onclick=reset;reset();
