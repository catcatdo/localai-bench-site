import {useEffect,useState} from 'preact/hooks';
import {assess,availableQuants,backends,date,initial,num,scenariosFor,windowCohort,type Backend,type Catalog,type Selection} from '../lib/engine';
import Field from './Field';
const choices=(items:string[])=>items.map(value=>({label:value,value}));
function valid(c:Catalog,input:Selection):Selection {
 const d=c.devices.find(v=>v.id===input.device)||c.devices[0];
 const m=c.models.find(v=>v.slug===input.model)||c.models[0];
 const bs=backends.filter(b=>(b!=='mlx'||d.platform==='apple')&&availableQuants(m,b,c.runs).length);
 const backend=bs.includes(input.backend)?input.backend:bs[0]||'llama.cpp';
 const quants=availableQuants(m,backend,c.runs);
 const quant=quants.includes(input.quant)?input.quant:quants[0]||'';
 const scenarios=scenariosFor(backend,c.runs,m,d,quant);
 const scenario=scenarios.find(v=>v.prompt===Number(input.prompt)&&v.context===Number(input.context))||scenarios.find(v=>v.prompt===Number(input.prompt))||scenarios[0];
 return {device:d.id,model:m.slug,backend,quant,...scenario};
}
export default function Calculator({catalog:c}:{catalog:Catalog}){
 const [s,set]=useState<Selection>(()=>valid(c,initial(c)));
 useEffect(()=>{
  function restore(){
   const params=new URLSearchParams(location.search);
   const base=initial(c);
   const incoming=Object.fromEntries(Object.keys(base).filter(k=>params.has(k)).map(k=>[k,params.get(k)]));
   set(valid(c,{...base,...incoming}));
  }
  restore(); addEventListener('popstate',restore); return ()=>removeEventListener('popstate',restore);
 },[]);
 function change(p:Partial<Selection>){
  const next=valid(c,{...s,...p});
  set(next);
  const url=new URL(location.href);
  for(const [key,value] of Object.entries(next))url.searchParams.set(key,String(value));
  history.replaceState(null,'',url);
 }
 const {model:m,device:d,memory,run,fit,speed,budgetHigh,budgetLow}=assess(c,s);
 const deviceClass=(d:{chip:string;platform:string})=>d.platform+'/'+d.chip;
 const chips=[...new Map(c.devices.map(v=>[deviceClass(v),v])).values()];
 const bs=backends.filter(b=>(b!=='mlx'||d.platform==='apple')&&availableQuants(m,b,c.runs).length);
 const scenarios=scenariosFor(s.backend,c.runs,m,d,s.quant);
 const measured=!!run;
 const speedMeasured=run?.status==='ok' && run.results.gen_tps!=null;
 const memoryMeasured=run?.status==='ok'&&run.results.peak_memory_gb!=null;
 const parts=memory?[memory.weight,memory.cache,memory.overhead]:[];
 let sum=0;
 const bars=Array.from({length:48},(_,i)=>{
  const point=(i+.5)*d.memory_gb/48; sum=0;
  const index=parts.findIndex(v=>{sum+=v;return point<=sum});
  return <i key={i} class={'segment '+['weight','cache','overhead'][index]} />;
 });
 return <section class="instrument" aria-label="Hardware and model calculator">
  <div class="control-pane"><header class="instrument-head"><span class="icon-controls" aria-hidden="true">☷</span><h2>Run configuration</h2></header>
  <div class="controls-grid">
   <Field id="model" label="Language model" value={s.model} options={c.models.map(v=>({value:v.slug,label:v.name}))} change={v=>change({model:v})}/>
   <Field id="hardware" label="Hardware" value={deviceClass(d)} options={chips.map(v=>({value:deviceClass(v),label:v.chip}))} change={v=>{const members=c.devices.filter(d=>deviceClass(d)===v); change({device:(members.find(d1=>d1.memory_gb===d.memory_gb)||members[0]).id})}}/>
   <Field id="memory" label={d.platform==='apple'?'Unified memory':'Video memory'} value={d.id} options={c.devices.filter(v=>deviceClass(v)===deviceClass(d)).map(v=>({value:v.id,label:v.memory_gb+' GB · '+v.name}))} change={v=>change({device:v})}/>
   <Field id="runtime" label="Backend" value={s.backend} options={bs.length?choices(bs):[{value:'llama.cpp',label:'No cataloged runtime'}]} change={v=>change({backend:v as Backend})}/>
   <Field id="quant" label="Quantization" value={s.quant} options={s.quant?choices(availableQuants(m,s.backend,c.runs)):[{value:'',label:'No artifact listed'}]} change={v=>change({quant:v})}/>
   <Field id="context" label="Prompt / context window" value={s.prompt+'/'+s.context} options={scenarios.map(v=>({value:v.prompt+'/'+v.context,label:num(v.prompt,0)+' / '+num(v.context,0)+' · '+windowCohort(v.prompt,v.context,s.backend)}))} change={v=>change(scenarios.find(p=>p.prompt+'/'+p.context===v)!)}/>
  </div></div>
  <div class="display-pane" aria-live="polite" aria-atomic="true">
   <div class="readout-top"><span class="kicker">Configuration result</span><span class={'badge '+(measured?'measured':'estimated')}>{measured?'Measured':'Estimated'}</span></div>
   <div class="fit">{fit}</div><p class="fit-context">{m.name} · {s.quant||'Unspecified quantization'} · {s.backend}</p>
   {memory&&<div class="meter"><div class="meter-label"><span>Estimated allocation</span><strong>{num(memory.total)} GB</strong></div><div class="segments" aria-hidden="true">{bars}</div><div class="ticks"><span>0 GB</span><span>{num(d.memory_gb,0)} GB installed</span></div></div>}
   {m.attention_note&&<p class="readout-note">{m.attention_note}</p>}
   <div class="display-metrics">
    <div><small>Decode speed</small><strong>{speedMeasured?num(run!.results.gen_tps):speed?num(speed.low,0)+'–'+num(speed.high,0):'—'}{(speedMeasured||speed)&&<em> tok/s</em>}</strong><span>{speedMeasured?'Measured':speed?'Estimated · '+speed.count+' calibration points':'Awaiting calibration'}</span></div>
    <div><small>{memoryMeasured?'Peak memory':'GPU memory budget'}</small><strong>{memoryMeasured?num(run!.results.peak_memory_gb):budgetLow===budgetHigh?num(budgetHigh,0):num(budgetLow,1)+'–'+num(budgetHigh,1)}<em> GB</em></strong><span>{memoryMeasured?'Measured':d.platform==='apple'?'Estimated · 65–75% of RAM':'Rated VRAM'}</span></div>
   </div>
   <p class="readout-note">{run?'Tested '+date(run.timestamp)+' UTC · '+run.backend.name+' '+run.backend.version+(run.status==='error'?' · Run error; memory shown is estimated.':''):d.platform==='apple'?'The GPU shares memory with macOS. Its available budget varies by system.':'This fit estimate assumes full GPU residency on a single accelerator.'}</p>
  </div>
 </section>;
}
