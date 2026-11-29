export type Backend = 'llama.cpp' | 'mlx' | 'ollama';
export type GpuMemoryProfile = 'default' | 'wired-57344';
export interface Model {
  slug: string; name: string; family: string; params_b: number; active_params_b: number | null;
  architecture: string; layers: number; hidden_size: number; kv_heads: number; head_dim: number;
  attention_note?: string; kv_layers?: number; sliding_layers?: number; sliding_window?: number; max_context: number;
  license: string | null; hf_repo: string; source: string; release_date: string | null;
  quantizations?: Partial<Record<Backend,string[]>>;
}
export interface Device {
  id:string; name:string; chip:string; memory_gb:number; bandwidth_gbs:number | null;
  gpu_cores:number | null; platform:string; release_date:string | null; price_usd:number | null; source:string;
}
export interface Run {
  aggregation?:string; protocol?:number; artifact_revision?:string; notes?:string;
  measurement?:{memory:string;gpu_memory_profile?:GpuMemoryProfile;wired_limit_mb?:number|null;ollama_reported_residency_bytes?:{size:number|null;size_vram:number|null}[];comfyui_before?:string;comfyui_during?:string};
  preflight?:{metal_recommended_working_set_bytes?:number|null;services?:{comfyui?:string}}; id:string; timestamp:string; status:'ok'|'oom'|'error';
  model:{id?:string;slug?:string;name:string;sha256?:string;params_b?:number}; device:{id?:string;chip:string;memory_gb:number;os?:string};
  backend:{name:string;version:string}; quant:{name:string;bits_per_weight:number | null};
  test:{prompt_tokens:number;gen_tokens:number;context_size:number;batch:number;repeats:number;prompt_recipe?:string;prompt_sha256?:string};
  results:{gen_tps:number|null;prompt_tps:number|null;gen_tps_stdev:number|null;gen_tps_min?:number|null;gen_tps_max?:number|null;gen_tps_variation_pct?:number|null;peak_memory_gb:number|null;peak_memory_gb_max?:number|null;ttft_ms?:number|null;load_time_s?:number|null;avg_power_w?:number|null};
}
export interface Selection { model:string; device:string; backend:Backend; quant:string; prompt:number; context:number }
export interface Catalog {models:Model[];devices:Device[];runs:Run[]}
export const backends:Backend[]=['ollama','llama.cpp','mlx'];
const legacyScenarios = [
  {prompt:512,context:8192}, {prompt:4096,context:8192}, {prompt:16384,context:32768},
];
export function windowCohort(prompt:number,context:number,backend:string){
  if(context===prompt+128) return 'shared window';
  if(backend!=='llama.cpp' && legacyScenarios.some(v=>v.prompt===prompt&&v.context===context)) return 'legacy window';
  return 'custom window';
}
export function scenariosFor(backend:Backend, rows:Run[], model:Model, device:Device, quant:string) {
  const common=legacyScenarios.map(({prompt})=>({prompt,context:prompt+128}));
  const defaults=backend==='llama.cpp'?common:[...common,...legacyScenarios];
  const found=rows.filter(r=>r.backend.name===backend&&matchesModel(r,model)&&matchesDevice(r,device)&&r.quant.name===quant&&
    r.test.gen_tokens===128&&r.test.batch===1).map(r=>({prompt:r.test.prompt_tokens,context:r.test.context_size}));
  return [...new Map([...defaults,...found].map(p=>[p.prompt+'/'+p.context,p])).values()].sort((a,b)=>a.prompt-b.prompt||a.context-b.context);
}
export const approxBpw:Record<string,number>={Q2_K:3.35,Q3_K_S:3.5,Q3_K_M:3.9,Q4_K_M:4.85,Q5_K_M:5.7,Q8_0:8.5,'4bit':4.5,'8bit':8.5,MXFP4:4.25};
const positive=(n:number|null|undefined):n is number=> typeof n==='number' && Number.isFinite(n) && n>0;
export function matchesModel(r:Run,m:Model) { return (r.model.id || r.model.slug) ? (r.model.id || r.model.slug)===m.slug : r.model.name===m.name }
export function matchesDevice(r:Run,d:Device) { return r.device.id ? r.device.id===d.id : r.device.chip===d.chip && r.device.memory_gb===d.memory_gb }
export function gpuProfileLabel(r:Run) {
  switch (r.measurement?.gpu_memory_profile) {
    case 'default': return 'macOS default GPU limit';
    case 'wired-57344': return '56 GiB GPU wired limit';
  }
}
function ordinaryGpuLimit(r:Run) {
  if (r.measurement?.gpu_memory_profile) return r.measurement.gpu_memory_profile==='default';
  const model=r.model.id || r.model.slug || r.model.name.toLowerCase();
  const onTestMac=r.device.id ? r.device.id==='m4-max-64gb' : r.device.chip==='M4 Max' && r.device.memory_gb===64;
  return !(model==='gpt-oss-120b' && onTestMac);
}
export function availableQuants(model:Model,backend:Backend,runs:Run[]) {
  return [...new Set([...(model.quantizations?.[backend]||[]), ...runs.filter(r=>matchesModel(r,model)&&r.backend.name===backend).map(r=>r.quant.name)])];
}
export function selectRun(runs:Run[],model:Model,device:Device,s:Selection):Run|undefined {
  return runs.filter(r=>ordinaryGpuLimit(r)&&matchesModel(r,model)&&matchesDevice(r,device)&&r.backend.name===s.backend&&r.quant.name===s.quant&&
    r.test.context_size===s.context&&r.test.prompt_tokens===s.prompt&&r.test.gen_tokens===128&&r.test.batch===1).sort((a,b)=>b.timestamp.localeCompare(a.timestamp))[0];
}
export function footprints(m:Model,quant:string,ctx:number,bpw=approxBpw[quant]) {
  if(!positive(bpw)||!positive(m.params_b)||!positive(m.kv_heads)||!positive(m.head_dim)||!positive(m.layers)) return null;
  const weight=m.params_b*bpw/8;
  const layers=m.kv_layers??m.layers;
  const sliding=Math.min(layers,m.sliding_layers||0);
  const positions=(layers-sliding)*ctx + sliding*Math.min(ctx,m.sliding_window||ctx);
  const cache=2*positions*m.kv_heads*m.head_dim*2/1e9;
  const overhead=(weight+cache)*0.1+0.75;
  return {weight,cache,overhead,total:weight+cache+overhead};
}
// Fit a bandwidth-throughput coefficient through the origin for the same device,
// runtime, architecture and prompt regime. Observed residual extremes bound the estimate.
export function speedRange(c:Catalog,m:Model,d:Device,s:Selection,bpw:number) {
  if(!positive(d.bandwidth_gbs)||!positive(bpw))return null;
  const bandwidth=d.bandwidth_gbs;
  const grouped=new Map<string,{x:number;y:number}>();
  for(const r of [...c.runs].sort((a,b)=>a.timestamp.localeCompare(b.timestamp))) {
    if(!ordinaryGpuLimit(r)||r.status!=='ok'||!positive(r.results.gen_tps)||r.backend.name!==s.backend || !matchesDevice(r,d) ||
      r.test.prompt_tokens!==s.prompt || r.test.context_size!==s.context || r.test.batch!==1 || r.test.gen_tokens!==128)continue;
    const other=c.models.find(item=>matchesModel(r,item));
    const sampleBits=r.quant.bits_per_weight??approxBpw[r.quant.name];
    if(!other || other.architecture!==m.architecture || !positive(sampleBits) || !positive(other.active_params_b??other.params_b))continue;
    grouped.set(other.slug+'/'+r.quant.name,{x:bandwidth/((other.active_params_b??other.params_b)*sampleBits/8),y:r.results.gen_tps});
  }
  const points=[...grouped.values()];
  if(points.length<3 || !positive(m.active_params_b??m.params_b))return null;
  const fit=points.reduce((t,p)=>t+p.x*p.y,0)/points.reduce((t,p)=>t+p.x*p.x,0);
  const ratios=points.map(p=>p.y/(p.x*fit)).sort((a,b)=>a-b);
  const value=bandwidth/((m.active_params_b??m.params_b)*bpw/8)*fit;
  // Include the observed multiplicative residual envelope, including an exact fit.
  return {low:value*ratios[0],high:value*ratios.at(-1)!,count:points.length};
}
export function assess(c:Catalog,s:Selection) {
  const model=c.models.find(m=>m.slug===s.model)!;
  const device=c.devices.find(d=>d.id===s.device)!;
  const run=selectRun(c.runs,model,device,s);
  const bpw=run?.quant.bits_per_weight??approxBpw[s.quant];
  const memory=footprints(model,s.quant,s.context,bpw);
  const apple=device.platform==='apple';
  const budgetLow=device.memory_gb*(apple?0.65:1);
  const budgetHigh=device.memory_gb*(apple?0.75:1);
  const eligible=!positive(model.max_context)||s.prompt+128<=model.max_context && s.context<=model.max_context;
  const fit=run?.status==='ok'?'Ran successfully':run?.status==='oom'?'Did not fit':run?.status==='error'?'Run error':!eligible?'Beyond model context':!memory?'Memory unknown':memory.total>budgetHigh?'Exceeds GPU budget':memory.total>budgetLow?'Near the limit':'Fits GPU budget';
  const speed=eligible && (!run || run.status==='error') && memory && memory.total<=budgetHigh ? speedRange(c,model,device,s,bpw):null;
  return {model,device,run,memory,budgetLow,budgetHigh,eligible,fit,speed};
}
export function initial(c:Catalog,model?:Model,device?:Device):Selection {
  const d=device||c.devices.find(v=>v.id==='m4-max-64gb')||c.devices[0];
  const rows=c.runs.filter(r=>ordinaryGpuLimit(r)&&matchesDevice(r,d)&&(!model||matchesModel(r,model))&&r.test.gen_tokens===128&&r.test.batch===1).sort((a,b)=>b.timestamp.localeCompare(a.timestamp));
  const run=rows.find(r=>c.models.some(m=>matchesModel(r,m)));
  const m=model||(run&&c.models.find(v=>matchesModel(run,v)))||c.models.find(v=>v.slug==='qwen3-32b')||c.models[0];
  const b=run?.backend.name as Backend ||backends.find(b=>(b!=='mlx'||d.platform==='apple')&&availableQuants(m,b,c.runs).length)||'llama.cpp';
  return {device:d.id,model:m.slug,backend:b,quant:run?.quant.name||availableQuants(m,b,c.runs)[0]||'Q4_K_M',prompt:run?.test.prompt_tokens||512,context:run?.test.context_size||640};
}
export const num=(n:number|null|undefined,digits=1)=>Number.isFinite(n)?Number(n).toLocaleString('en-US',{maximumFractionDigits:digits,minimumFractionDigits:digits}):'—';
export const date=(s:string)=>s.slice(0,10);
export const hrefFor=(s:Selection)=>'/calculator/?'+new URLSearchParams(Object.entries(s).map(([k,v])=>[k,String(v)])).toString();
