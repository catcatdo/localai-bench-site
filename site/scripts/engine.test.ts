import {test} from 'node:test';
import assert from 'node:assert/strict';
import {assess,footprints,selectRun,speedRange,type Catalog,type Device,type Model,type Run,type Selection} from '../src/lib/engine.ts';
const m:Model={slug:'unit-model',name:'Unit model',family:'unit',params_b:8,active_params_b:null,architecture:'dense',layers:32,hidden_size:4096,kv_heads:8,head_dim:128,max_context:32768,license:null,hf_repo:'',source:'',release_date:null};
const d:Device={id:'unit-device',name:'Unit device',chip:'unit',platform:'apple',memory_gb:32,bandwidth_gbs:500,gpu_cores:32,release_date:null,price_usd:null,source:''};
const s:Selection={model:m.slug,device:d.id,backend:'mlx',quant:'4bit',context:8192,prompt:512};
const r:Run={id:'test',timestamp:'2025-01-01T00:00:00Z',status:'ok',model:{id:m.slug,name:m.name},device:{id:d.id,chip:d.chip,memory_gb:d.memory_gb},backend:{name:s.backend,version:'test'},quant:{name:'4bit',bits_per_weight:4.5},test:{prompt_tokens:512,gen_tokens:128,context_size:8192,batch:1,repeats:3},results:{gen_tps:45,prompt_tps:140,gen_tps_stdev:1,peak_memory_gb:null}};
const c:Catalog={models:[m],devices:[d],runs:[r]};
test('a measured record requires all workload axes to match',()=>{
 assert.equal(selectRun([r],m,d,s)?.id,r.id);
 for(const k of ['prompt_tokens','gen_tokens','context_size','batch'] as const)assert.equal(selectRun([{...r,test:{...r.test,[k]:r.test[k]+1}}],m,d,s),undefined);
 for(const changes of [{quant:'8bit'},{backend:'ollama' as const}])assert.equal(selectRun([r],m,d,{...s,...changes}),undefined);
});
test('standard GPU verdicts exclude raised-limit runs and unverified 120B settings',()=>{
 const model={...m,slug:'gpt-oss-120b'};
 const device={...d,id:'m4-max-64gb'};
 const selection={...s,model:model.slug,device:device.id};
 const legacy={...r,model:{...r.model,id:model.slug},device:{...r.device,id:device.id}};
 const raised:Run={...legacy,id:'raised',timestamp:'2026-11-29T12:00:00Z',measurement:{memory:'RSS',gpu_memory_profile:'wired-57344',wired_limit_mb:57344}};
 const stock:Run={...legacy,id:'default',status:'oom',measurement:{memory:'RSS',gpu_memory_profile:'default',wired_limit_mb:0}};
 assert.equal(selectRun([legacy,raised],model,device,selection),undefined);
 assert.equal(selectRun([stock,raised],model,device,selection),stock);
 const others=['a','b','c'].map((name,i)=>({...raised,id:name,quant:{name,bits_per_weight:4+i}}));
 assert.equal(speedRange({models:[model],devices:[device],runs:others},model,device,selection,4.5),null);
});
test('separate memory and evidence, retain observed OOM',()=>{
 assert.equal(footprints(m,'4bit',8192)!.cache,2*32*8*128*8192*2/1e9);
 assert.equal(assess(c,s).fit,'Ran successfully');assert.equal(assess({...c,runs:[{...r,status:'oom'}]},s).fit,'Did not fit');
 assert.equal(assess({...c,runs:[]},s).fit,'Fits GPU budget');assert.equal(footprints(m,'unlisted',8192),null);
});
test('calibration requires independent measurements in the requested stratum',()=>{
 assert.equal(speedRange({...c,runs:[r,r,r]},m,d,s,4.5),null);
 const extra=['5bit','6bit'].map((name,i)=>({...r,quant:{name,bits_per_weight:5+i},results:{...r.results,gen_tps:40-i*5}}));
 assert.ok(speedRange({...c,runs:[r,...extra]},m,d,s,4.5));
 assert.equal(speedRange({...c,runs:[r,...extra]},m,d,{...s,prompt:4096},4.5),null);
});
test('llama.cpp defaults and custom observed working contexts are selectable',async()=>{
 const {initial,scenariosFor}=await import('../src/lib/engine.ts');
 const other:Run={...r,backend:{name:'llama.cpp',version:'test'},test:{...r.test,context_size:768}};
 const result=initial({...c,runs:[other]},m,d);
 assert.equal(result.context,768);
 assert.deepEqual(scenariosFor('llama.cpp',[other],m,d,'4bit'),[
  {prompt:512,context:640},{prompt:512,context:768},{prompt:4096,context:4224},{prompt:16384,context:16512}]);
 for(const backend of ['mlx','ollama'] as const){
  const options=scenariosFor(backend,[],m,d,'4bit');
  for(const [prompt,legacy] of [[512,8192],[4096,8192],[16384,32768]]){
   assert.ok(options.some(v=>v.prompt===prompt && v.context===prompt+128));
   assert.ok(options.some(v=>v.prompt===prompt && v.context===legacy));
  }
 }
 assert.equal(initial({...c,runs:[r]},m,d).context,8192);
 assert.equal(selectRun([r],m,d,{...s,context:640}),undefined);
});
