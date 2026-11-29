import {readFileSync} from 'node:fs';
import path from 'node:path';
import {matchesDevice,matchesModel,type Catalog,type Model,type Device,type Run} from './engine';
const directory=path.resolve(process.env.BENCH_DATA_DIR || '../data');
const read=(name:string)=>JSON.parse(readFileSync(path.join(directory,name+'.json'),'utf8'));
export const catalog:Catalog={models:read('models'),devices:read('devices'),runs:read('benchmarks')};
export const {models,devices,runs}=catalog;
export const attempts:Run[]=read('attempts');
export const datasetLicensePath='/data/#dataset-license-v1';
// Only an actual attempted runtime workload establishes indexable evidence.
export const observed=attempts.filter(r=>r.status==='ok'||r.status==='oom'||(r.status==='error'&&Boolean(r.model.sha256)));
export const bySize=(a:Run,b:Run)=>(b.model.params_b??0)-(a.model.params_b??0)||b.timestamp.localeCompare(a.timestamp);
export const successfulRigRuns=observed.filter(r=>r.status==='ok'&&r.device.id==='m4-max-64gb').sort(bySize);
if(!Array.isArray(models)||!models.length||!Array.isArray(devices)||!devices.length||!Array.isArray(runs)) throw new Error('Expected model, device and benchmark arrays in ../data');
export const rig=devices.find(d=>d.id==='m4-max-64gb')!;
export const latest=[...runs].sort((a,b)=>b.timestamp.localeCompare(a.timestamp));
export const linkPair=(m:Model,d:Device)=>'/can-i-run/'+m.slug+'-on-'+d.id+'/';
export const modelFor=(r:Run)=>models.find(m=>matchesModel(r,m));
export const deviceFor=(r:Run)=>devices.find(d=>matchesDevice(r,d));
const pairs=new Map<string,{m:Model;d:Device}>();
function pair(m?:Model,d?:Device){if(m&&d)pairs.set(linkPair(m,d),{m,d})}
for(const run of observed)pair(modelFor(run),deviceFor(run));
// Editorial questions span memory thresholds and different hardware classes.
// Only these questions and pairs with first-party runs get a search landing page.
const macQuestions=['qwen3-0-6b','qwen3-1-7b','qwen3-4b','qwen3-8b','qwen3-14b','qwen3-32b','qwen3-30b-a3b','llama-3-1-8b','llama-3-3-70b','gemma-3-4b','gemma-3-12b','gemma-3-27b','mistral-small-24b','mistral-nemo-12b','deepseek-r1-distill-7b','deepseek-r1-distill-14b','deepseek-r1-distill-32b','gpt-oss-20b','gpt-oss-120b','phi-4','qwen3-6-27b','qwen3-6-35b-a3b','qwen3-8-27b'];
for(const slug of macQuestions)pair(models.find(m=>m.slug===slug),rig);
const extra:[string,string[]][]=[
  ['m3-ultra-96gb',['llama-3-3-70b','qwen3-32b','gpt-oss-120b','qwen3-30b-a3b']],
  ['rtx-3060',['llama-3-1-8b','qwen3-14b','gemma-3-12b']],
  ['rtx-4090',['qwen3-32b','mistral-small-24b','gpt-oss-20b']],
  ['rtx-5090',['qwen3-32b','gemma-3-27b','deepseek-r1-distill-32b']],
];
for(const [id,slugs] of extra){
 const d=devices.find(d=>d.id===id)||devices.find(d=>d.id.includes(id));
 for(const slug of slugs)pair(models.find(m=>m.slug===slug),d);
}
export const combinations=[...pairs.values()];
export const repo='https://github.com/catcatdo/localai-bench-site';
export const contact=import.meta.env.PUBLIC_CONTACT_URL||repo+'/issues/new';
export const fmtLabel=(s:string)=>s.replaceAll('-',' ');
