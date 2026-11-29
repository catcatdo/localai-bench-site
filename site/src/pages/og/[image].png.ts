import type {APIRoute} from 'astro';
import sharp from 'sharp';
import {combinations,devices,models} from '../../lib/catalog';
export function getStaticPaths(){
 const items=[['home','Local AI Bench','Local LLM benchmarks and hardware calculator'],
  ['calculator','Local LLM calculator','Select a model, device, quantization and context window'],
  ['models','Language models','Model specifications, weight formats and observed performance'],
  ['devices','Local AI hardware','Apple silicon, NVIDIA and AMD hardware configurations'],
  ['data','Benchmark data','All recorded attempts, including repeat runs and failures'],
  ['methodology','Measurement methodology','Reproduce the on-device benchmarks and inspect the raw samples'],
  ['about','About Local AI Bench','First-party measurements for local language models'],
  ['contact','Contact Local AI Bench','Report a correction or a reproducible benchmark issue'],
  ['privacy','Privacy policy','How Local AI Bench handles visitor data'],
  ['compare-m4-max-vs-m3-ultra-for-llm','M4 Max vs M3 Ultra','Memory capacity, bandwidth and local model fit'],
  ['guides-best-mac-for-local-llm','Choosing a Mac for local LLMs','Compare memory, model size and measured performance'],
  ['404','Page unavailable','Local AI Bench'],
  ['runtime-comparison','MLX vs llama.cpp vs Ollama','M4 Max 64 GB · measured runtime comparison'],
  ['largest-mac','Largest measured 64 GB Mac model','M4 Max · completed inference trials'],
  ...models.map(m=>['model-'+m.slug,m.name,m.family+' · '+m.params_b+'B parameters']),
  ...devices.map(d=>['device-'+d.id,d.name,d.chip+' · '+d.memory_gb+' GB memory']),
  ...combinations.map(({m,d})=>['pair-'+m.slug+'-on-'+d.id,m.name,d.name+' · model fit and decode speed'])];
 return items.map(([image,title,sub])=>({params:{image},props:{title,sub}}));
}
const esc=(s:string)=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
export const GET:APIRoute=async({props})=>{
 const {title,sub}=props as {title:string;sub:string};
 const size=Math.min(88,Math.floor(1830/Math.max(1,title.length)));
 const svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"><rect width="1200" height="630" fill="#182443"/><g fill="#8aebc6"><rect x="70" y="129" width="15" height="18"/><rect x="92" y="116" width="15" height="31"/><rect x="114" y="99" width="15" height="48"/></g><g font-family="sans-serif" fill="white"><text x="158" y="140" font-size="34">Local AI Bench</text><text x="65" y="330" font-size="'+size+'" font-weight="bold">'+esc(title)+'</text><text x="70" y="410" font-size="33" fill="#d7dff0">'+esc(sub)+'</text></g><path d="M70 495H1130" stroke="#697595" stroke-width="2"/></svg>';
 const png=await sharp(Buffer.from(svg)).png().toBuffer();
 return new Response(new Uint8Array(png),{headers:{'Content-Type':'image/png'}});
};
