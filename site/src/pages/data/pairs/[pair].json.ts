import type {APIRoute} from 'astro';
import {combinations,observed} from '../../../lib/catalog';
import {matchesDevice,matchesModel} from '../../../lib/engine';
export function getStaticPaths(){
  return combinations.map(({m,d})=>({
    params:{pair:m.slug+'-on-'+d.id},
    props:{rows:observed.filter(r=>matchesDevice(r,d)&&matchesModel(r,m))}
  }));
}
export const GET:APIRoute=({props})=>new Response(JSON.stringify(props.rows),{headers:{'Content-Type':'application/json'}});
