import {runs} from '../../lib/catalog';
export function GET(){return new Response(JSON.stringify(runs),{headers:{'Content-Type':'application/json'}})}
