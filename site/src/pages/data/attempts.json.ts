import {attempts} from '../../lib/catalog';
export function GET() {
  return new Response(JSON.stringify(attempts), { headers: { 'Content-Type': 'application/json' } });
}
