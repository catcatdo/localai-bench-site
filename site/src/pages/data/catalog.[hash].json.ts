import {catalogHash, catalogJson} from '../../lib/calculator-data';

export function getStaticPaths() {
  return [{params: {hash: catalogHash}}];
}

export function GET() {
  return new Response(catalogJson, {headers: {'Content-Type': 'application/json'}});
}
