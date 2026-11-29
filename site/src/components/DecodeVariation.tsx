import {num, type Run} from '../lib/engine';

export default function DecodeVariation({run}: {run: Run}) {
  const {gen_tps_min: min, gen_tps_max: max, gen_tps_variation_pct: pct} = run.results;
  if (run.status !== 'ok' || min == null || max == null || pct == null) return null;
  return <small class="td-sub decode-variation">
    <span>±{num(pct, 2)}%{pct > 5 && <b class="variation-flag">Over 5%</b>}</span>
    <span>{num(min, 2)}–{num(max, 2)} tok/s · {run.test.repeats} runs</span>
  </small>;
}
