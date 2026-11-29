"""Report observed progress, both 120B memory profiles, and five-run variation."""
import argparse
import json
from collections import Counter
from pathlib import Path

from phase2 import CAMPAIGN, LARGE, PROFILES, ROOT, SPECIAL, selected_work

ENGINES = ("ollama", "llama.cpp", "mlx")


def precise_rows(rows):
    return [r for r in rows if r.get("campaign") == CAMPAIGN and r.get("protocol") == 5
            and r["test"]["repeats"] == 5 and r["device"]["id"] == "m4-max-64gb"]


def precision_summary(rows):
    precision = precise_rows(rows)
    plans = selected_work(rows)
    cases = [(v, profile, p) for v, profile, prompts in plans for p in prompts]
    wide = [r for r in precision if r["status"] == "ok" and
            (r["results"].get("gen_tps_variation_pct") or 0) > 5]
    paired = {}
    for r in sorted(precision, key=lambda r: (r["timestamp"], r["id"])):
        profile = r.get("measurement", {}).get("gpu_memory_profile")
        if r["model"]["id"] == SPECIAL and profile in PROFILES:
            key = (r["backend"]["name"], r["quant"]["name"], r["test"]["prompt_tokens"],
                   r["backend"]["version"], r["model"].get("sha256", ""), r["device"]["os"])
            paired.setdefault(key, {})[profile] = r
    for v, _, p in cases:
        if v["slug"] == SPECIAL:
            engine = "llama.cpp" if v["backend"] == "llamacpp" else v["backend"]
            if not any(k[:3] == (engine, v["quant"], p) for k in paired):
                paired[(engine, v["quant"], p, "", "", "")] = {}
    high_variation = sorted(wide, key=lambda r: -r["results"]["gen_tps_variation_pct"])
    return Counter(r["status"] for r in precision), cases, paired, high_variation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=ROOT / "data/attempts.json",
                        help="Use a confirmed public archive to report release progress")
    args = parser.parse_args()
    rows = json.loads(args.attempts.read_text())
    phase = [r for r in rows if r.get("campaign") in ("phase2", CAMPAIGN)]
    totals, cases, paired, wide = precision_summary(rows)
    print(f"Phase 2 archive: {len(phase)} attempts. New five-run campaign: {dict(totals)}.")
    print(f"Unfinished workloads: {len(cases)}; 120B profiles: {sum(v['slug'] == SPECIAL for v, _, _ in cases)}.")
    print("Model | Ollama | llama.cpp | MLX")
    for slug in LARGE:
        cells = []
        for engine in ENGINES:
            subset = [r for r in phase if r["model"]["id"] == slug and r["backend"]["name"] == engine]
            observed = {r["test"]["prompt_tokens"] for r in subset if r["status"] in ("ok", "oom")}
            cells.append(f"{len(observed)}/3 prompts, {len(precise_rows(subset))} precision attempts")
        print(" | ".join([slug, *cells]))
    print("120B engine, quantization, prompt, version, artifact, OS | default | 57344 MiB")
    for key, profiles in sorted(paired.items()):
        print(*key, *(profiles[p]["status"] if p in profiles else "pending" for p in PROFILES), sep=" | ")
    print("Observed five-run decode ranges above ±5%:", len(wide))
    for r in wide:
        print(r["model"]["id"], r["backend"]["name"], r["quant"]["name"],
              r["test"]["prompt_tokens"], r["measurement"]["gpu_memory_profile"],
              f"±{r['results']['gen_tps_variation_pct']:.2f}%", r["id"])


if __name__ == "__main__":
    main()
