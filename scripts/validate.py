"""Check raw evidence, normalized rows, and repeatability without averaging across settings."""
import argparse
import json
import math
import statistics
import sys
from jsonschema import Draft202012Validator, FormatChecker
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from export import aggregate, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true", help="Enforce 30 combinations and a repeatability check")
    args = parser.parse_args()
    rows = [json.loads(v) for v in (ROOT / "results/results.jsonl").read_text().splitlines()]
    schema = json.loads((ROOT / "data/benchmark.schema.json").read_text())
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    seen = set()
    combos = set()
    repeated = defaultdict(list)
    for r in rows:
        validator.validate(r)
        assert r["id"] not in seen
        seen.add(r["id"])
        raw = json.loads((ROOT / "results/raw" / (r["id"] + ".json")).read_text())
        assert raw["record"] == r
        if r["status"] != "ok":
            continue
        assert r["model"]["sha256"] and r["backend"]["version"]
        assert len(raw["samples"]) == r["test"]["repeats"] == 3
        assert raw["warmup"] and all(s["prompt_tokens"] == r["test"]["prompt_tokens"] and
            s["gen_tokens"] == r["test"]["gen_tokens"] for s in raw["samples"])
        speeds = [s["gen_tps"] for s in raw["samples"]]
        stat = statistics.median if r.get("aggregation") == "median" else statistics.mean
        assert math.isclose(stat(speeds), r["results"]["gen_tps"])
        assert math.isclose(statistics.stdev(speeds), r["results"]["gen_tps_stdev"])
        combos.add((r["device"]["id"], r["model"]["id"], r["quant"]["name"], r["backend"]["name"]))
        same = key(r) + (r.get("protocol", 1), r["backend"]["version"], r["model"]["sha256"], r["device"]["os"])
        repeated[same].append(statistics.median(speeds))
    exported = json.loads((ROOT / "data/benchmarks.json").read_text())
    attempts = json.loads((ROOT / "data/attempts.json").read_text())
    assert {r["id"] for r in attempts} == seen and len(seen) == len(attempts)
    for row in attempts + exported:
        validator.validate(row)
        if row["status"] == "ok":
            samples = json.loads((ROOT / "results/raw" / (row["id"] + ".json")).read_text())["samples"]
            assert all(math.isclose(row["results"][field], actual) for field, actual in aggregate(samples).items())
    assert all(r["id"] in seen for r in exported)
    assert len(exported) == len({key(r) for r in exported})
    deltas = []
    for k, speeds in repeated.items():
        if len(speeds) < 2:
            continue
        delta = 100 * abs(speeds[-1] / speeds[-2] - 1)
        deltas.append(delta)
        print(f"{k[2:8]}: {speeds[-2]:.3f} -> {speeds[-1]:.3f} tok/s ({delta:.2f}% change)")
    print(f"{len(rows)} attempts, {len(exported)} published workloads, {len(combos)} successful combinations, "
          f"{len(deltas)} independently repeated workloads.")
    if args.gate and (len(combos) < 30 or not deltas or max(deltas) > 5):
        sys.exit("Acceptance thresholds pending.")


if __name__ == "__main__":
    main()
