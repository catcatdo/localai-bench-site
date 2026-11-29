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
from backends.prompt import evidence, text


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
    prompts = {}
    for r in rows:
        validator.validate(r)
        assert r["id"] not in seen
        seen.add(r["id"])
        raw = json.loads((ROOT / "results/raw" / (r["id"] + ".json")).read_text())
        assert raw["record"] == r
        if "comfyui_during" in r.get("measurement", {}):
            assert r["measurement"]["comfyui_during"] == "offline"
            snapshots = [r["preflight"], r["postflight"]]
            if r["status"] != "ok":
                snapshots.append(r["last_sample_preflight"])
            for sample in [raw["warmup"], *raw["samples"]]:
                if sample is not None:
                    snapshots.extend((sample["conditions_before"], sample["conditions_after"]))
            for state in snapshots:
                services = state["services"]
                assert services["comfyui"] == "offline" and services["comfyui_launch_agent"] == "unloaded"
                assert services["comfyui_listeners"] == 0 and services["comfyui_processes"] == 0
        if r["status"] != "ok":
            continue
        assert r["model"]["sha256"] and r["backend"]["version"]
        strict = r.get("protocol") == 5
        assert len(raw["samples"]) == r["test"]["repeats"] == (5 if strict else 3)
        assert raw["warmup"] and all(s["prompt_tokens"] == r["test"]["prompt_tokens"] and
            s["gen_tokens"] == r["test"]["gen_tokens"] for s in raw["samples"])
        speeds = [s["gen_tps"] for s in raw["samples"]]
        stat = statistics.median if r.get("aggregation") == "median" else statistics.mean
        assert math.isclose(stat(speeds), r["results"]["gen_tps"])
        assert math.isclose(statistics.stdev(speeds), r["results"]["gen_tps_stdev"])
        if strict:
            test, measurement = r["test"], r["measurement"]
            expected = evidence(text(test["prompt_word_count"]), test["prompt_word_count"])
            reference = (r["model"]["id"], test["prompt_recipe"], test["prompt_tokens"])
            assert prompts.setdefault(reference, expected) == expected
            assert all(test[k] == v for k, v in expected.items())
            if measurement["gpu_memory_profile"] == "wired-57344":
                assert measurement["wired_limit_mb"] == 57344
            for sample in [raw["warmup"], *raw["samples"]]:
                assert all(sample[k] == v for k, v in expected.items())
                assert all(sample[k] == test[k] for k in ("prompt_tokens", "gen_tokens"))
                assert all(sample[k]["wired_limit_mb"] == measurement["wired_limit_mb"]
                           for k in ("conditions_before", "conditions_after"))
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
            for field, actual in aggregate(samples, with_range=row.get("protocol") == 5).items():
                result = row["results"][field]
                assert (result is None if actual is None else math.isclose(result, actual)), field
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
