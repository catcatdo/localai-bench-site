"""Export the latest completed measurement for each comparable workload."""
import json
import fcntl
from contextlib import contextmanager
from copy import deepcopy
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def key(r):
    measurement = r.get("measurement", {})
    return (r["device"]["id"], r["device"]["gpu_cores"], r["backend"]["name"], r["model"]["id"],
            r["quant"]["name"], *(r["test"][f] for f in
            ("prompt_tokens", "gen_tokens", "context_size", "batch", "repeats")),
            measurement.get("gpu_memory_profile"), measurement.get("wired_limit_mb"))


def atomic(path, content):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(content)
    temp.replace(path)


@contextmanager
def journal_lock():
    with (ROOT / "results/.journal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def aggregate(samples, *, with_range=False):
    metrics = {}
    for field in ("prompt_tps", "gen_tps", "ttft_ms", "load_time_s", "peak_memory_gb", "avg_power_w"):
        values = [sample.get(field) for sample in samples]
        if len(values) >= 2 and all(value is not None for value in values):
            metrics[field] = statistics.median(values)
            metrics[field + "_mean"] = statistics.mean(values)
            metrics[field + "_stdev"] = statistics.stdev(values)
            if with_range:
                low, high, center = min(values), max(values), metrics[field]
                metrics[field + "_min"] = low
                metrics[field + "_max"] = high
                metrics[field + "_variation_pct"] = (100 * max(high-center, center-low) / center
                                                      if center > 0 else None)
            if field == "peak_memory_gb":
                metrics[field + "_max"] = max(values)
    return metrics


def normalized(record, catalog):
    """Attach the current sourced metadata while preserving the immutable timing evidence."""
    row = deepcopy(record)
    row["aggregation"] = "median"
    if row["status"] == "ok" and record.get("aggregation") != "median":
        raw = json.loads((ROOT / "results/raw" / (row["id"] + ".json")).read_text())
        row["results"].update(aggregate(raw["samples"]))
    model = catalog.get(row["model"]["id"])
    if model:
        for field in ("name", "family", "params_b", "active_params_b", "architecture", "hf_repo"):
            if field in model:
                row["model"][field] = model[field]
        count = model.get("params_b")
        if count:
            row["quant"]["bits_per_weight"] = row["quant"]["file_size_gb"] * 8 / count
    return row


def export():
    with journal_lock():
        return export_locked()


def export_locked():
    latest = {}
    attempts = []
    model_file = ROOT / "data/models.json"
    catalog = {m["slug"]: m for m in json.loads(model_file.read_text())} if model_file.exists() else {}
    file = ROOT / "results/results.jsonl"
    for line in file.read_text().splitlines() if file.exists() else []:
        row = normalized(json.loads(line), catalog)
        attempts.append(row)
        k = key(row)
        if k not in latest or row["timestamp"] > latest[k]["timestamp"]:
            latest[k] = row
    rows = sorted(latest.values(), key=lambda r: r["timestamp"], reverse=True)
    atomic(ROOT / "data/benchmarks.json", json.dumps(rows, indent=2, allow_nan=False) + "\n")
    attempts.sort(key=lambda r: r["timestamp"], reverse=True)
    atomic(ROOT / "data/attempts.json", json.dumps(attempts, separators=(",", ":"), allow_nan=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    print(f"Exported {export()} workload records.")
