"""Export the latest completed measurement for each comparable workload."""
import json
from copy import deepcopy
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def key(r):
    return (r["device"]["id"], r["device"]["gpu_cores"], r["backend"]["name"], r["model"]["id"],
            r["quant"]["name"], *(r["test"][f] for f in
            ("prompt_tokens", "gen_tokens", "context_size", "batch", "repeats")))


def atomic(path, content):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(content)
    temp.replace(path)


def normalized(record, catalog):
    """Attach the current sourced metadata while preserving the immutable timing evidence."""
    row = deepcopy(record)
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
    latest = {}
    model_file = ROOT / "data/models.json"
    catalog = {m["slug"]: m for m in json.loads(model_file.read_text())} if model_file.exists() else {}
    file = ROOT / "results/results.jsonl"
    for line in file.read_text().splitlines() if file.exists() else []:
        row = json.loads(line)
        if row["status"] not in ("ok", "oom"):
            continue
        k = key(row)
        if k not in latest or row["timestamp"] > latest[k]["timestamp"]:
            latest[k] = normalized(row, catalog)
    rows = sorted(latest.values(), key=lambda r: r["timestamp"], reverse=True)
    atomic(ROOT / "data/benchmarks.json", json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    print(f"Exported {export()} workload records.")
