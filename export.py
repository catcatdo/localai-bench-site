"""Export the latest completed measurement for each comparable workload."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def key(r):
    return (r["device"]["id"], r["device"]["gpu_cores"], r["backend"]["name"], r["model"]["id"],
            r["quant"]["name"], *(r["test"][f] for f in
            ("prompt_tokens", "gen_tokens", "context_size", "batch", "repeats")), r.get("protocol", 1))


def atomic(path, content):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(content)
    temp.replace(path)


def export():
    latest = {}
    file = ROOT / "results/results.jsonl"
    for line in file.read_text().splitlines() if file.exists() else []:
        row = json.loads(line)
        if row["status"] not in ("ok", "oom"):
            continue
        k = key(row)
        if k not in latest or row["timestamp"] > latest[k]["timestamp"]:
            latest[k] = row
    rows = sorted(latest.values(), key=lambda r: r["timestamp"], reverse=True)
    atomic(ROOT / "data/benchmarks.json", json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    print(f"Exported {export()} workload records.")
