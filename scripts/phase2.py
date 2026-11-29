"""Measure the requested large-model comparison first, then the smaller catalog."""
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "phase2"
LARGE = ("gpt-oss-20b", "qwen3-30b-a3b", "gemma-3-27b", "qwen3-32b",
         "llama-3-3-70b", "gpt-oss-120b")


def priority(variant, small):
    slug, quant, engine = (variant[k] for k in ("slug", "quant", "backend"))
    engine_order = ("ollama", "mlx", "llamacpp").index(engine)
    if slug in LARGE:
        if slug.startswith("gpt-oss"):
            if quant in ("MXFP4", "MXFP4-Q4"):
                tier = 0
            elif quant == "MXFP4-Q8":
                tier = 1
            else:
                return None
        elif slug == "llama-3-3-70b":
            if quant in ("Q3_K_M", "3bit"):
                tier = 0
            elif quant in ("Q4_K_M", "4bit"):
                tier = 1
            else:
                return None
        elif quant in ("Q4_K_M", "4bit"):
            tier = 0
        elif quant in ("Q8_0", "8bit"):
            tier = 1
        else:
            return None
        return tier, LARGE.index(slug), engine_order, quant
    if slug in small and quant in ("Q4_K_M", "Q8_0", "4bit", "8bit"):
        return 2, small.index(slug), engine_order, quant
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Push validated data after each variant")
    parser.add_argument("--list", action="store_true", help="Print selected variants and exit")
    parser.add_argument("--stop-at-hour", type=int, choices=range(24))
    args = parser.parse_args()
    models = json.loads((ROOT / "data/models.json").read_text())
    small = [m["slug"] for m in models if 0 < (m.get("params_b") or 0) < 15]
    variants = yaml.safe_load((ROOT / "models.yaml").read_text())["models"]
    ordered = sorted((v for v in variants if priority(v, small) is not None),
                     key=lambda v: priority(v, small))
    if args.list:
        for v in ordered:
            print(v["slug"], v["backend"], v["quant"])
        return 0
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    lock = (cache / "phase2.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("The phase 2 campaign is already running.")
        return 75
    os.chdir(ROOT)
    os.environ.setdefault("ASTRO_TELEMETRY_DISABLED", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    selection = cache / "phase2-variant.json"
    failed = False
    deadline = None
    if args.stop_at_hour is not None:
        now = datetime.now().astimezone()
        deadline = now.replace(hour=args.stop_at_hour, minute=0, second=0, microsecond=0)
        if deadline <= now:
            deadline += timedelta(days=1)
    for index, variant in enumerate(ordered, 1):
        if deadline and datetime.now().astimezone() >= deadline:
            return 75
        print(f"[{index}/{len(ordered)}] {variant['slug']} {variant['backend']} {variant['quant']}", flush=True)
        selection.write_text(json.dumps({"models": [variant]}))
        command = [sys.executable, "bench.py", "--models", str(selection), "--campaign", CAMPAIGN,
                   "--resume", "--cleanup", "--wait-lock"]
        if deadline:
            command += ["--stop-at-hour", str(args.stop_at_hour)]
        result = subprocess.run(command).returncode
        if result == 75:
            return 75
        if result:
            failed = True
        if args.publish and subprocess.run(["./scripts/publish-results.sh"]).returncode:
            print("Data retained locally; publication will retry after the next variant.", flush=True)
            failed = True
    if not failed:
        (cache / "phase2-completed-pass").write_text(datetime.now().astimezone().isoformat())
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
