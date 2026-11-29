"""Measure the requested large-model comparison first, then the smaller catalog."""
import argparse
from datetime import datetime, timedelta
import fcntl
from itertools import groupby
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml
import psutil

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "phase2-precision"
PROFILES = ("default", "wired-57344")
PROMPTS = (512, 4096, 16384)
SPECIAL = "gpt-oss-120b"
STAGING_SPACE_DEFERRED = 73
LARGE = ("gpt-oss-20b", "qwen3-30b-a3b", "gemma-3-27b", "qwen3-32b",
         "llama-3-3-70b", "gpt-oss-120b")
PRIMARY_ORDER = (
    (SPECIAL, "ollama"),
    ("qwen3-32b", "ollama"), ("qwen3-32b", "llamacpp"), ("qwen3-32b", "mlx"),
    ("gemma-3-27b", "llamacpp"),
    ("llama-3-3-70b", "ollama"), ("llama-3-3-70b", "llamacpp"),
    (SPECIAL, "llamacpp"), (SPECIAL, "mlx"),
    ("qwen3-30b-a3b", "ollama"),
)


def requires_quiet_evidence(model, engine, profile):
    return engine == "ollama" and profile == "default" and model in (SPECIAL, "qwen3-30b-a3b")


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


def successful_workloads(rows):
    legacy, precision = set(), set()
    newest_build = {}
    for row in sorted(rows, key=lambda r: r.get("timestamp", ""), reverse=True):
        test = row["test"]
        if (row["device"]["id"] != "m4-max-64gb" or row["status"] not in ("ok", "oom")
                or test["gen_tokens"] != 128 or test["batch"] != 1):
            continue
        model, engine = row["model"]["id"], row["backend"]["name"]
        campaign = row.get("campaign")
        prompt = test["prompt_tokens"]
        if test["context_size"] != prompt + 128:
            continue
        key = (model, engine, row["quant"]["name"], prompt, row.get("artifact_revision"))
        if campaign == "phase2" and test["repeats"] == 3 and not requires_quiet_evidence(model, engine, "default"):
            legacy.add(key)
        if campaign == CAMPAIGN and row.get("protocol") == 5 and test["repeats"] == 5:
            profile = row.get("measurement", {}).get("gpu_memory_profile")
            limit = row.get("measurement", {}).get("wired_limit_mb")
            if (requires_quiet_evidence(model, engine, profile)
                    and row["measurement"].get("comfyui_during") != "offline"):
                continue
            build = (row["backend"].get("version"), row["device"].get("os"))
            if model == SPECIAL and newest_build.setdefault((engine, row["quant"]["name"], row.get("artifact_revision")), build) != build:
                continue
            if (profile == "default" and limit == 0) or (profile == "wired-57344" and limit == 57344):
                precision.add((*key, profile))
    return legacy, precision


def plan(variants, models, rows, *, pending=True):
    small = [m["slug"] for m in models if 0 < (m.get("params_b") or 0) < 15]
    limits = {m["slug"]: m.get("max_context") or 0 for m in models}
    legacy, precision = successful_workloads(rows)
    items = []
    installed_bytes = psutil.virtual_memory().total
    for v in variants:
        priority_key = priority(v, small)
        if priority_key is None:
            continue
        tier, model_index, engine_index, quant = priority_key
        slug = v["slug"]
        engine = "llama.cpp" if v["backend"] == "llamacpp" else v["backend"]
        size = v.get("download_bytes") or v.get("expected_bytes") or 0
        if size > installed_bytes and engine != "ollama":
            # Optional formats beyond this host's weight-import limit remain unmeasured.
            continue
        revision = v.get("revision") or v.get("sha256")
        profiles = PROFILES if slug == SPECIAL else ("default",)
        if slug == SPECIAL and engine == "ollama":
            profiles = ("wired-57344", "default")
        for profile in profiles:
            prompts = []
            for p in PROMPTS:
                if p + 128 > limits[slug]:
                    continue
                key = (slug, engine, quant, p, revision)
                old_primary = slug != SPECIAL and tier == 0 and key in legacy
                if not pending or (not old_primary and (*key, profile) not in precision):
                    prompts.append(p)
            if prompts:
                pair = (slug, v["backend"])
                if tier == 0 and pair in PRIMARY_ORDER:
                    order = (0, PRIMARY_ORDER.index(pair), 0, 0, quant)
                elif tier == 2:
                    order = (1, model_index, engine_index, 0, quant)
                else:
                    order = (2, tier, model_index, engine_index, quant)
                items.append((order, v, profile, prompts))
    return [(v, profile, prompts) for _, v, profile, prompts in sorted(items, key=lambda item: item[0])]


def selected_work(rows, pending=True):
    models = json.loads((ROOT / "data/models.json").read_text())
    variants = yaml.safe_load((ROOT / "models.yaml").read_text())["models"]
    return plan(variants, models, rows, pending=pending)


def run_regular(command, deadline):
    """A deferred child has finished restoring services. Resume it in the next quiet window."""
    while deadline is None or datetime.now().astimezone() < deadline:
        status = subprocess.run(command).returncode
        if status != 75:
            return status
        delay = 60
        if deadline is not None:
            delay = min(delay, (deadline - datetime.now().astimezone()).total_seconds())
            if delay <= 0:
                break
        print(f"Measurement deferred. Waiting {delay:g}s before resuming the pending prompts.", flush=True)
        time.sleep(delay)
    return 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Publish validated measurements")
    parser.add_argument("--authorize-120b", action="store_true",
                        help="Allow the 120B helper to request administrator approval interactively")
    parser.add_argument("--list", action="store_true", help="List all supported measurement profiles")
    parser.add_argument("--list-pending", action="store_true", help="List remaining profiles and prompt lengths")
    parser.add_argument("--stop-at-hour", type=int, choices=range(24))
    args = parser.parse_args()
    cache = ROOT / ".cache"
    if args.list or args.list_pending:
        return campaign(args, cache)
    cache.mkdir(exist_ok=True)
    with (cache / "phase2.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The phase 2 campaign is already running.")
            return 75
        return campaign(args, cache)


def campaign(args, cache):
    from run_120b import can_stage_now
    rows = json.loads((ROOT / "data/attempts.json").read_text())
    ordered = selected_work(rows, pending=not args.list)
    if args.list or args.list_pending:
        for v, profile, prompts in ordered:
            print(v["slug"], v["backend"], v["quant"], profile, ",".join(map(str, prompts)))
        return 0
    os.chdir(ROOT)
    os.environ.setdefault("ASTRO_TELEMETRY_DISABLED", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    selection = cache / "phase2-variant.json"
    schedule = []
    deadline = None
    if args.stop_at_hour is not None:
        now = datetime.now().astimezone()
        deadline = now.replace(hour=args.stop_at_hour, minute=0, second=0, microsecond=0)
        if deadline <= now:
            deadline += timedelta(days=1)
        schedule = ["--stop-at-hour", str(args.stop_at_hour)]
    failed = False
    disk_retry = None
    for special, entries in groupby(ordered, key=lambda item: item[0]["slug"] == SPECIAL):
        if deadline and datetime.now().astimezone() >= deadline:
            return 75
        if special:
            command = [sys.executable, "scripts/run_120b.py", *schedule]
            variants = {f"{v['backend']}/{v['quant']}": v for v, _, _ in entries}
            for name in variants:
                command.extend(["--variant", name])
            if args.authorize_120b:
                command.append("--authorize")
            if args.publish:
                command.append("--publish")
            result = subprocess.run(command).returncode
            if result == STAGING_SPACE_DEFERRED and list(variants) == ["ollama/MXFP4"]:
                disk_retry = (variants["ollama/MXFP4"], command)
            elif result:
                print(f"120B profiles remain pending (exit {result}); continuing independent workloads.", flush=True)
                failed = True
            continue
        for variant, profile, prompts in entries:
            if deadline and datetime.now().astimezone() >= deadline:
                return 75
            print(f"{variant['slug']} {variant['backend']} {variant['quant']} {prompts}", flush=True)
            selection.write_text(json.dumps({"models": [variant]}))
            command = [sys.executable, "bench.py", "--models", str(selection), "--campaign", CAMPAIGN,
                       "--gpu-memory-profile", profile, "--prompts", ",".join(map(str, prompts)),
                       "--context-policy", "shared", "--resume", "--cleanup", "--wait-lock", *schedule]
            if requires_quiet_evidence(variant["slug"], variant["backend"], profile):
                command.append("--require-comfyui-evidence")
            result = run_regular(command, deadline)
            if result:
                failed = True
            if args.publish and subprocess.run(["./scripts/publish-results.sh"]).returncode:
                print("Data retained locally; publication will retry.", flush=True)
                failed = True
            if result == 75:
                return 75
            if disk_retry and (deadline is None or datetime.now().astimezone() < deadline):
                priority_variant, priority_command = disk_retry
                if can_stage_now(priority_variant):
                    print("Disk capacity recovered; resuming the priority Ollama 120B profiles.", flush=True)
                    retry_status = subprocess.run(priority_command).returncode
                    if retry_status != STAGING_SPACE_DEFERRED:
                        disk_retry = None
                        failed = failed or bool(retry_status)
    remaining = selected_work(json.loads((ROOT / "data/attempts.json").read_text()))
    if remaining:
        print(f"{len(remaining)} model, encoding, engine and memory-profile groups remain.", flush=True)
    return int(failed or bool(remaining))


if __name__ == "__main__":
    raise SystemExit(main())
