#!/usr/bin/env python3
"""Run one isolated, independently attributable benchmark at a time."""
import argparse
import fcntl
import importlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml
import psutil

from backends.common import Busy, CACHE, OLLAMA_STORE, ROOT, checkpoint, hardware, oom_error, thermal
from export import aggregate, atomic, export, journal_lock, key

RESULTS = ROOT / "results"
METRICS = ("prompt_tps", "gen_tps", "ttft_ms", "load_time_s", "peak_memory_gb", "avg_power_w")
PROTOCOL = 1
DISK_RESERVE = 10_000_000_000
cutoff = None


def remaining_download(variant, expected):
    if variant["backend"] == "ollama":
        digest = variant.get("sha256")
        if not digest:
            return expected
        blob = OLLAMA_STORE / "blobs" / ("sha256-" + digest)
        cached = blob.stat().st_size if blob.is_file() else 0
    else:
        folder = CACHE / "weights" / variant["repo"] / variant["revision"] / variant["quant"]
        cached = 0
        for path in folder.rglob("*"):
            if path.suffix not in (".safetensors", ".gguf", ".incomplete"):
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            cached += min(info.st_size, info.st_blocks * 512) if path.suffix == ".incomplete" else info.st_size
    return max(0, expected - cached)


def macos_download_reserve(needed, free):
    """Use the volume's nonessential-storage estimate and hold a real emergency reserve."""
    if sys.platform != "darwin" or free < 2 * DISK_RESERVE:
        return None
    script = '''function run(argv) {
        ObjC.import("Foundation");
        const key = "NSURLVolumeAvailableCapacityForOpportunisticUsageKey";
        const url = $.NSURL.fileURLWithPath(argv[0]);
        const values = ObjC.deepUnwrap(url.resourceValuesForKeysError([key], null));
        return String(values[key] || 0);
    }'''
    try:
        available = int(subprocess.check_output(
            ["osascript", "-l", "JavaScript", "-e", script, str(CACHE)],
            text=True, timeout=8, stderr=subprocess.DEVNULL).strip())
        if available < needed:
            return None
        reserve = tempfile.TemporaryFile(dir=CACHE)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    try:
        # Darwin sys/fcntl.h: F_PREALLOCATE, F_ALLOCATEALL, F_PEOFPOSMODE.
        # Unlike truncate(), this reserves actual blocks until the descriptor closes.
        layout = struct.Struct("@Iiqqq")
        allocation = fcntl.fcntl(reserve.fileno(), 42, layout.pack(4, 3, 0, DISK_RESERVE, 0))
        if layout.unpack(allocation)[-1] >= DISK_RESERVE:
            logging.info("macOS reports %.1f GB for nonessential storage; holding a %.1f GB disk reserve for the download.",
                         available / 1e9, DISK_RESERVE / 1e9)
            return reserve
    except OSError:
        pass
    reserve.close()
    return None


@contextmanager
def download_space(variant, expected):
    # APFS can reclaim deleted model weights after their directory disappears.
    deadline = time.monotonic() + 120
    while True:
        needed = remaining_download(variant, expected) + DISK_RESERVE
        free = shutil.disk_usage(ROOT).free
        if free >= needed:
            yield True
            return
        reserve = macos_download_reserve(needed, free)
        if reserve is not None:
            with reserve:
                yield True
            return
        if time.monotonic() >= deadline or (cutoff and datetime.now().astimezone() >= cutoff):
            yield False
            return
        logging.info("Waiting for disk space: %.1f GB free, %.1f GB needed including reserve.",
                     free / 1e9, needed / 1e9)
        time.sleep(15)


def idle(stop_if_late=True):
    pauses = set()
    while True:
        if stop_if_late and cutoff and datetime.now().astimezone() >= cutoff:
            raise SystemExit(75)
        try:
            return {"services": checkpoint(), "prior_busy": sorted(pauses)}
        except Busy as exc:
            if cutoff and datetime.now().astimezone() >= cutoff:
                raise SystemExit(75)
            logging.info("Paused: %s", exc)
            pauses.add(str(exc))
            time.sleep(15)


def reconcile():
    """A durable raw record can reconstruct the journal after any interruption."""
    raw = [json.loads(p.read_text())["record"] for p in (RESULTS / "raw").glob("*.json")]
    raw.sort(key=lambda x: x["timestamp"])
    with journal_lock():
        atomic(RESULTS / "results.jsonl", "".join(json.dumps(r) + "\n" for r in raw))
    return raw


def persist(record, samples, warmup, artifact, thermal_state):
    raw = {"record": record, "samples": samples, "warmup": warmup,
           "weights": artifact["weights"], "thermal": thermal_state}
    atomic(RESULTS / "raw" / f"{record['id']}.json", json.dumps(raw, indent=2, allow_nan=False) + "\n")
    with journal_lock(), (RESULTS / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    export()


def measure(backend, record, artifact, power):
    samples, warmup = [], None
    thermal_state = [thermal()]
    try:
        for index in range(record["test"]["repeats"] + 1):
            preflight = idle(stop_if_late=False)
            if index == 0:
                record["preflight"] = preflight
                logging.info("Preflight: %s", preflight)
            logging.info("%s %s %s / %d tokens: %s", record["model"]["id"], record["quant"]["name"],
                         record["backend"]["name"], record["test"]["prompt_tokens"],
                         "warm-up" if index == 0 else f"sample {index}")
            if power:
                from backends.power import power_sample
                with power_sample() as reading:
                    sample = backend.sample(artifact, record["test"])
                sample["avg_power_w"] = reading.get("watts")
            else:
                sample = backend.sample(artifact, record["test"])
            if index == 0:
                warmup = sample
            else:
                samples.append(sample)
            checkpoint()
            for field in ("prompt_tokens", "gen_tokens"):
                if sample[field] != record["test"][field]:
                    raise ValueError(f"Observed {sample[field]} {field}, requested {record['test'][field]}")
            time.sleep(10)
        record["results"].update(aggregate(samples))
        residency = [s["residency"] for s in samples if s.get("residency")]
        if residency:
            record["measurement"]["ollama_reported_residency_bytes"] = residency
            if any(isinstance(r.get("size_vram"), int) and isinstance(r.get("size"), int)
                   and r["size_vram"] < r["size"] for r in residency):
                record["notes"] += " Ollama reported partial GPU residency."
        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "oom" if oom_error(str(exc)) else "error"
        record["notes"] = re.sub(r"https?://[^\s]+", "[download URL]", str(exc)).replace(
            str(ROOT), "$PROJECT").replace(str(Path.home()), "~")[:1800]
        logging.error("%s", exc)
        time.sleep(10)
    thermal_state.append(thermal())
    if any(("warning level" in x.lower() and "No thermal warning" not in x and "Failed" not in x)
           or ("CPU_Speed_Limit" in x and "CPU_Speed_Limit = 100" not in x) for x in thermal_state):
        record["notes"] += " Thermal warning or CPU speed limit reported by pmset."
    if any("Failed to get" in x for x in thermal_state):
        record["notes"] += " Thermal telemetry unavailable."
    record["notes"] = record["notes"].strip()
    persist(record, samples, warmup, artifact, thermal_state)
    logging.info("Recorded %s %s", record["status"], record["results"]["gen_tps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=str(ROOT / "models.yaml"))
    parser.add_argument("--catalog", default=str(ROOT / "data/models.json"))
    parser.add_argument("--backends", default="llamacpp,mlx,ollama")
    parser.add_argument("--only", help="Comma-separated model slugs")
    parser.add_argument("--quant", help="Comma-separated quantizations")
    parser.add_argument("--prompts", default="512,4096,16384", help="Comma-separated prompt token counts")
    parser.add_argument("--max-weight-gb", type=float, help="Select variants at or below this download size")
    parser.add_argument("--limit", type=int, help="Maximum number of model variants selected")
    parser.add_argument("--campaign", help="Resume only trials recorded in this named campaign")
    parser.add_argument("--context-policy", choices=("shared", "legacy"), default="shared",
                        help="Shared reserves input plus output tokens; legacy reproduces the original MLX/Ollama windows")
    parser.add_argument("--catalog-order", action="store_true", help="Use the supplied variant order")
    parser.add_argument("--wait-lock", action="store_true", help="Wait for the current benchmark to finish")
    parser.add_argument("--stop-at-hour", type=int, choices=range(24),
                        help="Finish the current workload at this next local hour, then exit 75")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--power", action="store_true", help="Use previously authorized sudo -n powermetrics")
    args = parser.parse_args()
    (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    lock = (RESULTS / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX if args.wait_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(2, "Another benchmark process owns the GPU lock.\n")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(RESULTS / "bench.log")])
    for logger in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(logger).setLevel(logging.WARNING)
    for handler in logging.getLogger().handlers:
        handler.addFilter(lambda event: event.levelno >= logging.WARNING or not event.name.startswith(("httpx", "httpcore")))
    rows = reconcile()
    export()
    device = hardware()
    installed_bytes = psutil.virtual_memory().total
    logging.info("Device %s, free disk %.1f GB, %s", device, shutil.disk_usage(ROOT).free / 1e9,
                 subprocess.check_output(["pmset", "-g", "ps"], text=True).strip())
    models = {m["slug"]: m for m in json.loads(Path(args.catalog).read_text())}
    matrix = yaml.safe_load(Path(args.models).read_text())["models"]
    selected = [v for v in matrix if v["backend"] in args.backends.split(",")
                and (not args.only or v["slug"] in args.only.split(","))
                and (not args.quant or v["quant"] in args.quant.split(","))]
    def byte_size(v):
        return v.get("download_bytes") or v.get("expected_bytes") or 0
    if not args.catalog_order:
        selected.sort(key=byte_size)
    if args.max_weight_gb:
        selected = [v for v in selected if 0 < byte_size(v) <= args.max_weight_gb * 1e9]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        parser.exit(2, "No matching variants.\n")
    prompts = list(dict.fromkeys(map(int, args.prompts.split(","))))
    if any(p < 1 for p in prompts):
        parser.error("Prompt lengths must be positive")
    global cutoff
    cutoff = None
    failures = 0
    if args.stop_at_hour is not None:
        from datetime import timedelta
        now = datetime.now().astimezone()
        cutoff = now.replace(hour=args.stop_at_hour, minute=0, second=0, microsecond=0)
        if cutoff <= now:
            cutoff += timedelta(days=1)
    versions = {}
    for v in selected:
        backend = importlib.import_module("backends." + v["backend"])
        if v["backend"] not in versions:
            versions[v["backend"]] = backend.version()
        version = versions[v["backend"]]
        name = "llama.cpp" if v["backend"] == "llamacpp" else v["backend"]
        m = models[v["slug"]]
        artifact = None
        needed = byte_size(v)
        for p in prompts:
            if cutoff and datetime.now().astimezone() >= cutoff:
                logging.info("Reached the end of the scheduled measurement window.")
                return 75
            if p + 128 > (m.get("max_context") or 0):
                logging.info("Skipping unsupported context for %s (%s)", m["name"], p)
                continue
            context = max(8192, 2 ** (p + 127).bit_length())
            if name == "llama.cpp" or args.context_policy == "shared":
                context = p + 128
            test = dict(prompt_tokens=p, gen_tokens=128, context_size=context, repeats=3, batch=1)
            model = {k: m.get(k) for k in ("family", "name", "params_b", "active_params_b", "architecture", "hf_repo")}
            model["id"] = v["slug"]
            record = dict(id=str(uuid.uuid4()), timestamp=datetime.now(timezone.utc).isoformat(), device=device,
                          backend={"name": name, "version": version}, model=model,
                          quant={"name": v["quant"]}, test=test, results=dict.fromkeys((*METRICS, "gen_tps_stdev")),
                          status="error", notes="", aggregation="median", campaign=args.campaign,
                          protocol=2 if name == "ollama" else PROTOCOL, artifact_revision=v.get("revision") or v.get("sha256"))
            if args.resume and any(r.get("protocol", 1) == record["protocol"] and key(r) == key(record) and r["backend"]["version"] == version
                and r["device"] == device and r["status"] in ("ok", "oom")
                and (not args.campaign or args.campaign == r.get("campaign"))
                and r.get("artifact_revision") == record["artifact_revision"] for r in rows):
                continue
            if artifact is None:
                idle()
                if needed and needed > installed_bytes and v["backend"] != "ollama":
                    logging.warning("Deferred %s: weights exceed physical memory; no observed OOM.", v)
                    break
                try:
                    with download_space(v, needed) as ready:
                        if not ready:
                            failures += 1
                            logging.warning("Deferred %s: insufficient free disk with 10 GB reserve.", v)
                            break
                        artifact = backend.prepare(v)
                    if v.get("sha256") and artifact["sha256"] != v["sha256"]:
                        raise ValueError("Artifact hash differs from catalog")
                except Exception as exc:
                    failures += 1
                    logging.error("Artifact preparation failed for %s %s %s: %s", m["name"], name, v["quant"], exc)
                    break
            record["model"].update(file=artifact["file"], sha256=artifact["sha256"][:12],
                                   artifact_repo=v.get("repo"), revision=v.get("revision"))
            count = artifact.get("parameters") or (m["params_b"] * 1e9 if m.get("params_b") else None)
            record["quant"].update(file_size_gb=artifact["bytes"] / 1e9,
                bits_per_weight=artifact["bytes"] * 8 / count if count else None)
            record["measurement"] = {"installed_memory_bytes": installed_bytes,
                 "memory": {"mlx":"MLX peak allocated bytes","ollama":"sampled private runner RSS",
                 "llama.cpp":"sampled llama-bench RSS"}[name], "power": "CPU + GPU, 500 ms" if args.power else None}
            measure(backend, record, artifact, args.power)
            rows.append(record)
            failures += int(record["status"] == "error")
        if args.cleanup and artifact:
            backend.cleanup(v, artifact)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
