#!/usr/bin/env python3
"""Run one isolated, independently attributable benchmark at a time."""
import argparse
import fcntl
import importlib
import json
import logging
import os
import re
import signal
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml
import psutil

from backends.common import Busy, CACHE, OLLAMA_STORE, ROOT, hardware, oom_error, thermal
from backends.conditions import PROFILE_LIMITS, preflight
from backends.prompt import RECIPE, evidence, text
from export import aggregate, atomic, export_locked, journal_lock, key
from scripts.quiet_services import quiet_services, recover_quiet_services

RESULTS = ROOT / "results"
METRICS = ("prompt_tps", "gen_tps", "ttft_ms", "load_time_s", "peak_memory_gb", "avg_power_w")
PROTOCOL = 5
REPEATS = 5
COOLDOWN_S = 30
DISK_RESERVE = 10_000_000_000
cutoff = None


def remaining_download(variant, expected, *, count_partials=True):
    if variant["backend"] == "ollama":
        digest = variant.get("sha256")
        if not digest:
            return expected
        blob = OLLAMA_STORE / "blobs" / ("sha256-" + digest)
        cached = blob.stat().st_size if blob.is_file() else 0
    else:
        folder = CACHE / "weights" / variant["repo"] / variant["revision"] / variant["quant"]
        if not count_partials and variant["backend"] == "mlx":
            # The pinned snapshot byte count includes tokenizer and configuration
            # files. Verify the selected Hub tree, including every weight shard.
            import hashlib
            tree = folder / ".cache" / "huggingface" / "trees" / (variant["revision"] + ".json")
            try:
                files = json.loads(tree.read_text())["files"]
                suffixes = (".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken", ".vocab", ".merges")
                pinned = {name: info for name, info in files.items() if name.endswith(suffixes)}
                if (not any(name.endswith(".safetensors") for name in pinned)
                        or sum(entry["size"] for entry in pinned.values()) != expected):
                    return expected
                for name, entry in pinned.items():
                    path = folder / name
                    if not path.resolve().is_relative_to(folder.resolve()) or path.stat().st_size != entry["size"]:
                        return expected
                    with path.open("rb") as handle:
                        if "lfs_sha256" in entry:
                            if hashlib.file_digest(handle, "sha256").hexdigest() != entry["lfs_sha256"]:
                                return expected
                        else:
                            digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
                            if hashlib.file_digest(handle, lambda: digest).hexdigest() != entry["blob_id"]:
                                return expected
            except (OSError, ValueError, TypeError, KeyError):
                return expected
            return 0
        cached = 0
        for path in folder.rglob("*"):
            if path.suffix not in (".safetensors", ".gguf") and not (count_partials and path.suffix == ".incomplete"):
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
    if variant["slug"] == "gpt-oss-120b":
        # The paired-profile wrapper qualifies physical storage and stages these
        # weights before lending its lock. Never redownload them on a capacity estimate.
        ready = expected > 0 and remaining_download(variant, expected, count_partials=False) == 0
        if ready and variant["backend"] != "ollama":
            from huggingface_hub import constants
            previous = constants.HF_HUB_OFFLINE
            constants.HF_HUB_OFFLINE = True
            try:
                yield True
            finally:
                constants.HF_HUB_OFFLINE = previous
        else:
            yield ready
        return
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


def reconcile():
    """A durable raw record can reconstruct the journal after any interruption."""
    with journal_lock():
        raw = [json.loads(p.read_text())["record"] for p in (RESULTS / "raw").glob("*.json")]
        raw.sort(key=lambda x: x["timestamp"])
        atomic(RESULTS / "results.jsonl", "".join(json.dumps(r) + "\n" for r in raw))
        export_locked()
    return raw


def persist(record, samples, warmup, artifact, thermal_state):
    raw = {"record": record, "samples": samples, "warmup": warmup,
           "weights": artifact["weights"], "thermal": thermal_state}
    with journal_lock():
        atomic(RESULTS / "raw" / f"{record['id']}.json", json.dumps(raw, indent=2, allow_nan=False) + "\n")
        with (RESULTS / "results.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        export_locked()


def measure(backend, record, artifact, power):
    samples, warmup = [], None
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    thermal_state = [thermal()]
    metadata = record["measurement"]
    before = None
    def conditions():
        state = preflight(metadata["gpu_memory_profile"])
        if state["wired_limit_mb"] != metadata["wired_limit_mb"]:
            raise Busy("The GPU memory limit changed during the workload")
        return state
    try:
        for index in range(record["test"]["repeats"] + 1):
            before = conditions()
            if index == 0:
                record["preflight"] = before
                logging.info("Preflight: %s", before)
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
            sample["conditions_before"] = before
            sample["conditions_after"] = conditions()
            record["postflight"] = sample["conditions_after"]
            for field in ("prompt_tokens", "gen_tokens"):
                if sample[field] != record["test"][field]:
                    raise ValueError(f"Observed {sample[field]} {field}, requested {record['test'][field]}")
            observed_prompt = evidence(text(sample["prompt_word_count"]), sample["prompt_word_count"])
            if (sample["prompt_sha256"] != observed_prompt["prompt_sha256"] or
                any(record["test"].get(k, v) != v for k, v in observed_prompt.items())):
                raise ValueError("Prompt bytes differ from the fixed reference")
            record["test"].update(observed_prompt)
            if index == 0:
                warmup = sample
            else:
                samples.append(sample)
            time.sleep(COOLDOWN_S)
        record["results"].update(aggregate(samples, with_range=True))
        residency = [s["residency"] for s in samples if s.get("residency")]
        if residency:
            record["measurement"]["ollama_reported_residency_bytes"] = residency
            if any(isinstance(r.get("size_vram"), int) and isinstance(r.get("size"), int)
                   and r["size_vram"] < r["size"] for r in residency):
                record["notes"] += " Ollama reported partial GPU residency."
        record["status"] = "ok"
    except Busy:
        raise
    except Exception as exc:
        # A power, service or memory-profile change invalidates even a failed sample.
        if before is None:
            raise Busy("Could not verify conditions before the first sample") from exc
        record["last_sample_preflight"] = before
        record["postflight"] = conditions()
        record["status"] = "oom" if oom_error(str(exc)) else "error"
        record["notes"] = re.sub(r"https?://[^\s]+", "[download URL]", str(exc)).replace(
            str(ROOT), "$PROJECT").replace(str(Path.home()), "~")[:1800]
        logging.error("%s", exc)
        time.sleep(COOLDOWN_S)
    thermal_state.append(thermal())
    if any(("warning level" in x.lower() and "No thermal warning" not in x and "Failed" not in x)
           or ("CPU_Speed_Limit" in x and "CPU_Speed_Limit = 100" not in x) for x in thermal_state):
        record["notes"] += " Thermal warning or CPU speed limit reported by pmset."
    if any("Failed to get" in x for x in thermal_state):
        record["notes"] += " Thermal telemetry unavailable."
    record["notes"] = record["notes"].strip()
    # Reaching persistence means each attempted sample passed both service checks.
    metadata["comfyui_during"] = record["postflight"]["services"]["comfyui"]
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
    parser.add_argument("--gpu-lock-fd", type=int, help="Use the campaign wrapper's inherited GPU lock")
    parser.add_argument("--gpu-memory-profile", choices=("default", "wired-57344"), default="default")
    parser.add_argument("--stop-at-hour", type=int, choices=range(24),
                        help="Finish the current workload at this next local hour, then exit 75")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-comfyui-evidence", action="store_true",
                        help="Only resume from rows with verified ComfyUI process and port shutdown")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--power", action="store_true", help="Use previously authorized sudo -n powermetrics")
    args = parser.parse_args()
    (RESULTS / "raw").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    lock_path = RESULTS / ".lock"
    if args.gpu_lock_fd is None:
        if args.gpu_memory_profile != "default":
            parser.error("The elevated profile requires the guarded 120B wrapper")
        lock = lock_path.open("a")
    else:
        lock = os.fdopen(os.dup(args.gpu_lock_fd), "a")
        if not os.path.samestat(os.fstat(lock.fileno()), lock_path.stat()):
            parser.error("Inherited descriptor does not belong to the benchmark GPU lock")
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
    recover_quiet_services()
    rows = reconcile()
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
        if v["slug"] == "gpt-oss-120b" and args.gpu_lock_fd is None:
            logging.warning("Deferred 120B: use the guarded paired-profile wrapper.")
            failures += 1
            continue
        if args.gpu_memory_profile != "default" and v["slug"] != "gpt-oss-120b":
            parser.error("The elevated profile is only used for the 120B comparison")
        backend = importlib.import_module("backends." + v["backend"])
        if v["backend"] not in versions:
            versions[v["backend"]] = backend.version()
        version = versions[v["backend"]]
        name = "llama.cpp" if v["backend"] == "llamacpp" else v["backend"]
        m = models[v["slug"]]
        with ExitStack() as services:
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
                test = dict(prompt_tokens=p, gen_tokens=128, context_size=context, repeats=REPEATS, batch=1,
                            warmups=1, cooldown_s=COOLDOWN_S, temperature=0, prompt_recipe=RECIPE)
                reference = next((r["test"] for r in rows if r.get("protocol") == PROTOCOL
                    and r["model"]["id"] == v["slug"] and r["test"]["prompt_tokens"] == p
                    and r["test"].get("prompt_recipe") == RECIPE and "prompt_sha256" in r["test"]), None)
                if reference:
                    test.update(prompt_sha256=reference["prompt_sha256"], prompt_word_count=reference["prompt_word_count"])
                model = {k: m.get(k) for k in ("family", "name", "params_b", "active_params_b", "architecture", "hf_repo")}
                model["id"] = v["slug"]
                record = dict(id=str(uuid.uuid4()), timestamp=datetime.now(timezone.utc).isoformat(), device=device,
                              backend={"name": name, "version": version}, model=model,
                              quant={"name": v["quant"]}, test=test, results=dict.fromkeys((*METRICS, "gen_tps_stdev",
                                  "gen_tps_min", "gen_tps_max", "gen_tps_variation_pct",
                                  "prompt_tps_min", "prompt_tps_max", "prompt_tps_variation_pct")),
                              status="error", notes="", aggregation="median", campaign=args.campaign,
                              protocol=PROTOCOL, artifact_revision=v.get("revision") or v.get("sha256"),
                              measurement={"gpu_memory_profile": args.gpu_memory_profile,
                                           "wired_limit_mb":PROFILE_LIMITS[args.gpu_memory_profile]})
                if args.resume and any(r.get("protocol", 1) == record["protocol"] and key(r) == key(record) and r["backend"]["version"] == version
                    and r["device"] == device and r["status"] in ("ok", "oom")
                    and (not args.require_comfyui_evidence or r.get("measurement", {}).get("comfyui_during") == "offline")
                    and (not args.campaign or args.campaign == r.get("campaign"))
                    and r.get("artifact_revision") == record["artifact_revision"] for r in rows):
                    continue
                if artifact is None:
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
                    service_state = services.enter_context(quiet_services())
                initial_state = preflight(args.gpu_memory_profile)
                record["measurement"].update(wired_limit_mb=initial_state["wired_limit_mb"],
                    comfyui_before=service_state["comfyui_before"], ollama_models_unloaded=len(service_state["ollama_unloaded"]))
                record["model"].update(file=artifact["file"], sha256=artifact["sha256"][:12],
                                       artifact_repo=v.get("repo"), revision=v.get("revision"))
                count = artifact.get("parameters") or (m["params_b"] * 1e9 if m.get("params_b") else None)
                record["quant"].update(file_size_gb=artifact["bytes"] / 1e9,
                    bits_per_weight=artifact["bytes"] * 8 / count if count else None)
                record["measurement"].update({"installed_memory_bytes": installed_bytes,
                     "memory": {"mlx":"MLX peak allocated bytes","ollama":"sampled private runner RSS",
                     "llama.cpp":"sampled private llama-server RSS"}[name], "power": "CPU + GPU, 500 ms" if args.power else None})
                try:
                    measure(backend, record, artifact, args.power)
                except Busy as exc:
                    logging.warning("Discarded interrupted workload %s: %s", m["name"], exc)
                    return 75
                rows.append(record)
                failures += int(record["status"] == "error")
        if args.cleanup and artifact:
            backend.cleanup(v, artifact)
    return int(failures > 0)


if __name__ == "__main__":
    def stop(signum, frame):
        raise SystemExit(75)
    signal.signal(signal.SIGTERM, stop)
    try:
        raise SystemExit(main())
    except Busy as exc:
        logging.warning("Measurement deferred: %s", exc)
        raise SystemExit(75)
