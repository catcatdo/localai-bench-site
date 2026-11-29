"""Read and verify host conditions before and after each strict sample."""
from functools import lru_cache
import os
import re
import subprocess
import time
import urllib.error

import psutil

from .common import Busy, OLLAMA_URL, checkpoint, request
from scripts.quiet_services import stopped_evidence

PROFILE_LIMITS = {"default": 0, "wired-57344": 57344}


@lru_cache(maxsize=2)
def recommended_working_set(profile):
    script = 'ObjC.import("Metal"); Number($.MTLCreateSystemDefaultDevice().recommendedMaxWorkingSetSize)'
    value = subprocess.check_output(["osascript", "-l", "JavaScript", "-e", script], text=True, timeout=8)
    result = int(value.strip())
    if result <= 0:
        raise ValueError("Metal reported no recommended working set")
    return result


def check_power():
    source = subprocess.check_output(["pmset", "-g", "ps"], text=True, timeout=5)
    settings = subprocess.check_output(["pmset", "-g", "custom"], text=True, timeout=5)
    ac = re.search(r"^AC Power:[ \t]*\n((?:[ \t]+[^\n]*(?:\n|$))+)", settings, re.M)
    low = re.search(r"^\s*lowpowermode\s+(\d+)\s*$", ac[1], re.M) if ac else None
    if "'AC Power'" not in source or not low or low[1] != "0":
        raise Busy("AC power and disabled AC Low Power Mode are required")
    return {"power_source": "AC", "low_power_mode": 0}


def cpu_window():
    # Two sustained snapshots distinguish a busy host from short desktop bursts.
    # Only aggregate CPU counters and counts leave the host.
    own = os.getpid()
    processes = []
    for proc in psutil.process_iter(["name"]):
        try:
            if proc.pid != own:
                proc.cpu_percent(None)
                processes.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    psutil.cpu_percent(None)
    time.sleep(.6)
    active = set()
    for proc in processes:
        try:
            name = (proc.info["name"] or "").lower()
            percent = proc.cpu_percent(None)
            if name in {"llama-server", "llama-bench", "llama-completion", "llama-cli", "ollama-runner"}:
                active.add(proc.pid)
            elif name.startswith("python") and any(arg.startswith(("mlx_lm.", "vllm."))
                    or arg == "backends.mlx" or arg.endswith("/ComfyUI/main.py") for arg in proc.cmdline()):
                active.add(proc.pid)
            elif name in {"ffmpeg", "handbrakecli", "blender"} and percent >= 10:
                active.add(proc.pid)
            elif name != "kernel_task" and percent >= 85:
                active.add(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return psutil.cpu_percent(None), active


def preflight(profile):
    try:
        power = check_power()
        limit = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"], text=True, timeout=5))
        if limit != PROFILE_LIMITS[profile]:
            raise Busy(f"GPU memory sysctl is {limit} MiB, expected {PROFILE_LIMITS[profile]}")
        services = checkpoint()
        if services.get("comfyui") != "offline":
            raise Busy("ComfyUI must be stopped during strict timing")
        services.update(stopped_evidence())
        try:
            private = request(OLLAMA_URL + "/api/ps", timeout=5)
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError):
                raise
            private = {"models": []}
        if not isinstance(private["models"], list) or private["models"]:
            raise Busy("The private Ollama daemon still has a loaded model")
        recommended = recommended_working_set(profile)
        cpu, busy = cpu_window()
        if cpu >= 25 or busy:
            again, repeated = cpu_window()
            if (cpu >= 25 and again >= 25) or (busy & repeated):
                raise Busy("Background compute or sustained CPU load detected")
            cpu = again
        return {**power, "wired_limit_mb": limit, "metal_recommended_working_set_bytes": recommended,
                "services": {**services, "private_ollama_loaded_models": 0},
                "background_cpu_pct": cpu, "sustained_competing_processes": 0}
    except Busy:
        raise
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, psutil.Error, RuntimeError) as exc:
        raise Busy("Could not verify the benchmark host conditions: " + str(exc)) from exc
