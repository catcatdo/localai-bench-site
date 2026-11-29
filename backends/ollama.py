"""Use only the dedicated benchmark daemon and its private model store."""
import json
import logging
from hashlib import sha256
import subprocess
import urllib.request

import psutil
import time

from .common import OLLAMA_STORE, OLLAMA_URL, Monitor, digest_weights, request


def verify_private_daemon():
    pid = int(subprocess.check_output(["lsof", "-nP", "-tiTCP:11541", "-sTCP:LISTEN"], text=True).strip())
    proc = psutil.Process(pid)
    from pathlib import Path
    if Path(proc.environ().get("OLLAMA_MODELS", "")).resolve() != OLLAMA_STORE.resolve():
        raise RuntimeError("Port 11541 must belong to Ollama with the project-local OLLAMA_MODELS directory")
    return pid


def version():
    verify_private_daemon()
    return request(OLLAMA_URL + "/api/version")["version"]


def prepare(variant):
    tag = variant["tag"]
    name, label = tag.rsplit(":", 1)
    name = name if "/" in name else "library/" + name
    manifest = OLLAMA_STORE / "manifests" / "registry.ollama.ai" / name / label
    if not manifest.is_file():
        request(OLLAMA_URL + "/api/pull", {"model": tag, "stream": False})
    layer = next(x for x in json.loads(manifest.read_text())["layers"]
                 if x["mediaType"] == "application/vnd.ollama.image.model")
    blob = OLLAMA_STORE / "blobs" / layer["digest"].replace(":", "-")
    artifact = digest_weights([blob], blob.parent)
    if artifact["sha256"] != layer["digest"].split(":")[1]:
        raise ValueError("Local Ollama weight digest mismatch")
    details = request(OLLAMA_URL + "/api/show", {"model": tag})
    if details["details"]["quantization_level"].lower() != variant["quant"].lower():
        raise ValueError("Registry quantization does not match the catalog")
    artifact.update(path=tag, file=blob.name, parameters=details["model_info"].get("general.parameter_count"))
    return artifact


def sample(artifact, test):
    tag = artifact["path"]
    daemon = verify_private_daemon()
    def generate(prompt, n):
        return request(OLLAMA_URL + "/api/generate", {
            "model": tag, "prompt": prompt, "raw": True, "stream": False,
            "keep_alive": "1m", "options": {"num_ctx": test["context_size"],
                "num_predict": n, "temperature": 0, "seed": 42, "repeat_penalty": 1.0}})

    words = (" the river runs through a green valley where people work and live "
             "the sun rises over the water and a small boat leaves the shore").split()
    ending = ("\n\nWrite a detailed chapter of a novel about a surveyor discovering an abandoned "
              "railway station beside this river. Describe the rooms, the weather and what the surveyor "
              "finds in an old notebook. Continue for at least a thousand words.\n\nChapter One\n\n")
    def prompt_text(count):
        return "".join(" " + words[i % len(words)] for i in range(count)) + ending

    def unload():
        request(OLLAMA_URL + "/api/generate", {"model": tag, "keep_alive": 0, "stream": False})
        for _ in range(200):
            if not request(OLLAMA_URL + "/api/ps")["models"]:
                return
            time.sleep(.1)
        raise RuntimeError("Private runner did not unload")

    target = test["prompt_tokens"]
    try:
        # Observe the actual tokenizer, including BOS. Cache only input text,
        # never KV state. Calibration probes do not enter the statistics.
        counts = artifact.setdefault("prompt_word_counts", {})
        if target not in counts:
            count = max(0, target - 60)
            for _ in range(6):
                probe = generate(prompt_text(count), 1)
                observed = probe["prompt_eval_count"]
                unload()
                if observed == target:
                    counts[target] = count
                    break
                count = max(0, count + target - observed)
            else:
                raise ValueError("Could not construct the requested number of prompt tokens")
        prompt = prompt_text(counts[target])
        with Monitor(daemon, children_only=True) as monitor:
            r = generate(prompt, test["gen_tokens"])
        if r.get("prompt_eval_cached_count", 0):
            raise ValueError("Unexpected reused prompt tokens")
        sample_result = {"prompt_tokens": r["prompt_eval_count"], "gen_tokens": r["eval_count"],
                "prompt_tps": r["prompt_eval_count"] * 1e9 / r["prompt_eval_duration"],
                "gen_tps": r["eval_count"] * 1e9 / r["eval_duration"],
                "load_time_s": r["load_duration"] / 1e9, "ttft_ms": None,
                "peak_memory_gb": monitor.peak / 1e9 or None, "prompt_sha256": sha256(prompt.encode()).hexdigest(), "native":
                {k: v for k, v in r.items() if k.endswith(("_duration", "_count", "_reason"))}}
        # Capture the private runner's placement after timing, before unloading.
        try:
            loaded = request(OLLAMA_URL + "/api/ps", timeout=5)["models"]
            if len(loaded) == 1:
                sample_result["residency"] = {k: loaded[0].get(k) for k in ("size", "size_vram")}
        except (OSError, RuntimeError, KeyError):
            pass
    except BaseException:
        # Preserve the generation diagnostic if the runner also fails to unload.
        try:
            unload()
        except Exception as cleanup_error:
            logging.warning("Private runner cleanup after failure: %s", cleanup_error)
        raise
    unload()
    return sample_result


def cleanup(variant, artifact):
    verify_private_daemon()
    req = urllib.request.Request(OLLAMA_URL + "/api/delete", method="DELETE",
                                 headers={"Content-Type":"application/json"},
                                 data=json.dumps({"model": variant["tag"]}).encode())
    with urllib.request.urlopen(req) as res:
        res.read()
