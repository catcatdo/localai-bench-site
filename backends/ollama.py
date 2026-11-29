"""Use only the dedicated benchmark daemon and its private model store."""
import json
import logging
import subprocess
import urllib.request

import psutil
import time

from .common import OLLAMA_STORE, OLLAMA_URL, Monitor, digest_weights, request
from .prompt import evidence, fixed_prompt, text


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


def pull(tag):
    body = json.dumps({"model": tag, "stream": True}).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/pull", data=body,
                                 headers={"Content-Type": "application/json"})
    # The timeout applies to a stalled socket read, not the whole weight transfer.
    with urllib.request.urlopen(req, timeout=1800) as response:
        for line in response:
            update = json.loads(line)
            if "error" in update:
                raise RuntimeError(update["error"])
            if update.get("status") == "success":
                return
    raise RuntimeError(f"Private model transfer ended before Ollama confirmed {tag}")


def prepare(variant):
    tag = variant["tag"]
    name, label = tag.rsplit(":", 1)
    name = name if "/" in name else "library/" + name
    manifest = OLLAMA_STORE / "manifests" / "registry.ollama.ai" / name / label
    if not manifest.is_file():
        pull(tag)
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
        def count_tokens(passage):
            probe = generate(passage, 1)
            unload()
            return probe["prompt_eval_count"]

        count = test.get("prompt_word_count")
        if count is None:
            prompt, count = fixed_prompt(target, count_tokens)
        else:
            prompt = text(count)
        with Monitor(daemon, children_only=True) as monitor:
            r = generate(prompt, test["gen_tokens"])
        if r.get("prompt_eval_cached_count", 0):
            raise ValueError("Unexpected reused prompt tokens")
        sample_result = {"prompt_tokens": r["prompt_eval_count"], "gen_tokens": r["eval_count"],
                "prompt_tps": r["prompt_eval_count"] * 1e9 / r["prompt_eval_duration"],
                "gen_tps": r["eval_count"] * 1e9 / r["eval_duration"],
                "load_time_s": r["load_duration"] / 1e9, "ttft_ms": None,
                "peak_memory_gb": monitor.peak / 1e9 or None, **evidence(prompt, count), "native":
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
