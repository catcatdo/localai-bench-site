"""Measure prefill separately and decode with an already populated KV cache."""
import subprocess
from .common import native
from .huggingface import prepare, cleanup


def version():
    result = subprocess.run(["llama-bench", "--version"], capture_output=True, text=True, check=True)
    return next(x.removeprefix("version: ") for x in (result.stdout + result.stderr).splitlines()
                if x.startswith("version:"))


def sample(artifact, test):
    base = ["llama-bench", "-m", artifact["path"], "-r", "1", "-ngl", "99",
            "--no-warmup", "-o", "json"]
    p, g = test["prompt_tokens"], test["gen_tokens"]
    prefill, p_mem = native(base + ["-p", str(p), "-n", "0"])
    decode, g_mem = native(base + ["-p", "0", "-n", str(g), "-d", str(p)])
    pp, tg = prefill[0], decode[0]
    if pp["n_prompt"] != p or tg["n_gen"] != g or tg["n_depth"] != p:
        raise ValueError("llama-bench returned a different workload")
    for row in (pp, tg):
        row.pop("model_filename", None)
    return {"prompt_tokens": pp["n_prompt"], "gen_tokens": tg["n_gen"],
            "prompt_tps": pp["samples_ts"][0], "gen_tps": tg["samples_ts"][0],
            "peak_memory_gb": max((x for x in (p_mem, g_mem) if x), default=None),
            "ttft_ms": None, "load_time_s": None, "native": [pp, tg]}
