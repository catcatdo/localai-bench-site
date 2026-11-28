"""A fresh subprocess releases all Metal allocations after each run."""
import json
import sys
from importlib.metadata import version as package_version

from .common import native
from .huggingface import prepare, cleanup


def version():
    return f"mlx-lm {package_version('mlx-lm')} / mlx {package_version('mlx')}"


def sample(artifact, test):
    data, _ = native([sys.executable, "-m", "backends.mlx", artifact["path"],
                      str(test["prompt_tokens"]), str(test["gen_tokens"]), str(test["context_size"])])
    return data


def worker():
    import time
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    path, p, g, ctx = sys.argv[1:]
    mx.reset_peak_memory()
    start = time.perf_counter()
    model, tok = load(path)
    mx.eval(model.parameters())
    load_time = time.perf_counter() - start
    # Raw, deterministic token input; benchmark a fixed generation length.
    ids = tok.encode(" one" * int(p), add_special_tokens=False)
    prompt = (ids * (1 + int(p) // len(ids)))[:int(p)]
    tok.eos_token_ids = []
    first = None
    start = time.perf_counter()
    for response in stream_generate(model, tok, prompt, max_tokens=int(g), max_kv_size=int(ctx)):
        if first is None:
            first = (time.perf_counter() - start) * 1000
    print(json.dumps({"prompt_tokens": response.prompt_tokens, "gen_tokens": response.generation_tokens,
         "prompt_tps": response.prompt_tps, "gen_tps": response.generation_tps, "ttft_ms": first,
         "load_time_s": load_time, "peak_memory_gb": mx.get_peak_memory() / 1e9}))


if __name__ == "__main__":
    worker()
