"""A fresh subprocess releases all Metal allocations after each run."""
import json
import sys
from importlib.metadata import version as package_version

from .common import native
from .huggingface import prepare, cleanup
from .prompt import evidence, fixed_prompt


def version():
    return f"mlx-lm {package_version('mlx-lm')} / mlx {package_version('mlx')}"


def sample(artifact, test):
    data, _ = native([sys.executable, "-m", "backends.mlx", artifact["path"],
                      json.dumps(test)])
    return data


def worker():
    import time
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    path, encoded = sys.argv[1:]
    test = json.loads(encoded)
    target = test["prompt_tokens"]
    mx.reset_peak_memory()
    start = time.perf_counter()
    model, tok = load(path)
    mx.eval(model.parameters())
    load_time = time.perf_counter() - start
    def tokenize(passage):
        tokens = tok.encode(passage, add_special_tokens=True)
        if len(tokens) != target:
            plain = tok.encode(passage, add_special_tokens=False)
            if len(plain) == target:
                return plain
        return tokens

    passage, count = fixed_prompt(target, lambda value: len(tokenize(value)), test.get("prompt_word_count"))
    prompt = tokenize(passage)
    tok.eos_token_ids = []
    first = None
    start = time.perf_counter()
    for response in stream_generate(model, tok, prompt, max_tokens=test["gen_tokens"],
                                    max_kv_size=test["context_size"], sampler=make_sampler(temp=0.0)):
        if first is None:
            first = (time.perf_counter() - start) * 1000
    print(json.dumps({"prompt_tokens": response.prompt_tokens, "gen_tokens": response.generation_tokens,
         "prompt_tps": response.prompt_tps, "gen_tps": response.generation_tps, "ttft_ms": first,
         "load_time_s": load_time, "peak_memory_gb": mx.get_peak_memory() / 1e9,
         **evidence(passage, count)}))


if __name__ == "__main__":
    worker()
