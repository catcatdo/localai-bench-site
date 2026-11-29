"""Summarize observed large-model coverage from the published JSON."""
import json
from collections import Counter
from pathlib import Path

from phase2 import LARGE

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ("ollama", "llama.cpp", "mlx")
PROMPTS = {512, 4096, 16384}


def main():
    rows = json.loads((ROOT / "data/attempts.json").read_text())
    phase = [r for r in rows if r.get("campaign") == "phase2"]
    print("New attempts:", len(phase), dict(Counter(r["status"] for r in phase)))
    print("Model | Ollama | llama.cpp | MLX")
    for slug in LARGE:
        cells = []
        for engine in ENGINES:
            subset = [r for r in phase if r["model"]["id"] == slug and r["backend"]["name"] == engine]
            observed = {r["test"]["prompt_tokens"] for r in subset if r["status"] in ("ok", "oom")}
            counts = ", ".join(f"{count} {status}" for status, count in sorted(Counter(r["status"] for r in subset).items()))
            common = {r["test"]["prompt_tokens"] for r in subset if r["status"] in ("ok", "oom")
                      and r["test"]["context_size"] == r["test"]["prompt_tokens"] + 128}
            cells.append(f"{len(observed & PROMPTS)}/3 prompts, {len(common & PROMPTS)}/3 matched windows" + (f" ({counts})" if counts else ""))
        print(" | ".join([slug, *cells]))


if __name__ == "__main__":
    main()
