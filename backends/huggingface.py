"""Download only declared artifacts into a benchmark-owned cache."""
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from .common import CACHE, digest_weights


def prepare(v):
    repo, rev = v["repo"], v["revision"]
    directory = CACHE / "weights" / repo / rev / v["quant"]
    if v["backend"] == "mlx":
        snapshot_download(repo, revision=rev, local_dir=directory,
                          allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt",
                                          "*.jinja", "*.tiktoken", "*.vocab", "*.merges"])
        weights = sorted(directory.glob("*.safetensors"))
        path = directory
    else:
        names = v.get("files") or [v["file"]]
        if isinstance(names[0], dict):
            names = [f.get("file") or f["name"] for f in names]
        weights = [Path(hf_hub_download(repo, filename=f, revision=rev, local_dir=directory)) for f in names]
        path = weights[0]
    artifact = digest_weights(weights, directory)
    artifact.update(path=str(path), file=v.get("file") or ", ".join(p.name for p in weights), cache_dir=directory)
    return artifact


def cleanup(v, artifact):
    path = Path(artifact["cache_dir"]).resolve()
    if path.is_relative_to((CACHE / "weights").resolve()):
        shutil.rmtree(path)
