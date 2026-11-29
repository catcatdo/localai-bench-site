"""Check a small pinned MLX snapshot without external downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from huggingface_hub import is_offline_mode

import bench


class StagedMlxSpace(unittest.TestCase):
    def test_requires_every_pinned_file_and_digest_including_non_weights(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(bench, "CACHE", Path(temp)):
            variant = {"slug": "gpt-oss-120b", "backend": "mlx", "repo": "test/m",
                       "revision": "a" * 40, "quant": "4bit"}
            base = Path(temp) / "weights/test/m" / variant["revision"] / "4bit"
            trees = base / ".cache/huggingface/trees"
            trees.mkdir(parents=True)
            files = {"model-1.safetensors": b"weights1", "model-2.safetensors": b"weights2",
                     "tokenizer.json": b"{}", "config.json": b'{"layers":2}'}
            entries = {}
            for name, body in files.items():
                (base / name).write_bytes(body)
                item = {"size": len(body)}
                if name.endswith(".safetensors"):
                    item["lfs_sha256"] = hashlib.sha256(body).hexdigest()
                else:
                    item["blob_id"] = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
                entries[name] = item
            manifest = trees / (variant["revision"] + ".json")
            manifest.write_text(json.dumps({"files": entries}))
            expected = sum(len(value) for value in files.values())
            offline = is_offline_mode()
            with bench.download_space(variant, expected) as ready:
                self.assertTrue(ready)
                self.assertTrue(is_offline_mode())
            self.assertEqual(is_offline_mode(), offline)
            # Extra and partial files cannot replace even a same-size missing shard.
            shard = base / "model-2.safetensors"
            shard.rename(base / "other.safetensors")
            self.assertGreater(bench.remaining_download(variant, expected, count_partials=False), 0)
            (base / "other.safetensors").rename(shard)
            shard.write_bytes(b"wrongsha")
            self.assertGreater(bench.remaining_download(variant, expected, count_partials=False), 0)
            shard.write_bytes(files[shard.name])
            (base / "config.json").unlink()
            self.assertGreater(bench.remaining_download(variant, expected, count_partials=False), 0)
            (base / "config.json").write_bytes(files["config.json"])
            manifest.unlink()
            self.assertGreater(bench.remaining_download(variant, expected, count_partials=False), 0)
