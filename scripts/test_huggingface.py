"""Exercise Hugging Face downloads into a symlinked weights directory offline."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backends import huggingface


class SymlinkedWeights(unittest.TestCase):
    def test_real_download_path_preserves_manifest_name_and_scoped_cleanup(self):
        name = "gguf/small-q4.gguf"
        body = b"sample GGUF"
        digest = hashlib.sha256(body).hexdigest()
        variant = {"backend": "llamacpp", "repo": "test/model", "revision": "a" * 40,
                   "quant": "Q4_K_M", "file": name, "files": [{"file": name, "sha256": digest}]}
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "project" / ".cache"
            cache.mkdir(parents=True)
            storage = Path(temp) / "volume" / "weights"
            storage.mkdir(parents=True)
            link = cache / "weights"
            link.symlink_to(storage, target_is_directory=True)
            revision_dir = storage / variant["repo"] / variant["revision"]
            sibling = revision_dir / "Q8_0" / "keep.gguf"
            sibling.parent.mkdir(parents=True)
            sibling.write_bytes(b"other quantization")

            def download(repo, *, filename, revision, local_dir):
                self.assertEqual((repo, revision, filename), (variant["repo"], variant["revision"], name))
                path = (Path(local_dir) / filename).resolve()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
                return str(path)

            with patch.object(huggingface, "CACHE", cache), \
                    patch.object(huggingface, "hf_hub_download", side_effect=download) as fetch:
                artifact = huggingface.prepare(variant)
                fetch.assert_called_once()
                self.assertEqual(artifact["file"], name)
                self.assertEqual(artifact["weights"], [{"file": name, "bytes": len(body), "sha256": digest}])
                self.assertEqual(artifact["sha256"], digest)
                self.assertEqual(Path(artifact["path"]).read_bytes(), body)
                huggingface.cleanup(variant, artifact)

            self.assertFalse((revision_dir / variant["quant"]).exists())
            self.assertTrue(link.is_symlink())
            self.assertEqual(sibling.read_bytes(), b"other quantization")
