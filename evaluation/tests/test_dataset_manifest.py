import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.dataset_manifest import build_manifest, dataset_sha256, verify_manifest


class DatasetManifestTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {
            "dataset_id": "fixture",
            "version": "0.1",
            "status": "pilot_not_benchmark",
            "cases": [{"id": "case-1", "claim": "A dated claim."}],
        }

    def test_manifest_hash_is_stable_across_key_order(self):
        reordered = {
            "cases": [{"claim": "A dated claim.", "id": "case-1"}],
            "status": "pilot_not_benchmark",
            "version": "0.1",
            "dataset_id": "fixture",
        }
        self.assertEqual(dataset_sha256(self.dataset), dataset_sha256(reordered))

    def test_manifest_verifies_unchanged_dataset(self):
        manifest = build_manifest(self.dataset, Path("fixture.json"))
        self.assertTrue(verify_manifest(self.dataset, manifest))

    def test_manifest_rejects_modified_dataset(self):
        manifest = build_manifest(self.dataset, Path("fixture.json"))
        changed = copy.deepcopy(self.dataset)
        changed["cases"][0]["claim"] = "A changed claim."
        self.assertFalse(verify_manifest(changed, manifest))

    def test_manifest_rejects_wrong_version(self):
        manifest = build_manifest(self.dataset, Path("fixture.json"))
        manifest["manifest_version"] = "unknown"
        self.assertFalse(verify_manifest(self.dataset, manifest))

    def test_manifest_rejects_malformed_digest(self):
        manifest = build_manifest(self.dataset, Path("fixture.json"))
        manifest["sha256"] = "not-a-hash"
        self.assertFalse(verify_manifest(self.dataset, manifest))


    def test_cli_writes_valid_json_manifest(self):
        script = Path(__file__).resolve().parents[1] / "dataset_manifest.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            manifest_path = root / "dataset.manifest.json"
            dataset_path.write_text(json.dumps(self.dataset), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(script), str(dataset_path), "--write", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(verify_manifest(self.dataset, manifest))

    def test_cli_verifies_written_manifest(self):
        script = Path(__file__).resolve().parents[1] / "dataset_manifest.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            manifest_path = root / "dataset.manifest.json"
            dataset_path.write_text(json.dumps(self.dataset), encoding="utf-8")
            written = subprocess.run(
                [sys.executable, str(script), str(dataset_path), "--write", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(written.returncode, 0, written.stderr)
            verified = subprocess.run(
                [sys.executable, str(script), str(dataset_path), "--verify", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertIn("DATASET HASH VERIFIED", verified.stdout)

if __name__ == "__main__":
    unittest.main()
