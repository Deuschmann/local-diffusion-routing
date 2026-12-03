"""Tests for the groupwise test boundary and amended-protocol provenance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .fast_suite import group_paths, protocol_for, seal_group
from .runner import digest, json_save


class FastProtocolTests(unittest.TestCase):
    def test_short_search_preserves_five_seed_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old", root / "new"
            original = {"environment": {"test": True}, "source_sha256": {"test": "abc"},
                        "epochs": 250, "microbatch": 16, "seeds": [0, 1, 2, 3, 4]}
            json_save(old / "protocol.json", original)
            with patch("scale500.fast_suite.environment", return_value=original["environment"]), \
                    patch("scale500.fast_suite.sources", return_value=original["source_sha256"]):
                result = protocol_for(old, new, 64, 80)
            self.assertEqual(result["epochs"], 250)
            self.assertEqual(result["seeds"], [0, 1, 2, 3, 4])
            self.assertEqual(result["tuning_epochs"], 80)
            self.assertEqual(result["microbatch"], 64)
            self.assertEqual(json.loads((old / "protocol.json").read_text()), original)

    def test_group_requires_all_distinct_seeds_and_bound_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = {"seeds": [0, 1, 2, 3, 4]}
            paths = []
            for seed in range(5):
                path = root / f"seed_{seed}"
                json_save(path / "job.json", {"seed": seed, "phase": "final", "task": "func",
                                               "model": {"mode": "sender"}, "protocol_sha256": digest(protocol)})
                json_save(path / "complete.json", {"seed": seed})
                paths.append(path)
            json_save(root / "selection.json", {"func/sender": {"lr": .001}})
            with patch("scale500.fast_suite.verify_complete") as verify:
                with self.assertRaises(RuntimeError):
                    seal_group(root, "func/sender", paths[:-1], protocol)
                verify.assert_not_called()
                seal = seal_group(root, "func/sender", paths, protocol)
                self.assertEqual(verify.call_count, 5)
            frozen = json.loads(seal.read_text())
            self.assertEqual(len(frozen["runs"]), 5)
            self.assertEqual(len(group_paths(paths)["func/sender"]), 5)
            json_save(paths[0] / "complete.json", {"tampered": True})
            with patch("scale500.fast_suite.verify_complete"):
                with self.assertRaises(RuntimeError):
                    seal_group(root, "func/sender", paths, protocol)


if __name__ == "__main__":
    unittest.main()
