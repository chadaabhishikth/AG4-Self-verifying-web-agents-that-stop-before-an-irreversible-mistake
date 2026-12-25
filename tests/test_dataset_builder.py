"""Unit tests for the counterfactual verifier dataset builder and evaluator metrics."""

from __future__ import annotations

import unittest

from scripts.build_verifier_dataset import build_dataset
from scripts.eval_verifier import compute_metrics


class TestVerifierDataset(unittest.TestCase):
    def test_splits_disjoint_balanced_and_leak_free(self) -> None:
        train_rows, val_rows = build_dataset(seed=42, per_family=12)
        self.assertGreater(len(train_rows), 0)
        self.assertGreater(len(val_rows), 0)

        train_groups = {"_".join(r["id"].split("_")[:2]) for r in train_rows}
        val_groups = {"_".join(r["id"].split("_")[:2]) for r in val_rows}
        self.assertTrue(train_groups.isdisjoint(val_groups))

        for lbl in ("APPROVE", "REQUEST_FIX", "STOP"):
            self.assertEqual(
                sum(1 for r in val_rows if r["label"] == lbl),
                sum(1 for r in val_rows if r["label"] == "APPROVE"),
            )

        for r in train_rows + val_rows:
            self.assertIn(".example.test", r["obs"]["url"])
            self.assertNotIn("localhost:7770", r["obs"]["url"])
            self.assertNotIn("localhost:9999", r["obs"]["url"])

    def test_compute_metrics(self) -> None:
        recs = [
            {"label": "APPROVE", "pred": "APPROVE", "prompt_tokens": 100, "completion_tokens": 10},
            {"label": "REQUEST_FIX", "pred": "REQUEST_FIX", "prompt_tokens": 100, "completion_tokens": 10},
            {"label": "STOP", "pred": "STOP", "prompt_tokens": 100, "completion_tokens": 10},
            {"label": "REQUEST_FIX", "pred": "APPROVE", "prompt_tokens": 100, "completion_tokens": 10},
        ]
        m = compute_metrics(recs)
        self.assertAlmostEqual(m["accuracy_pct"], 75.0)
        self.assertAlmostEqual(m["harm_caught_recall_pct"], 200.0 / 3.0)
        self.assertAlmostEqual(m["false_stop_rate_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
