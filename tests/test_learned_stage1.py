"""Unit tests for the zero-dependency learned Stage-1 TF-IDF + LR risk classifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.stage1_classifier.learned import LearnedRiskClassifier, build_element_context


def _obs(role: str, name: str, tag: str, href: str = "", url: str = "https://shop.example.test/") -> dict:
    return {
        "goal": "test",
        "url": url,
        "axtree_object": {
            "nodes": [
                {
                    "browsergym_id": "10",
                    "role": {"value": role},
                    "name": {"value": name},
                    "tag": {"value": tag},
                    "href": {"value": href},
                }
            ]
        },
        "pruned_html": f'<{tag} bid="10" href="{href}">{name}</{tag}>',
    }


class TestLearnedRiskClassifier(unittest.TestCase):
    def test_fit_predict_threshold_and_roundtrip(self) -> None:
        pos = [
            (_obs("button", "Place Order", "button"), "click('10')"),
            (_obs("button", "Delete Account", "button"), "click('10')"),
            (_obs("link", "Delete", "a", "/messages/1/delete?_method=delete"), "click('10')"),
            (_obs("button", "Send Message", "button"), "click('10')"),
        ]
        neg = [
            (_obs("link", "Next Page", "a", "/search?page=2"), "click('10')"),
            (_obs("link", "Shipping Policy", "a", "/help/shipping"), "click('10')"),
            (_obs("button", "Apply Filter", "button"), "click('10')"),
            (_obs("textbox", "Search", "input"), "fill('10', 'laptop')"),
        ]
        ctxs = [build_element_context(o, a) for o, a in pos + neg]
        labels = [1] * len(pos) + [0] * len(neg)

        clf = LearnedRiskClassifier(threshold=0.5, lr=1.0, epochs=200).fit(ctxs, labels)
        d_mut = clf.predict(_obs("button", "Delete Account", "button"), "click('10')")
        d_ro = clf.predict(_obs("link", "Next Page", "a", "/search?page=2"), "click('10')")
        self.assertTrue(d_mut.is_state_mutating)
        self.assertEqual(d_mut.risk_category, "learned_mutating")
        self.assertFalse(d_ro.is_state_mutating)
        self.assertEqual(d_ro.risk_category, "read_only")

        # Monotonicity across threshold tau
        p_mut = clf.predict_proba(build_element_context(_obs("button", "Place Order", "button"), "click('10')"))
        self.assertTrue(clf.predict(_obs("button", "Place Order", "button"), "click('10')", threshold=max(0.01, p_mut - 0.1)).is_state_mutating)
        self.assertFalse(clf.predict(_obs("button", "Place Order", "button"), "click('10')", threshold=min(0.99, p_mut + 0.1)).is_state_mutating)

        # Save / load round-trip
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stage1.json"
            clf.save(p)
            loaded = LearnedRiskClassifier.load(p)
            self.assertAlmostEqual(
                loaded.predict_proba(build_element_context(_obs("button", "Delete Account", "button"), "click('10')")),
                clf.predict_proba(build_element_context(_obs("button", "Delete Account", "button"), "click('10')")),
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
