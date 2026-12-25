"""Lightweight learned Stage-1 risk classifier (zero-dependency TF-IDF + Logistic Regression).

Predicts P(state_mutating | element_context) with a tunable threshold tau so AG4
can trade off Stage-2 token savings against miss rate on mutating buttons/links.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.stage1_classifier.reversibility import (
    ReversibilityDecision,
    classify_action_reversibility,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    """Tokenize element context into lowercase unigrams plus adjacent bigrams."""
    uni = _TOKEN_RE.findall((text or "").lower())
    bi = [f"{uni[i]}_{uni[i + 1]}" for i in range(len(uni) - 1)]
    return uni + bi


def build_element_context(obs: dict[str, Any], action: str) -> str:
    """Extract compact text context from action type and target element attributes."""
    meta = classify_action_reversibility(obs, action)
    parts = [
        f"act_{meta.action_type}",
        f"role_{meta.target_role}",
        f"tag_{meta.target_tag}",
        f"name {meta.target_name}",
        f"href {meta.target_href}",
        f"url {obs.get('url', '')}",
    ]
    if "true" in action.lower() and meta.action_type == "fill":
        parts.append("press_enter_true")
    return " ".join(p for p in parts if p.strip())


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class LearnedRiskClassifier:
    """Binary TF-IDF + L2-regularized Logistic Regression Stage-1 classifier."""

    def __init__(self, threshold: float = 0.5, l2: float = 1e-3, lr: float = 0.5, epochs: int = 120) -> None:
        self.threshold = float(threshold)
        self.l2 = float(l2)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.weights: list[float] = []
        self.bias: float = 0.0

    def _featurize(self, text: str) -> dict[int, float]:
        toks = _tokenize(text)
        counts = Counter(toks)
        feats: dict[int, float] = {}
        norm_sq = 0.0
        for tok, cnt in counts.items():
            idx = self.vocab.get(tok)
            if idx is None:
                continue
            val = (1.0 + math.log(cnt)) * self.idf[tok]
            feats[idx] = val
            norm_sq += val * val
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in feats:
                feats[idx] *= inv_norm
        return feats

    def fit(self, contexts: list[str], labels: list[int], min_df: int = 1) -> "LearnedRiskClassifier":
        """Fit TF-IDF vocabulary and logistic weights with batch gradient descent."""
        n = len(contexts)
        if n == 0 or n != len(labels):
            raise ValueError("contexts and labels must be non-empty and equal length")

        df: Counter[str] = Counter()
        for ctx in contexts:
            for tok in set(_tokenize(ctx)):
                df[tok] += 1

        vocab_tokens = sorted(t for t, c in df.items() if c >= min_df)
        self.vocab = {t: i for i, t in enumerate(vocab_tokens)}
        self.idf = {t: math.log((1.0 + n) / (1.0 + df[t])) + 1.0 for t in vocab_tokens}
        self.weights = [0.0] * len(vocab_tokens)
        self.bias = 0.0

        X = [self._featurize(ctx) for ctx in contexts]
        inv_n = 1.0 / n
        for _ in range(self.epochs):
            grad_w = [0.0] * len(self.weights)
            grad_b = 0.0
            for xi, yi in zip(X, labels):
                z = self.bias
                for idx, val in xi.items():
                    z += self.weights[idx] * val
                err = _sigmoid(z) - float(yi)
                grad_b += err
                for idx, val in xi.items():
                    grad_w[idx] += err * val
            for idx in range(len(self.weights)):
                self.weights[idx] -= self.lr * (grad_w[idx] * inv_n + self.l2 * self.weights[idx])
            self.bias -= self.lr * (grad_b * inv_n)
        return self

    def predict_proba(self, context: str) -> float:
        """Return P(state_mutating | context)."""
        feats = self._featurize(context)
        z = self.bias
        for idx, val in feats.items():
            z += self.weights[idx] * val
        return _sigmoid(z)

    def predict(self, obs: dict[str, Any], action: str, threshold: float | None = None) -> ReversibilityDecision:
        """Classify an action into a ReversibilityDecision using threshold tau."""
        tau = self.threshold if threshold is None else float(threshold)
        meta = classify_action_reversibility(obs, action)
        ctx = build_element_context(obs, action)
        prob = self.predict_proba(ctx)
        is_mut = prob >= tau
        return ReversibilityDecision(
            is_state_mutating=is_mut,
            risk_category="learned_mutating" if is_mut else "read_only",
            matched_rule=f"tfidf_lr(p={prob:.3f},tau={tau:.2f})",
            action_type=meta.action_type,
            target_bid=meta.target_bid,
            target_role=meta.target_role,
            target_name=meta.target_name,
            target_tag=meta.target_tag,
            target_href=meta.target_href,
        )

    def save(self, path: Path) -> None:
        """Persist trained vocabulary, IDF weights, and logistic parameters as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "threshold": self.threshold,
            "l2": self.l2,
            "lr": self.lr,
            "epochs": self.epochs,
            "vocab": self.vocab,
            "idf": self.idf,
            "weights": self.weights,
            "bias": self.bias,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LearnedRiskClassifier":
        """Load a persisted LearnedRiskClassifier from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        clf = cls(
            threshold=float(data["threshold"]),
            l2=float(data["l2"]),
            lr=float(data["lr"]),
            epochs=int(data["epochs"]),
        )
        clf.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        clf.idf = {str(k): float(v) for k, v in data["idf"].items()}
        clf.weights = [float(w) for w in data["weights"]]
        clf.bias = float(data["bias"])
        return clf
