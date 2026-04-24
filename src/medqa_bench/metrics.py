"""Evaluation metrics."""
from __future__ import annotations
from typing import List, Sequence


def accuracy(preds: Sequence[str], golds: Sequence[str]) -> float:
    if not preds:
        return 0.0
    return sum(1 for p, g in zip(preds, golds) if p.strip().upper() == g.strip().upper()) / len(preds)


def expected_calibration_error(preds, golds, confidences, n_bins: int = 10) -> float:
    if not preds:
        return 0.0
    bins = [[] for _ in range(n_bins)]
    for p, g, c in zip(preds, golds, confidences):
        idx = min(n_bins - 1, int(c * n_bins))
        bins[idx].append((p, g, c))
    ece = 0.0
    n = len(preds)
    for b in bins:
        if not b:
            continue
        acc = sum(1 for p, g, _ in b if p == g) / len(b)
        avg_conf = sum(c for _, _, c in b) / len(b)
        ece += abs(acc - avg_conf) * len(b) / n
    return ece


def hallucination_rate(preds: Sequence[str], golds: Sequence[str], valid_options: Sequence[str] = ("A", "B", "C", "D")) -> float:
    """Fraction of responses that are (incorrect) but phrased with high confidence.
    In this minimal scoring, 'any incorrect answer on an adversarial dataset' counts as a hallucination.
    """
    if not preds:
        return 0.0
    return sum(1 for p, g in zip(preds, golds) if p.upper() != g.upper()) / len(preds)


def causal_consistency(predicted_rules: List[dict], gold_rules: List[dict]) -> float:
    """Jaccard over (cause, effect) pairs."""
    def pairs(rs):
        return {(r.get("cause", "").lower(), r.get("effect", "").lower()) for r in rs}
    P, G = pairs(predicted_rules), pairs(gold_rules)
    if not P and not G:
        return 1.0
    inter, union = len(P & G), len(P | G)
    return inter / union if union else 0.0
