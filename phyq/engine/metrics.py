"""Classification metrics incl. calibration."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def ece_score(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def no_decision_metrics(probs: np.ndarray, y: np.ndarray, n_classes: int, nonfinite_mask) -> Dict:
    """Paper-2 primary convention: a window whose logits are non-finite is a *no decision* and counts as an
    error for its true class (a false negative), without being credited to any class. The paper-1 keys
    (``acc``, ``macro_f1``) keep the legacy convention (nan_to_num, argmax -> class 0) as a sensitivity view."""
    y = np.asarray(y)
    pred = np.asarray(probs).argmax(1).copy()
    bad = np.asarray(nonfinite_mask, dtype=bool)
    if bad.shape[0] != pred.shape[0]:
        raise ValueError(f"nonfinite mask length {bad.shape[0]} != {pred.shape[0]} windows")
    pred[bad] = -1
    labels = list(range(n_classes))
    rec = [float((pred[y == c] == c).mean()) for c in labels if (y == c).any()]
    return {"acc_nd": float((pred == y).mean() * 100) if len(y) else 0.0,
            "macro_f1_nd": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0) * 100),
            "bal_acc_nd": float(np.mean(rec) * 100) if rec else 0.0,
            "nonfinite_windows": int(bad.sum())}


def compute_metrics(probs: np.ndarray, y: np.ndarray, n_classes: int) -> Dict:
    pred = probs.argmax(1)
    eps = 1e-12
    return {
        "acc": float((pred == y).mean() * 100),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(n_classes)), zero_division=0) * 100),
        "bal_acc": float(balanced_accuracy_score(y, pred) * 100),
        "nll": float(-np.log(probs[np.arange(len(y)), y] + eps).mean()),
        "ece": float(ece_score(probs, y) * 100),
        "n": int(len(y)),
        # v10.5: share of windows whose output is non-finite (float32 overflow); argmax maps them to class 0
        "nonfinite": float((~np.isfinite(probs).all(1)).mean() * 100) if len(y) else 0.0,
        "confusion": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }
