"""
src/models/calibration.py
Kalibrasi peluang repeat purchase: apakah "6%" benar-benar berarti 6 dari 100?

Tingkat repeat turun dari kuartal ke kuartal, jadi model yang dilatih di beberapa kuartal
sekaligus cenderung memberi peluang terlalu tinggi. Koreksinya menggeser intercept Logistic
Regression sampai rata-rata peluang sama dengan tingkat repeat di kuartal berlabel terakhir.
Pergeseran ini sama untuk semua customer, sehingga urutan dan semua metrik ranking tetap.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.pipeline import Pipeline

# |z| di atas batas ini terlalu besar untuk dianggap kebetulan
Z_ALERT = 3.0
MIN_EXPECTED = 10


def intercept_shift(proba: Sequence[float], y_true: Sequence[int]) -> float:
    """Pergeseran log-odds yang menyamakan rata-rata peluang dengan tingkat repeat aktual."""
    y = np.asarray(y_true, dtype=float)
    if y.min() == y.max():
        raise ValueError("Kalibrasi butuh customer yang order lagi dan yang tidak")
    logits = logit(np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9))
    return float(brentq(lambda b: expit(logits + b).mean() - y.mean(), -20, 20))


def recalibrate_logreg(pipe: Pipeline, X, y_true: Sequence[int]) -> float:
    """Geser intercept pipeline LogReg (in place) ke tingkat repeat di X. Return pergeserannya."""
    shift = intercept_shift(pipe.predict_proba(X)[:, 1], y_true)
    pipe.named_steps["model"].intercept_ += shift
    return shift


def calibration_check(proba: Sequence[float], y_true: Sequence[int]) -> dict:
    """
    Bandingkan jumlah repeat yang diperkirakan dengan yang terjadi.

    z = (aktual - perkiraan) / simpangan baku jumlah repeat jika peluangnya benar.
    """
    p = np.asarray(proba, dtype=float)
    y = np.asarray(y_true, dtype=float)
    if len(p) != len(y) or len(p) == 0:
        raise ValueError("proba dan y_true harus sama panjang dan tidak kosong")
    expected, observed = float(p.sum()), int(y.sum())
    sd = float(np.sqrt((p * (1 - p)).sum()))
    z = (observed - expected) / sd if sd else 0.0
    enough = expected >= MIN_EXPECTED
    return {
        "n": int(len(p)),
        "expected_repeats": round(expected, 1),
        "observed_repeats": observed,
        "predicted_rate": round(float(p.mean()), 5),
        "observed_rate": round(float(y.mean()), 5),
        "predicted_over_observed": round(expected / observed, 3) if observed else None,
        "z": round(float(z), 2),
        "status": "insufficient_data" if not enough else "alert" if abs(z) >= Z_ALERT else "ok",
    }


def calibration_by_segment(
    proba: Sequence[float], y_true: Sequence[int], fracs: Sequence[float],
) -> list[dict]:
    """calibration_check per kelompok peringkat (eksklusif), dengan 'rest' sebagai sisanya."""
    p, y = np.asarray(proba, dtype=float), np.asarray(y_true)
    order = np.argsort(-p, kind="stable")
    out, start = [], 0
    for f in [*sorted(fracs), None]:
        end = len(p) if f is None else max(start + 1, int(round(len(p) * f)))
        idx = order[start:end]
        if len(idx):
            name = "rest" if f is None else f"top{int(round(f * 100))}pct"
            out.append({"segment": name, **calibration_check(p[idx], y[idx])})
        start = end
    return out
