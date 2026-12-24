"""
src/monitoring/repeat.py
Pemantauan model v2 (repeat purchase). Menjawab dua pertanyaan yang berbeda:

1. Drift input: apakah customer yang dinilai sekarang masih mirip dengan data acuan?
   Diukur dengan PSI per fitur, bisa diketahui saat itu juga.
2. Kalibrasi: apakah jumlah yang order lagi sesuai perkiraan? Baru bisa dijawab setelah
   jendela label 90 hari lewat dan hasilnya dilaporkan.

Drift input saja tidak cukup: tingkat repeat bisa berubah walaupun customer-nya terlihat sama.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.models.calibration import calibration_check

logger = logging.getLogger(__name__)

FEATURES = ("recency_days", "frequency", "monetary", "tenure_days")
SCORE = "repeat_probability"
HORIZON_DAYS = 90
MIN_ROWS = 200          # di bawah ini PSI lebih banyak berisi noise
PSI_WARN, PSI_ALERT = 0.10, 0.25


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------

def _shares(values: Sequence[float], edges: Sequence[float]) -> np.ndarray:
    bins = np.searchsorted(np.asarray(edges, dtype=float), np.asarray(values, dtype=float), side="right")
    return np.bincount(bins, minlength=len(edges) + 1) / len(values)


def build_reference(df: pd.DataFrame, n_bins: int = 10) -> dict:
    """
    Ringkasan distribusi acuan (batas bin + proporsi) yang cukup kecil untuk disimpan di JSON.
    Frequency memakai bin 1 / 2 / 3+ karena hampir semua customer baru order sekali.
    """
    ref = {}
    for col in (*FEATURES, SCORE):
        x = df[col].to_numpy(dtype=float)
        edges = [2.0, 3.0] if col == "frequency" else [
            float(e) for e in np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))]
        ref[col] = {"edges": [round(e, 6) for e in edges],
                    "shares": [round(float(s), 6) for s in _shares(x, [round(e, 6) for e in edges])]}
    return ref


def psi(reference: Sequence[float], current: Sequence[float], eps: float = 1e-4) -> float:
    """Population Stability Index. 0 berarti distribusinya sama."""
    r, c = np.clip(reference, eps, None), np.clip(current, eps, None)
    return float(((c - r) * np.log(c / r)).sum())


def drift_report(df: pd.DataFrame, reference: Mapping[str, Mapping[str, list]]) -> dict:
    """PSI setiap fitur dan skor terhadap acuan. Status mengikuti nilai terburuk."""
    if len(df) < MIN_ROWS:
        return {"n": len(df), "status": "insufficient_data", "features": {}}
    features = {}
    for col, ref in reference.items():
        value = psi(ref["shares"], _shares(df[col], ref["edges"]))
        status = "alert" if value >= PSI_ALERT else "warning" if value >= PSI_WARN else "ok"
        features[col] = {"psi": round(value, 4), "status": status}
    found = {f["status"] for f in features.values()}
    overall = next(s for s in ("alert", "warning", "ok") if s in found or s == "ok")
    return {"n": len(df), "status": overall, "features": features}


# ---------------------------------------------------------------------------
# Penyimpanan
# ---------------------------------------------------------------------------

class RepeatMonitor:
    """Log skor v2 ke SQLite, terima hasil sebenarnya, lalu laporkan drift dan kalibrasi."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS repeat_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, customer_id TEXT,
                recency_days REAL, frequency REAL, monetary REAL, tenure_days REAL,
                repeat_probability REAL NOT NULL, segment TEXT, model_version TEXT,
                ordered_again INTEGER)""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_repeat_customer "
                         "ON repeat_scores (customer_id, ts)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5)

    def log(self, rows: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]],
            now: datetime | None = None) -> None:
        """Simpan satu batch dalam satu transaksi. Kegagalan dicatat, tidak menggagalkan scoring."""
        ts = (now or datetime.now(timezone.utc)).isoformat()
        try:
            data = [(ts, r.get("customer_id"), *(r[f] for f in FEATURES), s[SCORE], s["segment"],
                     s["model_version"]) for r, s in zip(rows, scores, strict=True)]
            with self._lock, closing(self._connect()) as conn, conn:
                conn.executemany(
                    "INSERT INTO repeat_scores (ts, customer_id, recency_days, frequency, monetary, "
                    "tenure_days, repeat_probability, segment, model_version) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", data)
        except Exception as exc:
            logger.warning("RepeatMonitor.log gagal (scoring tetap jalan): %s", exc)

    def record_outcomes(self, outcomes: Mapping[str, bool], now: datetime | None = None) -> int:
        """
        Isi hasil sebenarnya pada skor terakhir tiap customer yang sudah berumur 90 hari.
        Skor yang lebih muda dilewati karena "belum order" belum berarti "tidak order".
        """
        cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=HORIZON_DAYS)).isoformat()
        matched = 0
        with self._lock, closing(self._connect()) as conn, conn:
            for customer_id, ordered in outcomes.items():
                matched += conn.execute(
                    "UPDATE repeat_scores SET ordered_again = ? WHERE id = (SELECT id FROM "
                    "repeat_scores WHERE customer_id = ? AND ts <= ? ORDER BY ts DESC, id DESC LIMIT 1)",
                    (int(ordered), customer_id, cutoff)).rowcount
        return matched

    def report(self, reference: Mapping[str, Any], model_version: str, window_days: int = 30,
               now: datetime | None = None) -> dict:
        """
        Drift dari skor `window_days` terakhir, kalibrasi dari semua skor yang hasilnya sudah ada.
        Hanya versi model yang sedang aktif, supaya model lama tidak ikut terhitung.
        """
        since = ((now or datetime.now(timezone.utc)) - timedelta(days=window_days)).isoformat()
        with closing(self._connect()) as conn:
            recent = pd.read_sql_query("SELECT * FROM repeat_scores WHERE ts >= ? AND model_version = ?",
                                       conn, params=(since, model_version))
            done = pd.read_sql_query("SELECT repeat_probability, ordered_again FROM repeat_scores "
                                     "WHERE ordered_again IS NOT NULL AND model_version = ?",
                                     conn, params=(model_version,))
        drift = (drift_report(recent, reference) if reference
                 else {"n": len(recent), "status": "insufficient_data", "features": {}})
        calibration = (calibration_check(done[SCORE], done["ordered_again"]) if len(done)
                       else {"n": 0, "status": "insufficient_data"})
        return {"window_days": window_days, "model_version": model_version,
                "drift": drift, "calibration": calibration}
