"""Test pemantauan model v2 (src/monitoring/repeat.py) dan endpoint-nya."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.monitoring.repeat import FEATURES, RepeatMonitor, build_reference, drift_report, psi

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=100)
V = "test-1"


def _frame(n=1000, seed=0, recency=100.0):
    rng = np.random.default_rng(seed)
    r = rng.exponential(recency, n)
    return pd.DataFrame({"recency_days": r, "frequency": 1 + (rng.random(n) < 0.03),
                         "monetary": rng.lognormal(4.6, 0.8, n), "tenure_days": r,
                         "repeat_probability": rng.beta(1, 100, n)})


def _scores(df, version=V):
    return [{"repeat_probability": p, "segment": "rest", "model_version": version}
            for p in df["repeat_probability"]]


def _rows(df, prefix="c"):
    return [{"customer_id": f"{prefix}{i}", **r} for i, r in
            enumerate(df[list(FEATURES)].to_dict("records"))]


@pytest.fixture
def monitor(tmp_path):
    return RepeatMonitor(tmp_path / "m.db")


class TestDrift:
    def test_same_population_is_ok(self):
        assert drift_report(_frame(5000, 1), build_reference(_frame(5000, 0)))["status"] == "ok"

    def test_shifted_recency_is_flagged_alone(self):
        r = drift_report(_frame(5000, 1, recency=300), build_reference(_frame(5000, 0)))
        assert r["status"] == "alert"
        assert r["features"]["recency_days"]["status"] == "alert"
        assert r["features"]["monetary"]["status"] == "ok"

    def test_few_rows_is_insufficient(self):
        assert drift_report(_frame(50), build_reference(_frame()))["status"] == "insufficient_data"

    def test_reference_shares_sum_to_one(self):
        for ref in build_reference(_frame()).values():
            assert sum(ref["shares"]) == pytest.approx(1, abs=1e-4)
            assert len(ref["shares"]) == len(ref["edges"]) + 1

    def test_psi_zero_for_equal_and_finite_for_empty_bin(self):
        assert psi([0.5, 0.5], [0.5, 0.5]) == 0
        assert np.isfinite(psi([1.0, 0.0], [0.0, 1.0]))


class TestMonitor:
    def test_report_uses_window_and_version(self, monitor):
        df = _frame(300)
        monitor.log(_rows(df), _scores(df), now=NOW)
        monitor.log(_rows(df), _scores(df), now=OLD)
        monitor.log(_rows(df), _scores(df, "other"), now=NOW)
        r = monitor.report(build_reference(df), V, window_days=30, now=NOW)
        assert r["drift"]["n"] == 300 and r["drift"]["status"] == "ok"
        assert r["calibration"]["status"] == "insufficient_data"

    def test_outcomes_only_attach_to_mature_scores(self, monitor):
        df = _frame(2)
        monitor.log(_rows(df)[:1], _scores(df)[:1], now=OLD)
        monitor.log(_rows(df)[1:], _scores(df)[1:], now=NOW)
        assert monitor.record_outcomes({"c0": True, "c1": False, "unknown": True}, now=NOW) == 1

    def test_calibration_alert_when_rate_drops(self, monitor):
        df = _frame(2000).assign(repeat_probability=0.05)
        monitor.log(_rows(df), _scores(df), now=OLD)
        monitor.record_outcomes({f"c{i}": i < 40 for i in range(2000)}, now=NOW)
        cal = monitor.report({}, V, now=NOW)["calibration"]
        assert cal["status"] == "alert"
        assert (cal["expected_repeats"], cal["observed_repeats"]) == (100.0, 40)

    def test_repeated_report_overwrites_instead_of_double_counting(self, monitor):
        df = _frame(1)
        monitor.log(_rows(df), _scores(df), now=OLD)
        for value in (False, True):
            monitor.record_outcomes({"c0": value}, now=NOW)
        cal = monitor.report({}, V, now=NOW)["calibration"]
        assert cal["n"] == 1 and cal["observed_repeats"] == 1

    def test_log_failure_does_not_raise(self, monitor):
        with patch.object(monitor, "_connect", side_effect=OSError("disk full")):
            monitor.log(_rows(_frame(1)), _scores(_frame(1)))


class TestEndpoints:
    CUSTOMER = {"customer_id": "a", "recency_days": 20, "frequency": 2, "monetary": 250.0,
                "tenure_days": 180}

    @pytest.fixture
    def client(self, monitor):
        class Model:
            def predict_proba(self, X):
                return np.column_stack([np.full(len(X), 0.95), np.full(len(X), 0.05)])
        api._rate_store.clear()
        with patch.object(api, "_repeat_model", Model()), \
             patch.object(api, "_repeat_monitor", monitor), \
             patch.object(api, "_repeat_reference", build_reference(_frame())):
            yield TestClient(api.app)

    def test_scores_are_logged(self, client):
        client.post("/v2/repeat/score", json=self.CUSTOMER)
        client.post("/v2/repeat/score/batch", json={"customers": [self.CUSTOMER] * 3})
        r = client.get("/v2/monitoring/report")
        assert r.status_code == 200 and r.json()["drift"]["n"] == 4

    def test_what_if_scores_are_not_logged(self, client):
        client.post("/v2/repeat/score?track=false", json=self.CUSTOMER)
        client.post("/v2/repeat/score/batch?track=false", json={"customers": [self.CUSTOMER]})
        assert client.get("/v2/monitoring/report").json()["drift"]["n"] == 0

    def test_fresh_scores_do_not_accept_outcomes(self, client):
        client.post("/v2/repeat/score", json=self.CUSTOMER)
        r = client.post("/v2/monitoring/outcomes",
                        json={"outcomes": [{"customer_id": "a", "ordered_again": True}]})
        assert r.json() == {"received": 1, "matched": 0}

    def test_503_without_monitor(self, client):
        with patch.object(api, "_repeat_monitor", None):
            assert client.get("/v2/monitoring/report").status_code == 503
            assert client.post("/v2/monitoring/outcomes", json={
                "outcomes": [{"customer_id": "a", "ordered_again": True}]}).status_code == 503

    def test_empty_outcomes_rejected(self, client):
        assert client.post("/v2/monitoring/outcomes", json={"outcomes": []}).status_code == 422
