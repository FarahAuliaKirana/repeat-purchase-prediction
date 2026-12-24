"""Test kalibrasi peluang v2 (src/models/calibration.py)."""
import numpy as np
import pandas as pd
import pytest

from src.models.calibration import (
    calibration_by_segment,
    calibration_check,
    intercept_shift,
    recalibrate_logreg,
)
from src.models.snapshot_model import RFM_FEATURES, build_rfm_logreg


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 5000
    X = pd.DataFrame({c: rng.uniform(1, 300, n) for c in RFM_FEATURES})
    return X, (rng.random(n) < 0.05).astype(int), (rng.random(n) < 0.02).astype(int)


class TestRecalibrate:
    def test_mean_matches_new_rate_and_order_is_kept(self, data):
        X, old, new = data
        pipe = build_rfm_logreg().fit(X, old)
        before = pipe.predict_proba(X)[:, 1]
        shift = recalibrate_logreg(pipe, X, new)
        after = pipe.predict_proba(X)[:, 1]
        assert shift < 0
        assert after.mean() == pytest.approx(new.mean(), abs=1e-6)
        assert (np.argsort(before) == np.argsort(after)).all()

    def test_no_shift_when_already_calibrated(self):
        assert intercept_shift([0.5, 0.5], [0, 1]) == pytest.approx(0, abs=1e-6)

    def test_single_class_rejected(self):
        with pytest.raises(ValueError):
            intercept_shift([0.1, 0.2], [0, 0])


class TestCalibrationCheck:
    def test_ok_when_counts_match(self):
        r = calibration_check([0.1] * 1000, [1] * 100 + [0] * 900)
        assert r["status"] == "ok" and r["z"] == 0 and r["predicted_over_observed"] == 1

    @pytest.mark.parametrize("hits", [50, 150])
    def test_alert_in_both_directions(self, hits):
        r = calibration_check([0.1] * 1000, [1] * hits + [0] * (1000 - hits))
        assert r["status"] == "alert" and np.sign(r["z"]) == np.sign(hits - 100)

    def test_too_little_data_is_not_an_alert(self):
        assert calibration_check([0.01] * 100, [1] * 10 + [0] * 90)["status"] == "insufficient_data"

    def test_no_repeats_has_no_ratio(self):
        assert calibration_check([0.1] * 10, [0] * 10)["predicted_over_observed"] is None

    @pytest.mark.parametrize("p,y", [([], []), ([0.1], [0, 1])])
    def test_bad_input_rejected(self, p, y):
        with pytest.raises(ValueError):
            calibration_check(p, y)

    def test_segments_cover_everyone_once(self):
        rng = np.random.default_rng(1)
        p = rng.random(1000)
        rows = calibration_by_segment(p, rng.random(1000) < p, (0.01, 0.05, 0.10))
        assert [r["segment"] for r in rows] == ["top1pct", "top5pct", "top10pct", "rest"]
        assert [r["n"] for r in rows] == [10, 40, 50, 900]
