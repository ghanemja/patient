"""Fast checks on tiny hand-made data: no download needed. Run with `pytest -q` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from readmission.config import FOLLOW_UP_DAYS, TARGET, VITALS  # noqa: E402
from readmission.data import labels_known_by, time_split  # noqa: E402
from readmission.features import build_features, build_snapshots  # noqa: E402
from readmission.loop import in_usual_care_holdout, scramble_older_labels  # noqa: E402
from readmission.model import BandRule, describe_feature  # noqa: E402

T = pd.Timestamp


def visit(vid, pid, arrival, admission, discharge, readmit=False):
    return {"visit_id": vid, "patient_id": pid, TARGET: readmit, "ed_arrival": T(arrival), "admission": T(admission),
            "discharge": T(discharge), "age": 50.0, "is_male": 1}


@pytest.fixture
def visits():
    return pd.DataFrame([
        visit("a", "p1", "2012-03-01 14:00", "2012-03-01 18:00", "2012-03-04 10:00", readmit=True),
        visit("b", "p2", "2012-03-02 05:30", "2012-03-02 07:00", "2012-03-02 20:00"),
    ])


@pytest.fixture
def vitals():
    # Visit a: two readings before its first 6AM, then an extreme one after it
    return pd.DataFrame([
        {"visit_id": "a", "timestamp": T("2012-03-01 15:00"), "heart_rate": 70, "systolic_bp": 100, "diastolic_bp": 80, "temperature": 37.0},
        {"visit_id": "a", "timestamp": T("2012-03-02 05:00"), "heart_rate": 75, "systolic_bp": 105, "diastolic_bp": 85, "temperature": 37.1},
        {"visit_id": "a", "timestamp": T("2012-03-02 07:00"), "heart_rate": 140, "systolic_bp": 150, "diastolic_bp": 95, "temperature": 39.0},
        {"visit_id": "b", "timestamp": T("2012-03-02 05:45"), "heart_rate": 60, "systolic_bp": 90, "diastolic_bp": 70, "temperature": 36.8},
    ])


def test_snapshots_cover_every_6am_in_hospital(visits):
    snaps = build_snapshots(visits)
    a = snaps[snaps.visit_id == "a"].snapshot_time.tolist()
    assert a == [T("2012-03-02 06:00"), T("2012-03-03 06:00"), T("2012-03-04 06:00")]
    # Arrived 5:30, discharged the same evening: exactly one 6AM in hospital
    assert snaps[snaps.visit_id == "b"].snapshot_time.tolist() == [T("2012-03-02 06:00")]
    assert (snaps.prediction_number.groupby(snaps.visit_id).min() == 1).all()


def test_features_use_only_readings_before_the_snapshot(visits, vitals):
    feats = build_features(build_snapshots(visits), visits, vitals).set_index(["visit_id", "snapshot_time"])
    first = feats.loc[("a", T("2012-03-02 06:00"))]
    assert first.n_readings == 2
    assert first.heart_rate_max == 75            # the 07:00 reading of 140 is in the future
    assert first.is_admitted == 1 and first.hours_since_arrival == 16
    later = feats.loc[("a", T("2012-03-03 06:00"))]
    assert later.n_readings == 3 and later.heart_rate_max == 140


def test_missing_vitals_are_described_plainly():
    assert describe_feature("heart_rate_max", np.nan) == "No heart rate readings yet"
    assert describe_feature("heart_rate_max", 81.0) == "Highest heart rate so far: 81 bpm"


def make_rule_data(n_visits=400, seed=0):
    """Vitals drawn like the generator: readmitted heart rates 60-80, others 50-90; one temperature band."""
    rng = np.random.default_rng(seed)
    rows, visits = [], []
    for i in range(n_visits):
        readmit = i % 5 == 0
        visits.append({"visit_id": f"v{i}", TARGET: readmit})
        for _ in range(10):
            hr = rng.uniform(60, 80) if readmit else rng.uniform(50, 90)
            temp = rng.uniform(36.2, 37.8) if readmit else rng.uniform(36.4, 37.6)
            rows.append({"visit_id": f"v{i}", "heart_rate": round(hr), "systolic_bp": 100, "diastolic_bp": 80,
                         "temperature": round(temp, 1)})
    return pd.DataFrame(rows), pd.DataFrame(visits)


def test_band_rule_learns_the_ranges_and_settles_out_of_band_readings():
    vitals, visits = make_rule_data()
    rule = BandRule.fit(vitals, visits)
    assert rule.shared["heart_rate"] == (60, 80)
    assert rule.outside["heart_rate"] == {"low": 0.0, "high": 0.0}       # only non-readmitted go there
    assert rule.outside["temperature"] == {"low": 1.0, "high": 1.0}      # only readmitted go there
    assert rule.lr_per_reading > 1                                       # in-band readings favour readmission

    def row(n, hr_min, hr_max, t_min=37.0, t_max=37.0):
        r = {"n_readings": n}
        for c in VITALS:
            r[f"{c}_min"], r[f"{c}_max"] = {"heart_rate": (hr_min, hr_max), "temperature": (t_min, t_max)}.get(c, (100, 100))
        return r
    feats = pd.DataFrame([row(3, 65, 75), row(6, 65, 75), row(3, 55, 75), row(3, 65, 75, t_max=37.8)])
    risk = rule.predict(feats)
    assert 0 < risk[0] < risk[1] < 1          # more in-band readings, higher risk
    assert risk[2] == 0 and risk[3] == 1      # one out-of-band reading settles it
    assert rule.reasons(feats.iloc[2])[0] == "Heart rate dropped to 55 bpm, never seen in patients who return"
    assert rule.reasons(feats.iloc[0])[0] == "All 3 readings so far are inside the ranges seen in patients who return"
    assert rule.reasons(pd.Series({"n_readings": 0})) == ["No vitals recorded yet"]


def test_usual_care_holdout_is_stable_and_about_the_right_size():
    ids = pd.Series([f"visit-{i}" for i in range(20_000)])
    first, second = in_usual_care_holdout(ids, 0.10), in_usual_care_holdout(ids, 0.10)
    assert first.equals(second)
    assert 0.09 < first.mean() < 0.11


def test_training_sets_only_use_outcomes_known_by_their_cutoff():
    cutoff = T("2012-09-01")
    visits = pd.DataFrame([
        visit("old", "p1", "2012-07-01 10:00", "2012-07-01 12:00", "2012-07-05 10:00"),
        visit("late", "p2", "2012-08-20 10:00", "2012-08-20 12:00", "2012-08-25 10:00"),   # outcome known Sep 24
    ])
    known = labels_known_by(visits, cutoff)
    assert known.tolist() == [True, False]
    feats = pd.DataFrame({"visit_id": ["old", "late"], "ed_arrival": visits.ed_arrival})
    assert time_split(feats, visits)["train"].visit_id.tolist() == ["old"]
    assert (visits.discharge.iloc[1] + pd.Timedelta(days=FOLLOW_UP_DAYS)) > cutoff


def test_scrambling_leaves_the_judging_window_untouched():
    as_of = T("2012-06-01 06:00")
    rows = []
    for i in range(200):
        discharge = as_of - pd.Timedelta(days=31 + i)        # outcome known at discharge + 30 days
        rows.append(visit(f"v{i}", f"p{i}", discharge - pd.Timedelta(days=2), discharge - pd.Timedelta(days=1),
                          discharge, readmit=i % 2 == 0))
    visits = pd.DataFrame(rows)
    feats = visits[["visit_id", TARGET]].copy()
    scrambled = scramble_older_labels(feats, visits, as_of)
    recent = visits.discharge + pd.Timedelta(days=FOLLOW_UP_DAYS) > as_of - pd.Timedelta(days=28)
    assert scrambled.loc[recent.values, TARGET].equals(feats.loc[recent.values, TARGET])
    assert not scrambled.loc[~recent.values, TARGET].equals(feats.loc[~recent.values, TARGET])
    assert scrambled[TARGET].sum() == feats[TARGET].sum()    # same labels, shuffled between visits
