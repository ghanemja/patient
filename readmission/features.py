"""6AM snapshots and point-in-time features.

Every feature is computed only from information with a timestamp at or before the snapshot time,
so training rows look exactly like what the model sees when it runs at 6AM.
"""
import numpy as np
import pandas as pd

from .config import FOLLOW_UP_DAYS, SNAPSHOT_HOUR, VITALS


def build_snapshots(visits: pd.DataFrame, hour: int = SNAPSHOT_HOUR) -> pd.DataFrame:
    """One row per (visit, 6AM) with ed_arrival <= snapshot_time < discharge. Used for training."""
    # First 6AM at or after arrival: today's if they arrived before 6AM, otherwise tomorrow's
    first = visits.ed_arrival.dt.normalize() + pd.Timedelta(hours=hour)
    first = first.where(first >= visits.ed_arrival, first + pd.Timedelta(days=1))
    # Number of 6AMs before discharge = number of predictions for this visit
    n_mornings = np.ceil((visits.discharge - first) / pd.Timedelta(days=1)).clip(lower=0).astype(int)

    # One copy of the visit per morning; the copy number steps the date forward a day
    snaps = visits.loc[visits.index.repeat(n_mornings.values), ["visit_id", "patient_id", "will_readmit"]].copy()
    day_index = snaps.groupby("visit_id").cumcount()
    snapshot_time = first.loc[snaps.index] + pd.to_timedelta(day_index, unit="D")
    snaps["snapshot_time"] = snapshot_time.astype(visits.ed_arrival.dtype)
    snaps["prediction_number"] = day_index.values + 1
    return snaps.reset_index(drop=True)


def snapshot_at(visits: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Patients in the hospital at `as_of` (production scoring: one row each, no label needed)."""
    # Arrived and not yet discharged (a blank discharge means still here)
    in_hospital = (visits.ed_arrival <= as_of) & (visits.discharge.isna() | (visits.discharge > as_of))
    snaps = visits.loc[in_hospital, ["visit_id", "patient_id"]].copy()
    snaps["snapshot_time"] = as_of
    snaps["snapshot_time"] = snaps.snapshot_time.astype(visits.ed_arrival.dtype)
    return snaps.reset_index(drop=True)


def history_features(visits_all: pd.DataFrame) -> pd.DataFrame:
    """Prior-utilization features per visit, using only visits that arrived before this one."""
    ordered = visits_all.sort_values(["patient_id", "ed_arrival"])
    g = ordered.groupby("patient_id")
    hist = pd.DataFrame({"visit_id": ordered.visit_id})
    # Earlier visits by the same patient (rows are in arrival order)
    hist["prior_visits_total"] = g.cumcount()
    last_discharge = g.discharge.shift()
    hist["days_since_last_discharge"] = (ordered.ed_arrival - last_discharge).dt.total_seconds() / 86400
    hist["is_readmission_visit"] = hist.days_since_last_discharge.le(FOLLOW_UP_DAYS).astype(int)

    # Pair every visit with the same patient's other visits to count those in the 180 days before
    pairs = ordered[["patient_id", "visit_id", "ed_arrival"]].merge(
        ordered[["patient_id", "ed_arrival"]], on="patient_id", suffixes=("", "_prior"))
    in_window = ((pairs.ed_arrival_prior < pairs.ed_arrival)
                 & (pairs.ed_arrival_prior >= pairs.ed_arrival - pd.Timedelta(days=180)))
    counts = pairs[in_window].groupby("visit_id").size()
    hist["prior_visits_180d"] = hist.visit_id.map(counts).fillna(0).astype(int)
    return hist


def census_at(times: pd.Series, starts: pd.Series, ends: pd.Series) -> np.ndarray:
    """Number of intervals [start, end) containing each time. Missing ends count as still open."""
    s = np.sort(starts.values)
    e = np.sort(ends.dropna().values)
    t = times.values
    # Started by time t minus ended by time t = still open at t
    return np.searchsorted(s, t, side="right") - np.searchsorted(e, t, side="right")


def vitals_running_stats(vitals: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """For every reading: summary stats of all readings in the visit up to and including it."""
    vt = (vitals.merge(visits[["visit_id", "ed_arrival"]], on="visit_id")
          .sort_values(["visit_id", "timestamp"]).reset_index(drop=True))
    key = vt.visit_id
    t = (vt.timestamp - vt.ed_arrival).dt.total_seconds() / 86400   # days since arrival
    # Running sums give every prefix's mean, SD and trend in one pass, with no loop over readings
    n = key.groupby(key).cumcount() + 1
    sum_t = t.groupby(key).cumsum()
    sum_tt = (t * t).groupby(key).cumsum()

    out = pd.DataFrame({"visit_id": key, "timestamp": vt.timestamp, "n_readings": n})
    for col in VITALS:
        x = vt[col].astype(float)
        sum_x = x.groupby(key).cumsum()
        sum_xx = (x * x).groupby(key).cumsum()
        sum_tx = (t * x).groupby(key).cumsum()
        # Sample variance from the running sums (needs 2+ readings)
        var = (sum_xx - sum_x ** 2 / n) / (n - 1).where(n > 1)
        slope_denominator = n * sum_tt - sum_t ** 2
        out[f"{col}_mean"] = sum_x / n
        out[f"{col}_std"] = np.sqrt(var.clip(lower=0))
        out[f"{col}_min"] = x.groupby(key).cummin()
        out[f"{col}_max"] = x.groupby(key).cummax()
        out[f"{col}_last"] = x
        # Least-squares slope against time (needs 3+ readings)
        out[f"{col}_slope_per_day"] = ((n * sum_tx - sum_t * sum_x) / slope_denominator).where(n >= 3)
    return out


def build_features(snapshots: pd.DataFrame, visits_all: pd.DataFrame, vitals: pd.DataFrame) -> pd.DataFrame:
    """Attach point-in-time features to each snapshot row."""
    s = snapshots.merge(visits_all[["visit_id", "ed_arrival", "admission", "age", "is_male"]], on="visit_id")
    s = s.merge(history_features(visits_all), on="visit_id")

    t = s.snapshot_time
    # Admission only counts if it had happened by the snapshot
    admitted = s.admission.notna() & (s.admission <= t)
    s["hours_since_arrival"] = (t - s.ed_arrival).dt.total_seconds() / 3600
    s["is_admitted"] = admitted.astype(int)
    s["hours_in_ed"] = (s.admission.where(admitted, t) - s.ed_arrival).dt.total_seconds() / 3600
    s["ed_wait_hours"] = s.hours_in_ed.where(admitted)        # only known once admitted
    s["days_since_admission"] = ((t - s.admission).dt.total_seconds() / 86400).clip(lower=0).where(admitted, 0.0)
    s["arrival_hour"] = s.ed_arrival.dt.hour
    s["arrival_weekday"] = s.ed_arrival.dt.dayofweek
    # How busy the hospital is at the snapshot, and how busy the ED was when they arrived
    s["hospital_census"] = census_at(t, visits_all.ed_arrival, visits_all.discharge)
    s["ed_census_at_arrival"] = census_at(s.ed_arrival, visits_all.ed_arrival, visits_all.admission) - 1

    # Latest vitals summary at or before each 6AM: a backward as-of join, so no peeking at later readings
    running = vitals_running_stats(vitals, visits_all).sort_values("timestamp")
    s = pd.merge_asof(s.sort_values("snapshot_time"), running, left_on="snapshot_time",
                      right_on="timestamp", by="visit_id", direction="backward")
    # No readings yet means zero, not missing
    s["n_readings"] = s.n_readings.fillna(0).astype(int)
    return s.drop(columns=["timestamp", "admission"]).sort_values(["visit_id", "snapshot_time"]).reset_index(drop=True)


def lace_points(features: pd.DataFrame) -> pd.Series:
    """Partial LACE score: L (stay so far) + E (prior ED visits in 6 months).

    A is the same for every patient here (all arrive via the ED) and C needs diagnoses we don't have.
    """
    # LACE length-of-stay points by full days admitted so far
    days = np.floor(features.days_since_admission)
    l_points = pd.cut(days, [-np.inf, 0, 1, 2, 3, 6, 13, np.inf], labels=[0, 1, 2, 3, 4, 5, 7], right=True)
    l_points = l_points.astype(int).where(features.is_admitted == 1, 0)
    e_points = features.prior_visits_180d.clip(upper=4)
    return l_points + e_points
