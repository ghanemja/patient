"""LightGBM model, the band-rule baseline, and plain-English explanations."""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from .config import FEATURES, SEED, TARGET, VITALS

# Small trees with row and column sampling: conservative settings that resist overfitting
LGBM_PARAMS = dict(
    learning_rate=0.03, num_leaves=15, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=SEED, verbose=-1,
)


def make_lightgbm(n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(n_estimators=n_estimators, **LGBM_PARAMS)


def choose_n_trees(train: pd.DataFrame, val: pd.DataFrame, max_trees: int = 2000) -> int:
    """Number of trees chosen by early stopping on the validation set."""
    # Keep adding trees until validation loss stops improving for 100 rounds
    probe = make_lightgbm(max_trees)
    probe.fit(train[FEATURES], train[TARGET], eval_set=[(val[FEATURES], val[TARGET])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return probe.best_iteration_


def shap_matrix(model: lgb.LGBMClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row SHAP contributions (log-odds of readmission) for a fitted LightGBM model."""
    values = shap.TreeExplainer(model).shap_values(X[FEATURES])
    if isinstance(values, list):  # some SHAP versions return one array per class
        values = values[1]
    return pd.DataFrame(values, columns=FEATURES, index=X.index)


_VITAL_LABELS = {
    "heart_rate": ("heart rate", "bpm"),
    "systolic_bp": ("systolic BP", "mmHg"),
    "diastolic_bp": ("diastolic BP", "mmHg"),
    "temperature": ("temperature", "°C"),
}
_STAT_TEMPLATES = {
    "max": "Highest {label} so far: {value} {unit}",
    "min": "Lowest {label} so far: {value} {unit}",
    "mean": "Average {label} so far: {value} {unit}",
    "last": "Latest {label}: {value} {unit}",
    "std": "Variability of {label} (SD): {value} {unit}",
    "slope_per_day": "Trend in {label}: {value} {unit} per day",
}
_OTHER_LABELS = {
    "n_readings": "Vitals readings so far: {value}",
    "hours_since_arrival": "Hours since arrival: {value}",
    "days_since_admission": "Days since admission: {value}",
    "hours_in_ed": "Hours spent in the ED: {value}",
    "ed_wait_hours": "ED wait before admission: {value} h",
    "age": "Age: {value}",
    "prior_visits_180d": "Visits in the past 6 months: {value}",
    "days_since_last_discharge": "Days since last discharge: {value}",
    "hospital_census": "Patients in hospital this morning: {value}",
}


def describe_feature(name: str, value: float) -> str:
    """Turn a feature and its value into a short sentence a case manager can read."""
    if pd.isna(value):
        # No readings yet: say so plainly instead of printing a unit after a missing value
        for vital, (label, _) in _VITAL_LABELS.items():
            if name.startswith(vital + "_"):
                return f"No {label} readings yet"
        return _OTHER_LABELS.get(name, name.replace("_", " ") + ": {value}").format(value="not yet known")
    if name.startswith("temperature") or name.endswith(("std", "slope_per_day")):
        value_text = f"{value:.1f}"
    else:
        value_text = f"{value:.0f}"
    # Vital-sign features read like "Highest heart rate so far: 81 bpm"
    for vital, (label, unit) in _VITAL_LABELS.items():
        if name.startswith(vital + "_"):
            stat = name[len(vital) + 1:]
            return _STAT_TEMPLATES[stat].format(label=label, value=value_text, unit=unit).strip()
    template = _OTHER_LABELS.get(name, name.replace("_", " ") + ": {value}")
    return template.format(value=value_text)


def top_reasons(shap_row: pd.Series, feature_row: pd.Series, n: int = 3) -> list[str]:
    """The n features that pushed this patient's risk up the most, as readable sentences."""
    # Only features that pushed risk up explain why someone was flagged
    raising = shap_row[shap_row > 0].sort_values(ascending=False).head(n)
    return [describe_feature(name, feature_row[name]) for name in raising.index]


def _fmt(vital: str, value: float) -> str:
    return f"{value:.1f}" if vital == "temperature" else f"{value:.0f}"


@dataclass
class BandRule:
    """A closed-form rule read straight off the EDA (notebook section 2.3), used as a baseline and for reasons.

    Each vital has a band that both outcome groups produce. A reading outside it can only come from one
    group, so it settles the case (risk 0 or 1). Each reading inside every band multiplies the odds of
    readmission by the same factor, because returning patients land there more often.
    """
    shared: dict           # vital -> (low, high): values both groups produce
    outside: dict          # vital -> {"low": risk, "high": risk} implied by a reading below / above the band (None = no info)
    prior_odds: float      # odds of readmission before any reading
    lr_per_reading: float  # odds multiplier for each reading with every vital inside its band

    @classmethod
    def fit(cls, vitals: pd.DataFrame, visits_labelled: pd.DataFrame) -> "BandRule":
        v = vitals.merge(visits_labelled[["visit_id", TARGET]], on="visit_id")
        r = v.groupby(TARGET)[VITALS].agg(["min", "max"])
        shared, outside = {}, {}
        for c in VITALS:
            lo_y, hi_y, lo_n, hi_n = r.loc[True, (c, "min")], r.loc[True, (c, "max")], r.loc[False, (c, "min")], r.loc[False, (c, "max")]
            shared[c] = (float(max(lo_y, lo_n)), float(min(hi_y, hi_n)))
            # Whichever group reaches further past the band owns that region
            outside[c] = {"low": 1.0 if lo_y < lo_n else 0.0 if lo_n < lo_y else None,
                          "high": 1.0 if hi_y > hi_n else 0.0 if hi_n > hi_y else None}
        inside = pd.Series(True, index=v.index)
        for c, (lo, hi) in shared.items():
            inside &= v[c].between(lo, hi)
        lr = inside[v[TARGET]].mean() / inside[~v[TARGET]].mean()
        prior = visits_labelled[TARGET].mean()
        return cls(shared, outside, float(prior / (1 - prior)), float(lr))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Risk at each snapshot, from the readings so far (running min/max and count)."""
        odds = self.prior_odds * self.lr_per_reading ** features.n_readings.to_numpy(float)
        risk = odds / (1 + odds)
        for c, (lo, hi) in self.shared.items():
            for side, mask in (("low", features[f"{c}_min"] < lo), ("high", features[f"{c}_max"] > hi)):
                if self.outside[c][side] is not None:
                    risk = np.where(mask.to_numpy(), self.outside[c][side], risk)
        return risk

    def reasons(self, row: pd.Series) -> list[str]:
        """The evidence in this patient's own readings, in words a case manager can check."""
        n = int(row.n_readings)
        if n == 0:
            return ["No vitals recorded yet"]
        out = []
        for c, (lo, hi) in self.shared.items():
            label, unit = _VITAL_LABELS[c]
            for side, value, beyond in (("low", row[f"{c}_min"], row[f"{c}_min"] < lo), ("high", row[f"{c}_max"], row[f"{c}_max"] > hi)):
                if beyond and self.outside[c][side] is not None:
                    who = "seen only in patients who return" if self.outside[c][side] else "never seen in patients who return"
                    verb = "dropped to" if side == "low" else "reached"
                    out.append(f"{label[0].upper() + label[1:]} {verb} {_fmt(c, value)} {unit}, {who}")
        if not out:
            readings = {1: "The only reading so far is", 2: "Both readings so far are"}.get(n, f"All {n} readings so far are")
            out.append(f"{readings} inside the ranges seen in patients who return")
            if n <= 5:
                out.append(f"Only {n} reading{'s' if n > 1 else ''} so far: a noon re-check will firm this up")
        return out
