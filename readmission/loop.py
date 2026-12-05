"""The daily run and the continuous learning loop.

Every morning at 6AM: score everyone in the hospital with the current ("champion") model.
Every week: gather the labels that have matured (30 days after discharge) and train a "challenger"
without the newest four weeks. It goes live only if its first-morning AUC on those four weeks, which it
has not seen, is no worse than the champion's was on its own unseen weeks when it went live.

Why this and not active learning: active learning chooses which unlabeled cases a person should
label. Here nobody labels anything; the outcome arrives on its own 30 days after discharge. The
loop's job is to wait for those labels, learn from them, and guard against a worse model going live.
"""
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import BREAK_EVEN_RISK, FEATURES, FOLLOW_UP_DAYS, NOON_BAND, SNAPSHOT_HOUR, TARGET
from .features import build_features, snapshot_at
from .model import make_lightgbm, shap_matrix, top_reasons


@dataclass
class LoopConfig:
    retrain_every_days: int = 7
    min_matured_visits: int = 300        # don't train before this many labelled visits exist
    min_matured_readmissions: int = 30
    recent_window_days: int = 28         # newest matured labels, held out to judge the challenger
    n_estimators: int = 250
    promote_tolerance: float = 0.005     # challenger may trail the champion's score by this much and still go live
    holdout_share: float = 0.10          # flagged patients randomly kept on usual care (measures the intervention)


@dataclass
class Champion:
    model: object
    version: int
    trained_at: pd.Timestamp
    n_train_visits: int
    validation_auc: float      # first-morning AUC on the newest labels it had not seen, measured before promotion


def label_known_at(visits: pd.DataFrame) -> pd.Series:
    """When a visit's readmission label becomes final: 30 days after discharge."""
    return visits.discharge + pd.Timedelta(days=FOLLOW_UP_DAYS)


def in_usual_care_holdout(visit_ids: pd.Series, share: float) -> pd.Series:
    """Stable random assignment: the same visit always lands in the same arm."""
    def unit_interval(visit_id: str) -> float:
        # Hash the visit id to a number between 0 and 1; below `share` means usual care
        return int(hashlib.sha256(visit_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return visit_ids.map(unit_interval) < share


def _first_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Each visit's first 6AM row: the hardest prediction, and the one that matters most for acting early."""
    return rows.sort_values("snapshot_time").groupby("visit_id").head(1)


def _auc(model, rows: pd.DataFrame) -> float:
    """First-morning AUC. (AUC over every morning is close to 1.0 for any decent model, so it can't tell models apart.)"""
    rows = _first_rows(rows)
    if model is None or rows[TARGET].nunique() < 2:
        return np.nan
    return roc_auc_score(rows[TARGET], model.predict_proba(rows[FEATURES])[:, 1])


def retrain(as_of: pd.Timestamp, features: pd.DataFrame, visits_model: pd.DataFrame,
            champion: Champion | None, config: LoopConfig) -> tuple[Champion | None, dict]:
    """Weekly step: train a challenger on matured labels and promote it if it holds up."""
    known_at = label_known_at(visits_model)
    # Only visits whose 30-day outcome is already known can be learned from
    matured = visits_model[known_at <= as_of]
    entry = {"as_of": as_of, "matured_visits": len(matured), "matured_readmissions": int(matured[TARGET].sum()),
             "challenger_auc": np.nan, "champion_auc": np.nan, "champion_live_auc": np.nan, "promoted": False,
             "version": champion.version if champion else 0}
    # Too few outcomes so far: keep waiting (or keep the current model)
    if len(matured) < config.min_matured_visits or entry["matured_readmissions"] < config.min_matured_readmissions:
        entry["action"] = "waiting for labels"
        return champion, entry

    rows = features[features.visit_id.isin(matured.visit_id)]
    # The newest four weeks of outcomes are held back to judge the challenger
    recent_ids = matured.visit_id[known_at.loc[matured.index] > as_of - pd.Timedelta(days=config.recent_window_days)]
    recent = rows[rows.visit_id.isin(recent_ids)]
    older = rows[~rows.visit_id.isin(recent_ids)]

    # Validation: train on older labels, test on the newest ones the challenger has not seen.
    if older.visit_id.nunique() >= config.min_matured_visits // 2 and older[TARGET].nunique() == 2:
        challenger = make_lightgbm(config.n_estimators).fit(older[FEATURES], older[TARGET])
        entry["challenger_auc"] = _auc(challenger, recent)

    # Monitoring: how the live champion did on labels that matured after it was trained.
    if champion is not None:
        fresh_ids = matured.visit_id[known_at.loc[matured.index] > champion.trained_at]
        entry["champion_auc"] = champion.validation_auc
        entry["champion_live_auc"] = _auc(champion.model, rows[rows.visit_id.isin(fresh_ids)])

    # Guardrail: a challenger goes live only if it validates no worse than the champion did when it went live.
    # (Scoring the champion on the same four weeks would be unfair: it has already trained on most of them.)
    if champion is None or np.isnan(champion.validation_auc):
        promote = True
    elif np.isnan(entry["challenger_auc"]):
        promote = False
    else:
        promote = entry["challenger_auc"] >= champion.validation_auc - config.promote_tolerance

    if promote:
        # Promoted: refit on every matured outcome, including the held-back four weeks
        final = make_lightgbm(config.n_estimators).fit(rows[FEATURES], rows[TARGET])
        champion = Champion(final, (champion.version if champion else 0) + 1, as_of, len(matured),
                            entry["challenger_auc"])
        action = "first model" if champion.version == 1 else "promoted"
    else:
        action = "kept champion"
    entry.update(promoted=promote, version=champion.version, action=action)
    return champion, entry


def scramble_older_labels(features: pd.DataFrame, visits_model: pd.DataFrame, as_of: pd.Timestamp,
                          config: LoopConfig | None = None, seed: int = 0) -> pd.DataFrame:
    """Guardrail test: shuffle the outcomes a challenger would train on at `as_of`.

    The newest four weeks, which the challenger is judged on, keep their true labels. A working guardrail
    must refuse the model this produces.
    """
    config = config or LoopConfig()
    known_at = label_known_at(visits_model).set_axis(visits_model.visit_id)
    older = known_at.index[known_at <= as_of - pd.Timedelta(days=config.recent_window_days)]
    labels = visits_model.set_index("visit_id")[TARGET].loc[older]
    # Shuffle whole visits, so every morning of a visit still shares one (wrong) label
    shuffled = pd.Series(np.random.default_rng(seed).permutation(labels.to_numpy()), index=older)
    out = features.copy()
    rows = out.visit_id.isin(older)
    out.loc[rows, TARGET] = out.loc[rows, "visit_id"].map(shuffled).astype(bool)
    return out


def replay(features: pd.DataFrame, visits_model: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
           config: LoopConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run history day by day as if the loop had been live. Returns (scored snapshots, retrain log)."""
    config = config or LoopConfig()
    by_morning = {t: rows for t, rows in features.groupby("snapshot_time")}
    champion, log, scored = None, [], []
    for i, day in enumerate(pd.date_range(start.normalize(), end.normalize(), freq="D")):
        as_of = day + pd.Timedelta(hours=SNAPSHOT_HOUR)
        # Retrain once a week, then score this morning with whichever model is live
        if i % config.retrain_every_days == 0:
            champion, entry = retrain(as_of, features, visits_model, champion, config)
            log.append(entry)
        today = by_morning.get(as_of)
        if today is None:
            continue
        today = today.copy()
        # No model yet (still waiting for outcomes): leave the risk blank
        today["risk"] = champion.model.predict_proba(today[FEATURES])[:, 1] if champion else np.nan
        today["model_version"] = champion.version if champion else 0
        scored.append(today)
    return pd.concat(scored, ignore_index=True), pd.DataFrame(log)


def summarize_replay(scored: pd.DataFrame, threshold: float = BREAK_EVEN_RISK) -> pd.DataFrame:
    """Month-by-month quality of the live predictions (visits counted in the month they arrived)."""
    live = scored[scored.risk.notna()].copy()
    live["month"] = live.ed_arrival.dt.to_period("M")
    rows = []
    for month, m in live.groupby("month"):
        # First prediction per visit: the score the 7AM huddle sees on day one
        first = m.sort_values("snapshot_time").groupby("visit_id").first()
        visit = m.groupby("visit_id").agg(readmit=(TARGET, "first"), max_risk=("risk", "max"))
        # A visit counts as flagged if any of its mornings crossed the cutoff
        flagged = visit.max_risk >= threshold
        rows.append({
            "month": str(month),
            "model_version": int(m.model_version.max()),
            "visits": len(visit),
            "readmissions": int(visit.readmit.sum()),
            "auc_first_prediction": _safe_auc(first[TARGET], first.risk),
            "auc_all_predictions": _safe_auc(m[TARGET], m.risk),
            "readmissions_caught": int((flagged & visit.readmit).sum()),
            "false_alarms": int((flagged & ~visit.readmit).sum()),
        })
    return pd.DataFrame(rows)


def _safe_auc(y: pd.Series, p: pd.Series) -> float:
    return roc_auc_score(y, p) if y.nunique() == 2 else np.nan


def known_as_of(visits_all: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """What the warehouse knows at `as_of`: future arrivals removed, future admissions/discharges blank."""
    # Drop outcomes and anything that hadn't happened yet at as_of
    known = visits_all[visits_all.ed_arrival <= as_of].drop(columns=["will_readmit", "died"])
    known.loc[known.admission > as_of, "admission"] = pd.NaT
    known.loc[known.discharge > as_of, "discharge"] = pd.NaT
    return known


def score_morning(as_of: pd.Timestamp, visits_all: pd.DataFrame, vitals: pd.DataFrame, champion: Champion,
                  threshold: float = BREAK_EVEN_RISK, holdout_share: float = LoopConfig.holdout_share,
                  rule=None) -> pd.DataFrame:
    """Production 6AM run: the worklist for Case Management, highest risk first, with reasons.

    With a fitted BandRule, reasons describe the patient's readings against the ranges; otherwise they
    are the top SHAP features.
    """
    known = known_as_of(visits_all, as_of)
    # Same feature code as training, fed only what the warehouse knew at 6AM
    feats = build_features(snapshot_at(known, as_of), known, vitals[vitals.timestamp <= as_of])
    feats["risk"] = champion.model.predict_proba(feats[FEATURES])[:, 1]
    feats["flag"] = feats.risk >= threshold
    # 1 in 10 flagged patients stays on usual care so the intervention's effect can be measured
    feats["usual_care_holdout"] = feats.flag & in_usual_care_holdout(feats.visit_id, holdout_share)
    if rule is not None:
        feats["reasons"] = [rule.reasons(feats.loc[i]) for i in feats.index]
    else:
        # Top three plain-English reasons per patient, from SHAP
        contributions = shap_matrix(champion.model, feats)
        feats["reasons"] = [top_reasons(contributions.loc[i], feats.loc[i]) for i in feats.index]
    return feats.sort_values("risk", ascending=False).reset_index(drop=True)


def recheck_uncertain(first_scores: pd.DataFrame, visits_all: pd.DataFrame, vitals: pd.DataFrame, model,
                      band: tuple[float, float] = NOON_BAND, delay_hours: int = 6) -> pd.DataFrame:
    """Active data gathering: re-score patients whose first 6AM risk is uncertain once more vitals exist.

    The model can't fix a guess made from one or two readings, but it can say it is unsure. Those
    patients get a second look `delay_hours` later the same day (here: noon), when roughly six more
    hourly readings are available. Returns one row per re-checked visit with the new risk.
    """
    # Re-score the unsure ones later the same day, skipping anyone already discharged
    unsure = first_scores[first_scores.risk.between(*band)]
    snaps = unsure[["visit_id", "patient_id", TARGET]].copy()
    snaps["snapshot_time"] = unsure.snapshot_time + pd.Timedelta(hours=delay_hours)
    discharge = visits_all.set_index("visit_id").discharge
    snaps = snaps[snaps.snapshot_time.values < discharge.loc[snaps.visit_id].values]
    if snaps.empty:
        return pd.DataFrame(columns=["visit_id", "recheck_time", "recheck_readings", "recheck_risk"])
    feats = build_features(snaps, visits_all, vitals)
    return pd.DataFrame({
        "visit_id": feats.visit_id,
        "recheck_time": feats.snapshot_time,
        "recheck_readings": feats.n_readings,
        "recheck_risk": model.predict_proba(feats[FEATURES])[:, 1],
    })
