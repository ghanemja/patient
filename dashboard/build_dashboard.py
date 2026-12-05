"""Build dashboard/data.js, the data behind dashboard/index.html.

Run from the repository root:

    python dashboard/build_dashboard.py

It retrains the same models as the notebook (same split, same seed), scores the validation and test
periods, explains every score, analyses the errors, re-checks unsure first-morning scores at noon, and
replays the weekly retraining loop over the whole year. Takes about two minutes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from readmission.config import (BREAK_EVEN_RISK, FEATURES, NOON_BAND, SEED, TARGET, TRAIN_END,  # noqa: E402
                                VAL_END, VITALS)
from readmission.data import clean_visits, data_end, load_raw, time_split  # noqa: E402
from readmission.features import build_features, build_snapshots, lace_points  # noqa: E402
from readmission.loop import (LoopConfig, recheck_uncertain, replay, retrain, scramble_older_labels,  # noqa: E402
                              summarize_replay)
from readmission.model import BandRule, choose_n_trees, make_lightgbm  # noqa: E402

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

OUT = ROOT / "dashboard" / "data.js"


def clean(obj):
    """Make numpy/pandas values JSON-safe and round floats."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d %H:%M")
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def auc(y, p):
    return roc_auc_score(y, p) if pd.Series(y).nunique() == 2 else np.nan


def comparison_models(fit_rows, test, rule):
    """Scores from the baseline ladder, for the model comparison table."""
    logistic = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(max_iter=5000))
    tree = make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                         DecisionTreeClassifier(max_depth=3, random_state=SEED))
    scores = {"Random (current)": np.random.default_rng(SEED).random(len(test)),
              "Partial LACE": lace_points(test).values, "Band rule": rule.predict(test)}
    for name, model in [("Logistic regression", logistic), ("Decision tree (depth 3)", tree)]:
        scores[name] = model.fit(fit_rows[FEATURES], fit_rows[TARGET]).predict_proba(test[FEATURES])[:, 1]
    return scores


def shared_vitals_zone(vitals, visits_model, train_ids):
    """Range of each vital that both outcome groups produce (readings here can't tell them apart)."""
    v = vitals.merge(visits_model[["visit_id", TARGET]], on="visit_id")
    v = v[v.visit_id.isin(train_ids)]
    ranges = v.groupby(TARGET)[VITALS].agg(["min", "max"])
    zone = {c: (float(ranges[(c, "min")].max()), float(ranges[(c, "max")].min())) for c in VITALS}
    by_group = {("readmitted" if k else "not_readmitted"): {c: [float(ranges.loc[k, (c, "min")]),
                                                               float(ranges.loc[k, (c, "max")])] for c in VITALS}
                for k in [False, True]}
    return zone, by_group


def is_ambiguous(rows, zone):
    """True when every reading so far sits inside the shared zone (or there are no readings yet)."""
    inside = pd.Series(True, index=rows.index)
    for c, (lo, hi) in zone.items():
        inside &= (rows[f"{c}_min"] >= lo) & (rows[f"{c}_max"] <= hi)
    return inside | (rows.n_readings == 0)


def story_pair(test, visits_model, vitals, zone):
    """Two patients for the opening story: Patient 1 (readmitted, every early reading inside the band)
    and Patient 2 (not readmitted, an early heart-rate reading outside the band)."""
    first = test[test.is_first].set_index("visit_id")
    info = visits_model.set_index("visit_id")
    v = vitals.merge(visits_model[["visit_id", "ed_arrival"]], on="visit_id").sort_values(["visit_id", "timestamp"])
    v["h"] = (v.timestamp - v.ed_arrival).dt.total_seconds() / 3600
    # Mark readings outside the shared band (any vital), and heart-rate ones separately
    out = pd.Series(False, index=v.index)
    for c, (lo, hi) in zone.items():
        out |= ~v[c].between(lo, hi)
    v["out"] = out
    v["hr_out"] = ~v.heart_rate.between(*zone["heart_rate"])
    stay_h = (info.discharge - info.ed_arrival).dt.total_seconds() / 3600
    p1 = p2 = None
    # Take the first stay that fits each role and is long enough to tell a night's story
    for vid in sorted(first.index):
        row, rv = first.loc[vid], v[v.visit_id == vid]
        if not (10 <= row.hours_since_arrival <= 18) or stay_h.loc[vid] < 72:
            continue
        early = rv[rv.h <= 14]
        if p1 is None and row[TARGET] and len(early) >= 10 and not early.out.any():
            p1 = vid
        outs = rv[rv.out]
        if (p2 is None and not row[TARGET] and len(outs) and 2 <= outs.h.iloc[0] < 5
                and outs.hr_out.iloc[0] and row.risk < 0.05):
            p2 = vid
        if p1 and p2:
            break
    return [(p1, "p1"), (p2, "p2")]


def first_48h(test, visits_all, visits_model, vitals, model, n_not=92):
    """Hourly risk over the first 48 hours for every readmitted test patient and a same-size sample
    of the others: the small multiples."""
    first = test[test.is_first].set_index("visit_id")
    th = BREAK_EVEN_RISK
    rng = np.random.default_rng(SEED + 1)
    # Every readmitted test patient, plus a same-size random sample of the others
    readm = list(first.index[first[TARGET]])
    notr = list(rng.choice(first.index[~first[TARGET]], n_not, replace=False))
    info = visits_model.set_index("visit_id")
    snaps = []
    for vid in readm + notr:
        v = info.loc[vid]
        stay = (v.discharge - v.ed_arrival).total_seconds() / 3600
        # One snapshot per hour from arrival to hour 48 (or discharge)
        for h in range(0, 49):
            if h < stay:
                snaps.append({"visit_id": vid, "patient_id": v.patient_id, TARGET: v[TARGET],
                              "snapshot_time": v.ed_arrival + pd.Timedelta(hours=h), "h": h})
    snaps = pd.DataFrame(snaps)
    snaps["snapshot_time"] = snaps.snapshot_time.astype(visits_model.ed_arrival.dtype)
    feats = build_features(snaps.drop(columns="h"), visits_all, vitals)
    feats["risk"] = model.predict_proba(feats[FEATURES])[:, 1]
    feats["h"] = ((feats.snapshot_time - feats.ed_arrival).dt.total_seconds() / 3600).round().astype(int)
    out = []
    for vid in readm + notr:
        r = feats[feats.visit_id == vid].set_index("h").risk
        f = first.loc[vid]
        out.append({
            "id": vid[:6], "readmit": bool(f[TARGET]), "six": round(float(f.hours_since_arrival), 2),
            "error": bool((f.risk >= th) != f[TARGET]),
            "risk": [round(float(r[h]), 3) if h in r.index else None for h in range(49)],
        })
    return out


def example_replays(test, visits_all, visits_model, vitals, model, rule, recheck, n_readmitted=12, n_not=10,
                    extra_picks=()):
    """Hour-by-hour risk for a set of test patients: the ribbons and the bedside-monitor replay.

    Includes the first-morning errors (late catches and the clearest false alarms) plus a random
    sample of other patients, so the ribbons show both the typical case and the mistakes.
    """
    first = test[test.is_first].set_index("visit_id")
    th = BREAK_EVEN_RISK
    # The interesting cases go first: first-morning misses and the worst false alarms
    fp = first[(first.risk >= th) & ~first[TARGET]].sort_values("risk", ascending=False)
    fn = first[(first.risk < th) & first[TARGET]].sort_values("n_readings")
    picks = [(v, "late") for v in fn.index[:2]] + [(v, "false alarm") for v in fp.index[:4]]
    rng = np.random.default_rng(SEED)
    used = {v for v, _ in picks}
    pool_r = [v for v in first[first[TARGET]].index if v not in used]
    pool_n = [v for v in first[~first[TARGET]].index if v not in used]
    picks += [(v, "") for v in rng.choice(pool_r, n_readmitted, replace=False)]
    picks += [(v, "") for v in rng.choice(pool_n, n_not, replace=False)]
    picks += [p for p in extra_picks if p[0] is not None]

    info = visits_model.set_index("visit_id")
    out, reason_rows = [], []
    for vid, label in picks:
        v = info.loc[vid]
        mornings = test[test.visit_id == vid].sort_values("snapshot_time")
        six_am = [(t - v.ed_arrival).total_seconds() / 3600 for t in mornings.snapshot_time]
        noon = [(recheck.loc[vid].recheck_time - v.ed_arrival).total_seconds() / 3600] if vid in recheck.index else []
        hourly = np.arange(0, int((v.discharge - v.ed_arrival).total_seconds() // 3600) + 1, dtype=float)
        hours = np.unique(np.round(np.concatenate([hourly, six_am, noon]), 4))
        snaps = pd.DataFrame({"visit_id": vid, "patient_id": v.patient_id, TARGET: v[TARGET],
                              "snapshot_time": v.ed_arrival + pd.to_timedelta(hours, unit="h")})
        snaps["snapshot_time"] = snaps.snapshot_time.astype(v.ed_arrival.to_datetime64().dtype)
        feats = build_features(snaps, visits_all, vitals).sort_values("snapshot_time").reset_index(drop=True)
        feats["risk"] = model.predict_proba(feats[FEATURES])[:, 1]
        # Reasons read the patient's own readings against the ranges (see BandRule.reasons)
        reasons = [rule.reasons(feats.loc[i]) for i in feats.index]
        readings = vitals[vitals.visit_id == vid].sort_values("timestamp")
        h = (readings.timestamp - v.ed_arrival).dt.total_seconds() / 3600
        out.append({
            "label": label, "id": vid[:6], "age": int(round(v.age)), "sex": "M" if v.is_male else "F",
            "readmit": bool(v[TARGET]), "arrival": v.ed_arrival.strftime("%a %d %b %Y, %H:%M"),
            "arrival_iso": v.ed_arrival.strftime("%Y-%m-%dT%H:%M"),
            "admission_h": (v.admission - v.ed_arrival).total_seconds() / 3600,
            "discharge_h": (v.discharge - v.ed_arrival).total_seconds() / 3600,
            "six_am_h": [round((t - v.ed_arrival).total_seconds() / 3600, 2) for t in mornings.snapshot_time],
            "noon_h": (round((recheck.loc[vid].recheck_time - v.ed_arrival).total_seconds() / 3600, 2)
                       if vid in recheck.index else None),
            "readings": [[round(a, 2), int(b), int(c), int(d), float(e)] for a, b, c, d, e in
                         zip(h, readings.heart_rate, readings.systolic_bp, readings.diastolic_bp, readings.temperature)],
            "risk": [[round((t - v.ed_arrival).total_seconds() / 3600, 3), round(float(r), 4)]
                     for t, r in zip(feats.snapshot_time, feats.risk)],
        })
        if label in ("p1", "p2"):
            # Risk the instant each reading lands: its effect on the odds is the change from the previous one.
            at_reading = readings[["visit_id", "timestamp"]].rename(columns={"timestamp": "snapshot_time"})
            at_reading = at_reading.assign(patient_id=v.patient_id, **{TARGET: v[TARGET]})
            rf = build_features(at_reading, visits_all, vitals).sort_values("snapshot_time")
            out[-1]["reading_risk"] = [round(float(r), 5) for r in model.predict_proba(rf[FEATURES])[:, 1]]
        reason_rows.append(reasons)
    return out, reason_rows


def shared_zone_odds(vitals, visits_model, zone):
    """Chance a single reading falls inside the shared range, per outcome."""
    v = vitals.merge(visits_model[["visit_id", TARGET]], on="visit_id")
    inside = pd.Series(True, index=v.index)
    for c, (lo, hi) in zone.items():
        inside &= v[c].between(lo, hi)
    return {"not_readmitted": inside[~v[TARGET]].mean(), "readmitted": inside[v[TARGET]].mean()}


def first_rows(rows):
    """Each visit's first 6AM row, indexed by visit: the score the huddle sees on day one."""
    return rows.sort_values("snapshot_time").groupby("visit_id").head(1).set_index("visit_id")


def root_cause(rows, zone):
    """Why first-morning calls go wrong: how many readings existed, and whether they all sat in the shared band."""
    first = first_rows(rows)
    first["ambiguous"] = is_ambiguous(first, zone)
    first["flag"] = first.risk >= BREAK_EVEN_RISK
    first["error"] = first.flag != first[TARGET]
    reading_bins = [-1, 0, 1, 2, 3, 5, 11, np.inf]
    reading_labels = ["0", "1", "2", "3", "4–5", "6–11", "12+"]
    first["reading_bin"] = pd.cut(first.n_readings, reading_bins, labels=reading_labels)
    by_readings = [{"readings": label, "patients": len(g),
                    "false_alarms": int((g.flag & ~g[TARGET]).sum()), "missed": int((~g.flag & g[TARGET]).sum())}
                   for label, g in first.groupby("reading_bin", observed=False)]
    errors = first[first.error]
    return {
        "first_morning_patients": len(first),
        "errors": len(errors),
        "false_alarms": int(errors.flag.sum()),
        "missed": int((~errors.flag).sum()),
        "error_risk_range": [errors.risk.min(), errors.risk.max()],
        "errors_ambiguous": int(errors.ambiguous.sum()),
        "errors_max_readings": int(errors.n_readings.max()),
        "errors_arrived_within_6h": int((errors.hours_since_arrival < 6).sum()),
        "error_rate_ambiguous": first.loc[first.ambiguous, "error"].mean(),
        "error_rate_decisive": first.loc[~first.ambiguous, "error"].mean(),
        "ambiguous_patients": int(first.ambiguous.sum()),
        "by_readings": by_readings,
        "zone": {c: list(v) for c, v in zone.items()},
    }


def outcomes(rows, recheck, steady, threshold=BREAK_EVEN_RISK):
    """Headline counts for one period under the recommended policy (re-score daily, noon re-check on day one).

    `steady` is the (start, end) window of mornings when everyone in hospital belongs to this period; the
    standing list of flagged patients is only meaningful there.
    """
    first = first_rows(rows)
    y = first[TARGET]
    flag = first.risk >= threshold
    noon_flag = flag.copy()
    noon_flag.loc[recheck.index] = recheck.recheck_risk >= threshold
    ever = (rows.groupby("visit_id").risk.max() >= threshold).loc[first.index]
    # Standing list: patients flagged on each steady morning (first morning decided at noon when re-checked)
    daily = rows[["visit_id", "snapshot_time", "risk"]].copy()
    daily["flag"] = daily.risk >= threshold
    is_first = daily.snapshot_time.values == first.snapshot_time.loc[daily.visit_id].values
    rechecked = daily.visit_id.isin(recheck.index) & is_first
    daily.loc[rechecked, "flag"] = (recheck.recheck_risk.loc[daily.loc[rechecked, "visit_id"]] >= threshold).values
    in_window = daily.snapshot_time.between(*steady)
    per_morning = daily[in_window].groupby("snapshot_time").flag.sum()
    return {
        "visits": len(first), "readmitted": int(y.sum()), "auc_first": auc(y, first.risk),
        "first_caught": int((flag & y).sum()), "first_false_alarms": int((flag & ~y).sum()),
        "rechecks": len(recheck),
        "noon_caught": int((noon_flag & y).sum()), "noon_false_alarms": int((noon_flag & ~y).sum()),
        "stay_caught": int((ever & y).sum()), "stay_false_alarms": int((ever & ~y).sum()),
        "steady_mornings": len(per_morning),
        "standing_mean": per_morning.mean(), "standing_max": int(per_morning.max()),
    }


def guardrail_check(feats, visits_model, log):
    """How often the guardrail fired in the replay, and a deliberately broken challenger it must stop."""
    checked = log[log.action.isin(["promoted", "kept champion"])]
    config = LoopConfig()
    # A champion as of the test start, then next week's challenger trained honestly and on scrambled outcomes
    start = VAL_END + pd.Timedelta(hours=6)
    champion, _ = retrain(start, feats, visits_model, None, config)
    week = start + pd.Timedelta(days=7)
    _, honest = retrain(week, feats, visits_model, champion, config)
    _, broken = retrain(week, scramble_older_labels(feats, visits_model, week, config), visits_model, champion, config)
    return {"checks": len(checked), "kept": int((checked.action == "kept champion").sum()),
            "tolerance": config.promote_tolerance, "bar": champion.validation_auc,
            "honest_auc": honest["challenger_auc"], "honest_promoted": bool(honest["promoted"]),
            "broken_auc": broken["challenger_auc"], "broken_promoted": bool(broken["promoted"])}


def main(data_dir=None):
    visits_raw, vitals_raw = load_raw(data_dir)
    visits_all, visits_model = clean_visits(visits_raw, data_end(visits_raw, vitals_raw), verbose=False)
    feats = build_features(build_snapshots(visits_model), visits_all, vitals_raw)

    # Same time-based split as the notebook: each model learns only from outcomes known when it would go live
    split = time_split(feats, visits_model)
    train, val, fit_rows, test = split["train"], split["val"].copy(), split["final"], split["test"].copy()
    fit_visits = visits_model[visits_model.visit_id.isin(fit_rows.visit_id)]
    train_visits = visits_model[visits_model.visit_id.isin(train.visit_id)]

    print("training ...")
    n_trees = choose_n_trees(train, val)
    # Validation model (what the team would have had on Sep 1): picks the noon band and finds the root cause
    val_model = make_lightgbm(n_trees).fit(train[FEATURES], train[TARGET])
    val["risk"] = val_model.predict_proba(val[FEATURES])[:, 1]
    # Final model (outcomes known by Nov 1), scored once on the test period
    final = make_lightgbm(n_trees).fit(fit_rows[FEATURES], fit_rows[TARGET])
    test["risk"] = final.predict_proba(test[FEATURES])[:, 1]
    test["is_first"] = test.index.isin(test.sort_values("snapshot_time").groupby("visit_id").head(1).index)
    rule = BandRule.fit(vitals_raw[vitals_raw.visit_id.isin(fit_visits.visit_id)], fit_visits)
    val_rule = BandRule.fit(vitals_raw[vitals_raw.visit_id.isin(train_visits.visit_id)], train_visits)
    zone = rule.shared

    # --- model comparison -------------------------------------------------------------------------
    print("baselines ...")
    scores = comparison_models(fit_rows, test, rule)
    scores["LightGBM"] = test.risk.values
    model_table = [{"model": name, "auc_all": auc(test[TARGET], p),
                    "auc_first": auc(test.loc[test.is_first, TARGET], p[test.is_first.values])}
                   for name, p in scores.items()]

    # --- what did and didn't matter ---------------------------------------------------------------
    alive = visits_raw[~visits_raw.died]
    single_var = {
        "Age": auc(alive.will_readmit, (alive.ed_arrival - alive.birth_date).dt.days),
        "Length of stay": auc(alive.will_readmit, (alive.discharge - alive.admission).dt.total_seconds()),
        "ED wait": auc(alive.will_readmit, (alive.admission - alive.ed_arrival).dt.total_seconds()),
        "Arrival hour": auc(alive.will_readmit, alive.ed_arrival.dt.hour),
        "Sex": auc(alive.will_readmit, alive.sex.eq("male")),
    }
    _, ranges_by_group = shared_vitals_zone(vitals_raw, visits_model, set(fit_rows.visit_id))

    # --- reasons for every score --------------------------------------------------------------------
    print("explaining every score ...")
    reason_table, reason_index = [], {}

    def encode(texts):
        idx = []
        for text in texts:
            if text not in reason_index:
                reason_index[text] = len(reason_table)
                reason_table.append(text)
            idx.append(reason_index[text])
        return idx
    row_reasons = [encode(rule.reasons(test.loc[i])) for i in test.index]

    # --- root cause (found on validation, confirmed on test) and the noon re-check ------------------
    print("root cause and noon re-checks ...")
    rc_val, rc_test = root_cause(val, val_rule.shared), root_cause(test, zone)
    recheck_val = recheck_uncertain(first_rows(val).reset_index(), visits_all, vitals_raw, val_model).set_index("visit_id")
    recheck = recheck_uncertain(first_rows(test).reset_index(), visits_all, vitals_raw, final).set_index("visit_id")
    # Steady mornings: everyone in hospital arrived in this period, and arrivals are still coming in
    settle = lambda before: (visits_model[visits_model.ed_arrival < before].discharge.max() + pd.Timedelta(days=1)).normalize()
    val_outcomes = outcomes(val, recheck_val, (settle(TRAIN_END), VAL_END))
    test_outcomes = outcomes(test, recheck, (settle(VAL_END), test.ed_arrival.max()))
    print("validation:", val_outcomes)
    print("test:", test_outcomes)

    # --- bedside-monitor replays ------------------------------------------------------------------
    print("building example replays ...")
    pair = story_pair(test, visits_model, vitals_raw, zone)
    print("story pair:", pair)
    examples, example_reasons = example_replays(test, visits_all, visits_model, vitals_raw, final, rule, recheck,
                                                extra_picks=pair)
    print("first 48 hours for the small multiples ...")
    grid = first_48h(test, visits_all, visits_model, vitals_raw, final)
    for ex, reasons in zip(examples, example_reasons):
        ex["reasons"] = [encode(rs) for rs in reasons]
    odds = shared_zone_odds(vitals_raw, visits_model, zone)

    # --- retraining loop replay ---------------------------------------------------------------------
    print("replaying the weekly retraining loop ...")
    scored, log = replay(feats, visits_model, feats.snapshot_time.min(), feats.snapshot_time.max())
    monthly = summarize_replay(scored)
    guardrail = guardrail_check(feats, visits_model, log)
    print("guardrail:", guardrail)

    # --- worklist payload (test period) --------------------------------------------------------------
    visit_ids = list(test.visit_id.unique())
    vpos = {v: i for i, v in enumerate(visit_ids)}
    vinfo = visits_model.set_index("visit_id").loc[visit_ids]
    mornings = sorted(test.snapshot_time.dt.strftime("%Y-%m-%d").unique())
    mpos = {m: i for i, m in enumerate(mornings)}
    # Board mornings start once everyone in the hospital arrived inside the test period.
    full_census_from = settle(VAL_END).strftime("%Y-%m-%d")

    visits_payload = []
    for vid in visit_ids:
        info = vinfo.loc[vid]
        rc = recheck.loc[vid] if vid in recheck.index else None
        visits_payload.append([
            vid[:6], int(round(info.age)), "M" if info.is_male else "F", int(info[TARGET]),
            info.ed_arrival.strftime("%Y-%m-%d %H:%M"), info.discharge.strftime("%Y-%m-%d %H:%M"),
            None if rc is None else round(float(rc.recheck_risk), 4),
            None if rc is None else int(rc.recheck_readings),
        ])
    rows_payload = [
        [vpos[r.visit_id], mpos[r.snapshot_time.strftime("%Y-%m-%d")], int(round(r.hours_since_arrival)),
         int(r.n_readings), round(float(r.risk), 4), reasons]
        for r, reasons in zip(test.itertuples(), row_reasons)
    ]

    payload = clean({
        "meta": {
            "threshold": BREAK_EVEN_RISK, "uncertain_band": list(NOON_BAND),
            "test_from": VAL_END, "train_until": VAL_END, "full_census_from": full_census_from,
            "n_visits": len(visit_ids), "n_readmitted": int(vinfo[TARGET].sum()),
            "n_predictions": len(test), "mornings": len(mornings),
        },
        "mornings": mornings,
        "visit_fields": ["id", "age", "sex", "readmit", "arrival", "discharge", "noon_risk", "noon_readings"],
        "visits": visits_payload,
        "row_fields": ["visit", "morning", "hours", "readings", "risk", "reasons"],
        "rows": rows_payload,
        "reasons": reason_table,
        "model_table": model_table,
        "single_var_auc": single_var,
        "vital_ranges": ranges_by_group,
        "root_cause": rc_test,
        "root_cause_val": rc_val,
        "validation": val_outcomes,
        "test": test_outcomes,
        "examples": examples,
        "grid": grid,
        "inside_share": odds,
        "loop_log": log.assign(as_of=log.as_of.dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
        "loop_monthly": monthly.to_dict(orient="records"),
        "guardrail": guardrail,
    })
    OUT.write_text("window.BOARD = " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + ";\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")
    return payload


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
