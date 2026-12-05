"""Loading and cleaning the visits and vitals tables."""
from pathlib import Path

import pandas as pd

from .config import DATASET, FOLLOW_UP_DAYS, TRAIN_END, VAL_END


def load_raw(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (visits, vitals). Downloads the Kaggle dataset with kagglehub if no directory is given."""
    # No folder given: download the Kaggle dataset (cached after the first run)
    if data_dir is None:
        import kagglehub
        data_dir = kagglehub.dataset_download(DATASET)
    data_dir = Path(data_dir)
    visits = pd.read_csv(data_dir / "visits.csv", parse_dates=["birth_date", "ed_arrival", "admission", "discharge"])
    vitals = pd.read_csv(data_dir / "vitals.csv", parse_dates=["timestamp"])
    return visits, vitals


def data_end(visits: pd.DataFrame, vitals: pd.DataFrame) -> pd.Timestamp:
    """Last timestamp observed anywhere in the data."""
    return max(visits.discharge.max(), vitals.timestamp.max())


def labels_known_by(visits: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    """True for visits whose 30-day outcome was already known at `when` (discharged 30+ days earlier).

    A model that goes live on a date can only have been trained on these visits.
    """
    return visits.discharge + pd.Timedelta(days=FOLLOW_UP_DAYS) <= when


def clean_visits(visits: pd.DataFrame, end: pd.Timestamp, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (all visits without names, the labelled subset used for training and evaluation).

    Labelled visits exclude those that ended in death (they could not be readmitted) and those
    discharged less than 30 days before the end of the data (their label is incomplete). All
    visits are kept in the first table because earlier visits are valid history for later ones.
    """
    # Sanity checks: one row per visit, and arrival <= admission <= discharge
    assert visits.visit_id.is_unique
    assert ((visits.ed_arrival <= visits.admission) & (visits.admission <= visits.discharge)).all()

    # Names identify people but carry no signal, so drop them
    visits_all = visits.drop(columns=["first_name", "last_name"]).copy()
    visits_all["age"] = (visits_all.ed_arrival - visits_all.birth_date).dt.days / 365.25
    visits_all["is_male"] = visits_all.sex.eq("male").astype(int)

    # A label is final only once 30 days have passed since discharge
    follow_up_complete = visits_all.discharge + pd.Timedelta(days=FOLLOW_UP_DAYS) <= end
    keep = ~visits_all.died & follow_up_complete
    if verbose:
        print(f"Visits: {len(visits_all):,}")
        print(f"  - ended in death:              {visits_all.died.sum():,}")
        print(f"  - incomplete 30-day follow-up: {(~visits_all.died & ~follow_up_complete).sum():,}")
        print(f"  = labelled visits for modeling: {keep.sum():,}  "
              f"(readmission rate {visits_all.loc[keep, 'will_readmit'].mean():.1%})")
    return visits_all, visits_all[keep].copy()


def time_split(features: pd.DataFrame, visits_model: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split snapshot rows by ED arrival date, the way the model would actually have been built.

    - train: arrivals before TRAIN_END whose outcome was known by TRAIN_END (fits the validation model)
    - val:   arrivals TRAIN_END..VAL_END (tunes trees and picks the noon band)
    - final: arrivals before VAL_END whose outcome was known by VAL_END (fits the model that is tested)
    - test:  arrivals from VAL_END on, scored once at the end
    Requiring the outcome to be known stops a model learning from readmissions that hadn't happened yet.
    """
    known = visits_model.set_index("visit_id")
    by_train_end = features.visit_id.map(labels_known_by(known, TRAIN_END))
    by_val_end = features.visit_id.map(labels_known_by(known, VAL_END))
    arrival = features.ed_arrival
    return {
        "train": features[(arrival < TRAIN_END) & by_train_end],
        "val": features[(arrival >= TRAIN_END) & (arrival < VAL_END)],
        "final": features[(arrival < VAL_END) & by_val_end],
        "test": features[arrival >= VAL_END],
    }
