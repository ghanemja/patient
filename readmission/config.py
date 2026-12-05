"""Constants shared by the notebook, the dashboard builder and the retraining loop."""
import pandas as pd

DATASET = "brookehamilton/hca-synthetic-patients"
SEED = 42

FOLLOW_UP_DAYS = 30           # readmission window
SNAPSHOT_HOUR = 6             # the model runs every day at 6AM
TARGET = "will_readmit"

VITALS = ["heart_rate", "systolic_bp", "diastolic_bp", "temperature"]
VITAL_STATS = ["mean", "std", "min", "max", "last", "slope_per_day"]

FEATURES = [
    # L: length of stay so far
    "hours_since_arrival", "days_since_admission", "is_admitted", "hours_in_ed",
    # A: acuity proxies
    "ed_wait_hours", "ed_census_at_arrival", "arrival_hour", "arrival_weekday",
    # E: prior use
    "prior_visits_180d", "prior_visits_total", "days_since_last_discharge", "is_readmission_visit",
    # demographics and hospital load
    "age", "is_male", "hospital_census",
    # vitals so far
    "n_readings",
    *[f"{vital}_{stat}" for vital in VITALS for stat in VITAL_STATS],
]

# Time-based split by ED arrival date.
TRAIN_END = pd.Timestamp("2012-09-01")
VAL_END = pd.Timestamp("2012-11-01")

# First-morning scores inside this band count as unsure and are re-scored at noon.
# Chosen on the validation set only (notebook section 8.6): the narrowest band, rounded out to whole
# percents, that holds every wrong first-morning call there (they ranged from 1.2% to 78.5%).
NOON_BAND = (0.01, 0.79)

# Placeholder economics: replace with the hospital's figures.
FINE_PER_READMISSION = 15_000
INTERVENTION_COST = 500
INTERVENTION_EFFECTIVENESS = 0.20
BREAK_EVEN_RISK = INTERVENTION_COST / (INTERVENTION_EFFECTIVENESS * FINE_PER_READMISSION)
