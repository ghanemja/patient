# Readmission Modeling

Every morning at 6AM the model scores each patient in the hospital for their risk of being readmitted within 30 days of discharge, so Case Management can plan extra support at the 7AM huddle.

## What's here

- [`readmission_model.ipynb`](readmission_model.ipynb): the full analysis, with outputs
- [`dashboard/index.html`](dashboard/index.html): interactive dashboard, live at [ghanemja.github.io/patient/dashboard](https://ghanemja.github.io/patient/dashboard/)
- [`readmission/`](readmission/): the pipeline code shared by the notebook and the dashboard
- [`dashboard/build_dashboard.py`](dashboard/build_dashboard.py): rebuilds the dashboard's data

## Results

Test set: Nov 2012 – Jan 2013, 856 visits.

- First-morning AUC 0.996 with LightGBM. The current approach is random (AUC about 0.5).
- At the first 6AM run: 88 of 92 readmissions caught, 20 false alarms.
- Every wrong call came from a patient with only a few vitals readings. Re-scoring the unsure ones at noon catches 92 of 92 on day one, with 2 false alarms.

The data is synthetic, and this accuracy comes from how it was generated. Real readmission models usually reach AUC 0.65–0.75.

## Run it

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace readmission_model.ipynb
python dashboard/build_dashboard.py
```

Needs Python 3.12 or newer. The [Kaggle dataset](https://www.kaggle.com/datasets/brookehamilton/hca-synthetic-patients) downloads automatically.
