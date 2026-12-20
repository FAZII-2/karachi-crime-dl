# Deep Learning for Crime Pattern Analysis and Forecasting in Karachi

ANN course Complex Computing Problem, Iqra University. An end-to-end open-source pipeline in Keras/TensorFlow:
raw data, EDA, preprocessing, baselines, neural models, tuning, evaluation and a Streamlit app.

**Dataset:** [Karachi Synthetic Crime Dataset 2020-2025](https://www.kaggle.com/datasets/rabiaaaimtiaz/karachi-synthetic-crime-dataset-20202025)
(Kaggle, MIT licence, ~100,000 rows). The raw data is not stored in this repo. Download it into `data/raw/`.
The data is **synthetic**: nothing in this project describes real crime.

## Key results (time-based split: train Jun 2020-May 2023, val to May 2024, test to May 2025)

| Task | Best model | Test result | Reference |
|---|---|---|---|
| Next-week count per town | GRU = town average | MAE 3.77 | Town mean 3.77, last week 5.30 |
| Severity (Low/Med/High) | MLP with embeddings (3 seeds) | macro-F1 0.580 +/- 0.001 | Logistic reg. 0.574, chance 0.29 |
| Crime family (10 classes) | Logistic regression | macro-F1 0.231 | Shuffled control 0.066 |
| Crime type (14 common classes) | Logistic regression | macro-F1 0.163 | Shuffled control 0.059 |
| Anomaly detection | Autoencoder | 1.8% flagged | Simulated noise 2.9% (KS p = 0.30) |

## Honest findings
- Weekly counts are consistent with random Poisson noise (variance/mean = 1.02, no autocorrelation), so no model beats the town average.
- 13 rare crime types each occur in only 1-2 subdivisions, which inflates all-27-class scores (macro-F1 0.34).
- Only location carries signal; month, weekday and year add nothing.
- Flagged "anomalies" are random fluctuations.

## Ethics
Severity and crime-type models learn neighbourhood averages. Using them to direct policing would reinforce place-based bias.
They must not be used for real-world decisions.

## Structure
- `notebooks/` EDA and Kaggle training notebooks
- `src/` preprocessing, baselines, evaluation and plotting code
- `models/saved/` trained models, scalers, encoders
- `reports/figures/`, `reports/final/` figures and result tables
- `app/` Streamlit app

## Reproduce
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
# put the Kaggle CSV in data/raw/
python -m src.data.preprocess
python -m src.models.baselines_forecast
python -m src.models.baselines_clf
python -m src.evaluation.severity_task
python -m src.utils.build_app_data
streamlit run app/streamlit_app.py
```
Neural models were trained in Kaggle Notebooks (see `notebooks/`) and downloaded into `models/saved/`.

## Team
Faizan Ali (ID), NAME 2 (ID), NAME 3 (ID)

## Licence
Code: MIT (see `LICENSE`). Dataset: MIT, credit to its Kaggle author.