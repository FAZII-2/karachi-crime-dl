from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.plotting import set_theme, save_fig, PALETTE

set_theme()
F = Path(__file__).resolve().parents[2] / "reports" / "final"
pred = pd.read_csv(F / "forecast_test_predictions.csv", parse_dates=["week"])

# 1. Forecast vs actual (largest and smallest town)
fig, axes = plt.subplots(2, 1, figsize=(13, 8))
for ax, town in zip(axes, ["Orangi Town", "Bin Qasim Town"]):
    d = pred[pred.town == town].sort_values("week")
    ax.plot(d.week, d.actual, color="#444", lw=1.8, label="actual")
    ax.plot(d.week, d.GRU, color=PALETTE[1], lw=2, label="GRU")
    ax.plot(d.week, d.town_mean, color=PALETTE[2], ls="--", lw=2, label="town mean")
    ax.set_title(f"{town}: forecast vs actual (test year)", loc="left"); ax.legend(ncol=3)
fig.tight_layout(); save_fig(fig, "11_forecast_vs_actual"); plt.close(fig)

# 2. Per-town MAE: GRU vs town mean
mae = pred.groupby("town").apply(lambda g: pd.Series({
    "mean weekly count": g.actual.mean(),
    "town mean": (g.actual - g.town_mean).abs().mean(),
    "GRU": (g.actual - g.GRU).abs().mean()}), include_groups=False).sort_values("mean weekly count", ascending=False)
fig, ax = plt.subplots(figsize=(13, 6))
mae[["town mean", "GRU"]].plot.bar(ax=ax, color=[PALETTE[2], PALETTE[1]], width=0.8)
ax.set_title("Per-town test MAE (towns sorted by size)"); ax.set_ylabel("MAE (incidents/week)")
plt.xticks(rotation=60, ha="right")
save_fig(fig, "12_per_town_error"); plt.close(fig)
print(mae.round(2).to_string())

# 3. Forecasting model comparison (test MAE)
fc = pd.concat([pd.read_csv(F / "baseline_forecast.csv"), pd.read_csv(F / "forecast_results.csv")])
fc = fc[fc.split == "test"].drop_duplicates("model").sort_values("MAE")
fig, ax = plt.subplots(figsize=(10, 5))
cols = [PALETTE[0] if m in ("LSTM", "GRU", "CNN1D") else PALETTE[7] for m in fc.model]
ax.barh(fc.model, fc.MAE, color=cols)
for i, v in enumerate(fc.MAE): ax.text(v, i, f" {v:.3f}", va="center")
ax.set_title("Forecasting: test MAE (blue = neural, grey = baselines)"); ax.invert_yaxis()
save_fig(fig, "13_forecast_model_comparison"); plt.close(fig)

# 4. Severity model comparison (test macro-F1); baseline numbers are from the severity_task output
sev = pd.read_csv(F / "severity_results.csv")
comp = pd.Series({"shuffled-label control": 0.2927, "majority class": 0.2374, "LR town only": 0.4686,
                  "random forest": 0.5346, "logistic regression": 0.5741,
                  "MLP (mean of 3 seeds)": sev.test_macroF1.mean()}).sort_values()
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(comp.index, comp.values, color=[PALETTE[0] if "MLP" in i else PALETTE[7] for i in comp.index])
for i, v in enumerate(comp.values): ax.text(v, i, f" {v:.3f}", va="center")
ax.set_title("Severity classification: test macro-F1"); ax.set_xlim(0, 0.7)
save_fig(fig, "14_severity_model_comparison"); plt.close(fig)
print("Saved figures 11-14 to reports/figures")