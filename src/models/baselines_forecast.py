from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
P = ROOT / cfg["paths"]["processed_data"]
OUT = ROOT / "reports" / "final"
OUT.mkdir(parents=True, exist_ok=True)

w = pd.read_parquet(P / "weekly_counts.parquet")
split = pd.read_parquet(P / "weekly_split.parquet")["SPLIT"]

train_mean = w[split == "train"].mean()
preds = {
    "naive (last week)": w.shift(1),
    "seasonal naive (52w)": w.shift(52),
    "rolling mean (8w)": w.shift(1).rolling(8).mean(),
    "town mean (train)": pd.DataFrame(np.tile(train_mean.values, (len(w), 1)), index=w.index, columns=w.columns),
}


def metrics(y, p):
    e = (y - p).values.ravel()
    yy = y.values.ravel()
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "MAPE %": (np.abs(e) / yy).mean() * 100}


rows = []
for sp in ["val", "test"]:
    y = w[split == sp]
    for name, p in preds.items():
        rows.append({"split": sp, "model": name, **metrics(y, p.loc[y.index])})
res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
res.to_csv(OUT / "baseline_forecast.csv", index=False)

# per-town test MAE for two baselines
y = w[split == "test"]
pt = pd.DataFrame({
    "mean_weekly_count": y.mean(),
    "MAE naive": (y - preds["naive (last week)"].loc[y.index]).abs().mean(),
    "MAE town mean": (y - preds["town mean (train)"].loc[y.index]).abs().mean(),
}).round(2)
print("\nPer-town test error:\n", pt.sort_values("mean_weekly_count", ascending=False).to_string())
pt.to_csv(OUT / "baseline_forecast_per_town.csv")