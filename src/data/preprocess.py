import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
OUT = ROOT / cfg["paths"]["processed_data"]
ART = ROOT / cfg["paths"]["models"]
OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)
TRAIN_END = pd.Timestamp(cfg["split"]["train_end"])
VAL_END = pd.Timestamp(cfg["split"]["val_end"])


def split_of(dates):
    return np.where(dates <= TRAIN_END, "train", np.where(dates <= VAL_END, "val", "test"))


# ---------- 1. load ----------
raw = next((ROOT / cfg["paths"]["raw_data"]).glob("*.csv"))
df = pd.read_csv(raw)
df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
df = df.sort_values("DATE").reset_index(drop=True)
df["SPLIT"] = split_of(df["DATE"])
print("Rows per split:", df["SPLIT"].value_counts().to_dict())

# ---------- 2. leakage evidence (before dropping) ----------
chk = df.groupby("TOWN").agg(n=("INCIDENT_ID", "size"), prio=("TOWN_PRIORITY_RANK", "first"),
                             risk=("TOWN_RISK_LEVEL", "first"), mean_sev=("SEVERITY_SCORE", "mean"))
print(chk.sort_values("n", ascending=False).round(2))
print("RANK unique per SUBDIVISION (max):", df.groupby("SUBDIVISION")["RANK"].nunique().max())

# ---------- 3. forecasting table: weekly count per town ----------
weekly = df.set_index("DATE").groupby("TOWN").resample("W").size().unstack(0).iloc[:-1]  # drop partial last week
weekly.index.name = "WEEK_END"
wsplit = pd.Series(split_of(weekly.index), index=weekly.index, name="SPLIT")
print("Weeks per split:", wsplit.value_counts().to_dict(), "| weeks:", len(weekly), "| towns:", weekly.shape[1])

train_w = weekly[wsplit == "train"]
w_stats = pd.DataFrame({"mean": train_w.mean(), "std": train_w.std()})  # fit on TRAIN only
weekly_scaled = (weekly - w_stats["mean"]) / w_stats["std"]

weekly.to_parquet(OUT / "weekly_counts.parquet")
weekly_scaled.to_parquet(OUT / "weekly_scaled.parquet")
wsplit.to_frame().to_parquet(OUT / "weekly_split.parquet")
joblib.dump(w_stats, ART / "weekly_scaler.joblib")

# ---------- 4. classification table ----------
DROP = ["INCIDENT_ID", "SOURCE", "IS_WHITE_ZONE", "IS_RED_ZONE", "IS_ORANGE_ZONE", "IS_YELLOW_ZONE",
        "IS_GREEN_ZONE", "RISK_ZONE", "TOWN_RISK_LEVEL", "TOWN_PRIORITY_RANK",
        "SUBDIVISION_RISK_LEVEL", "SUBDIVISION_PRIORITY_RANK", "RANK", "SEVERITY"]
clf = df.drop(columns=DROP).copy()

month, dow = clf["DATE"].dt.month, clf["DATE"].dt.dayofweek
clf["MONTH_SIN"], clf["MONTH_COS"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
clf["DOW_SIN"], clf["DOW_COS"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)

is_tr = clf["SPLIT"] == "train"

# categorical ids (fit on train; unseen -> -1)
cat_cols = ["TOWN", "SUBDIVISION"]
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(clf.loc[is_tr, cat_cols])
clf[["TOWN_ID", "SUBDIVISION_ID"]] = enc.transform(clf[cat_cols]).astype(int)
print("Unseen town/subdivision rows:", int((clf[["TOWN_ID", "SUBDIVISION_ID"]] == -1).any(axis=1).sum()))

# lat/long scaling (fit on train)
ll = StandardScaler().fit(clf.loc[is_tr, ["LATITUDE", "LONGITUDE"]])
clf[["LAT_Z", "LON_Z"]] = ll.transform(clf[["LATITUDE", "LONGITUDE"]])

# target ids (classes from train)
classes = sorted(clf.loc[is_tr, "CRIME_TYPE"].unique())
clf["CRIME_ID"] = clf["CRIME_TYPE"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)
print("Rows with unseen crime type:", int((clf["CRIME_ID"] == -1).sum()))
clf["SEVERITY_ID"] = clf["SEVERITY_SCORE"] - 1  # 0..9 for the alternative target

# class weights from train only
cw = compute_class_weight("balanced", classes=np.arange(len(classes)), y=clf.loc[is_tr, "CRIME_ID"])
class_weights = {int(i): float(w) for i, w in enumerate(cw)}

clf.to_parquet(OUT / "clf_all.parquet")
joblib.dump(enc, ART / "cat_encoder.joblib")
joblib.dump(ll, ART / "latlon_scaler.joblib")
json.dump(classes, open(ART / "crime_classes.json", "w"), indent=2)
json.dump(class_weights, open(ART / "class_weights.json", "w"), indent=2)

print("\nClassification table:", clf.shape, "| classes:", len(classes))
print(clf.groupby("SPLIT")["DATE"].agg(["min", "max", "size"]))
print("Saved to", OUT)