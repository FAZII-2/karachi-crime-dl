from pathlib import Path
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
P = ROOT / cfg["paths"]["processed_data"]
OUT = ROOT / "reports" / "final"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(P / "clf_all.parquet")
tr, va, te = [df[df["SPLIT"] == s] for s in ["train", "val", "test"]]
LOC = ["TOWN_ID", "SUBDIVISION_ID", "LAT_Z", "LON_Z"]
TIME = ["MONTH_SIN", "MONTH_COS", "DOW_SIN", "DOW_COS"]
Y = "CRIME_ID"


def lr(cols):
    cat = [c for c in cols if c in ("TOWN_ID", "SUBDIVISION_ID")]
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough")
    return make_pipeline(ct, LogisticRegression(max_iter=300, class_weight="balanced"))


def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=42)


models = {
    "majority class": (DummyClassifier(strategy="most_frequent"), LOC),
    "logistic reg (location)": (lr(LOC), LOC),
    "logistic reg (location+time)": (lr(LOC + TIME), LOC + TIME),
    "random forest (location)": (rf(), LOC),
    "random forest (location+time)": (rf(), LOC + TIME),
}

rows = []
for name, (m, cols) in models.items():
    m.fit(tr[cols], tr[Y])
    for sp, d in [("val", va), ("test", te)]:
        p = m.predict(d[cols])
        rows.append({"model": name, "split": sp, "accuracy": accuracy_score(d[Y], p),
                     "macro_F1": f1_score(d[Y], p, average="macro")})
    print("done:", name)

# lookup baseline: most common crime type per subdivision in train
look = tr.groupby("SUBDIVISION_ID")[Y].agg(lambda s: s.mode().iloc[0])
for sp, d in [("val", va), ("test", te)]:
    p = d["SUBDIVISION_ID"].map(look)
    rows.append({"model": "subdivision lookup (top crime)", "split": sp,
                 "accuracy": accuracy_score(d[Y], p), "macro_F1": f1_score(d[Y], p, average="macro")})

res = pd.DataFrame(rows).round(4).sort_values(["split", "macro_F1"], ascending=[True, False])
print(res.to_string(index=False))
res.to_csv(OUT / "baseline_clf.csv", index=False)