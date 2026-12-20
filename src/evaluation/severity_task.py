from pathlib import Path
import numpy as np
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
df = pd.read_parquet(ROOT / cfg["paths"]["processed_data"] / "clf_all.parquet")

# 3-level target from the score (1-4 Low, 5-7 Medium, 8-10 High); CRIME_TYPE and the score are NOT inputs
df["SEV"] = pd.cut(df["SEVERITY_SCORE"], [0, 4, 7, 10], labels=[0, 1, 2]).astype(int)
print("Class share:", df["SEV"].value_counts(normalize=True).round(3).sort_index().to_dict(), "(0=Low,1=Med,2=High)")
tr, va, te = [df[df.SPLIT == s] for s in ["train", "val", "test"]]

TIME = ["MONTH_SIN", "MONTH_COS", "DOW_SIN", "DOW_COS"]


def lr(cat, num=()):
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough")
    return make_pipeline(ct, LogisticRegression(max_iter=300, class_weight="balanced"))


rng = np.random.default_rng(42)
models = [
    ("majority class", DummyClassifier(strategy="most_frequent"), ["TOWN_ID"], False),
    ("LR town", lr(["TOWN_ID"]), ["TOWN_ID"], False),
    ("LR town+subdivision", lr(["TOWN_ID", "SUBDIVISION_ID"]), ["TOWN_ID", "SUBDIVISION_ID"], False),
    ("LR town+subdivision+time", lr(["TOWN_ID", "SUBDIVISION_ID"]), ["TOWN_ID", "SUBDIVISION_ID"] + TIME, False),
    ("RF town+subdivision+time", RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=42), ["TOWN_ID", "SUBDIVISION_ID"] + TIME, False),
    ("CONTROL shuffled labels", lr(["TOWN_ID", "SUBDIVISION_ID"]), ["TOWN_ID", "SUBDIVISION_ID"], True),
]
rows = []
for name, m, cols, shuf in models:
    y = rng.permutation(tr.SEV.values) if shuf else tr.SEV.values
    m.fit(tr[cols], y)
    for sp, x in [("val", va), ("test", te)]:
        p = m.predict(x[cols])
        rows.append({"model": name, "split": sp, "accuracy": accuracy_score(x.SEV, p),
                     "macro_F1": f1_score(x.SEV, p, average="macro")})
print(pd.DataFrame(rows).round(4).sort_values(["split", "macro_F1"], ascending=[True, False]).to_string(index=False))