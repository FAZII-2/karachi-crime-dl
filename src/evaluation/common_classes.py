from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
df = pd.read_parquet(ROOT / cfg["paths"]["processed_data"] / "clf_all.parquet")

tr_counts = df[df.SPLIT == "train"]["CRIME_TYPE"].value_counts()
common = tr_counts[tr_counts > 1500].index
d = df[df.CRIME_TYPE.isin(common)]
tr, va, te = [d[d.SPLIT == s] for s in ["train", "val", "test"]]
print("common classes:", len(common), "| rows:", len(d), "| chance accuracy ~", round(1 / len(common), 3))


def model(cols):
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cols)])
    return make_pipeline(ct, LogisticRegression(max_iter=300, class_weight="balanced"))


rng = np.random.default_rng(42)
rows = []
for name, cols, shuffle in [("town only", ["TOWN_ID"], False),
                            ("town + subdivision", ["TOWN_ID", "SUBDIVISION_ID"], False),
                            ("town + subdivision (SHUFFLED labels = control)", ["TOWN_ID", "SUBDIVISION_ID"], True)]:
    y = rng.permutation(tr.CRIME_ID.values) if shuffle else tr.CRIME_ID.values
    m = model(cols).fit(tr[cols], y)
    for sp, x in [("val", va), ("test", te)]:
        p = m.predict(x[cols])
        rows.append({"model": name, "split": sp, "accuracy": accuracy_score(x.CRIME_ID, p),
                     "macro_F1": f1_score(x.CRIME_ID, p, average="macro")})
print(pd.DataFrame(rows).round(4).to_string(index=False))