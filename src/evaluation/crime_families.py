from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
df = pd.read_parquet(ROOT / cfg["paths"]["processed_data"] / "clf_all.parquet")

FAMILIES = {
    "Snatching / phone theft": ["Snatching", "Cellphone Snatching", "Mobile Snatching", "Phone Theft", "Street Snatching"],
    "Theft / robbery": ["Theft", "Robbery", "Mugging", "Street Crimes", "Industrial Theft"],
    "Killings": ["Murder", "Homicide", "Targeted Killing"],
    "Gang": ["Gang Violence", "Gang Activity"],
    "Firearms": ["Shootings", "Gun Violence"],
    "Drugs": ["Drug Possession", "Drug Mafia Activity"],
    "Assault / violence": ["Assault", "Violence"],
    "Political / ethnic": ["Political Violence", "Ethnic Conflict"],
    "Organised / property": ["Extortion", "Land Grabbing", "Kidnapping"],
    "Industrial hazards": ["Industrial Hazards"],
}
lookup = {c: f for f, cs in FAMILIES.items() for c in cs}
df["FAMILY"] = df["CRIME_TYPE"].map(lookup)
assert df["FAMILY"].notna().all(), "unmapped crime types: " + str(df.loc[df.FAMILY.isna(), "CRIME_TYPE"].unique())
names = sorted(FAMILIES)
df["FAM_ID"] = df["FAMILY"].map({n: i for i, n in enumerate(names)})
print("Family share of rows:\n", df["FAMILY"].value_counts(normalize=True).round(3).to_string())

tr, va, te = [df[df.SPLIT == s] for s in ["train", "val", "test"]]


def lr(cols):
    ct = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cols)])
    return make_pipeline(ct, LogisticRegression(max_iter=300, class_weight="balanced"))


rng = np.random.default_rng(42)
runs = [("majority family", DummyClassifier(strategy="most_frequent"), ["TOWN_ID"], False),
        ("LR town", lr(["TOWN_ID"]), ["TOWN_ID"], False),
        ("LR town+subdivision", lr(["TOWN_ID", "SUBDIVISION_ID"]), ["TOWN_ID", "SUBDIVISION_ID"], False),
        ("CONTROL shuffled labels", lr(["TOWN_ID", "SUBDIVISION_ID"]), ["TOWN_ID", "SUBDIVISION_ID"], True)]
rows, fitted = [], {}
for name, m, cols, shuf in runs:
    y = rng.permutation(tr.FAM_ID.values) if shuf else tr.FAM_ID.values
    m.fit(tr[cols], y)
    fitted[name] = (m, cols)
    for sp, d in [("val", va), ("test", te)]:
        p = m.predict(d[cols])
        rows.append({"model": name, "split": sp, "accuracy": accuracy_score(d.FAM_ID, p),
                     "macro_F1": f1_score(d.FAM_ID, p, average="macro")})
res = pd.DataFrame(rows).round(4).sort_values(["split", "macro_F1"], ascending=[True, False])
print("\n", res.to_string(index=False))
res.to_csv(ROOT / "reports" / "final" / "crime_family_results.csv", index=False)

m, cols = fitted["LR town+subdivision"]
f1s = f1_score(te.FAM_ID, m.predict(te[cols]), average=None)
print("\nPer-family test F1 (LR town+subdivision):")
print(pd.Series(f1s, index=names).round(3).sort_values(ascending=False).to_string())