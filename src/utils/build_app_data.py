from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "processed"
OUT = ROOT / "app" / "data"
OUT.mkdir(parents=True, exist_ok=True)

clf = pd.read_parquet(P / "clf_all.parquet")
sub = (clf[["TOWN", "SUBDIVISION", "TOWN_ID", "SUBDIVISION_ID", "LATITUDE", "LONGITUDE", "LAT_Z", "LON_Z"]]
       .drop_duplicates("SUBDIVISION_ID").sort_values(["TOWN", "SUBDIVISION"]))
sub.to_csv(OUT / "subdivisions.csv", index=False)

pd.read_parquet(P / "weekly_counts.parquet").to_csv(OUT / "weekly_counts.csv")
print("subdivisions:", len(sub), "| saved to", OUT)