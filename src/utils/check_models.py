from pathlib import Path
import json
import joblib
from tensorflow import keras

M = Path(__file__).resolve().parents[2] / "models" / "saved"
for f in sorted(M.glob("*.keras")):
    keras.models.load_model(f)
    print("OK", f.name)
for f in sorted(M.glob("*.joblib")):
    joblib.load(f)
    print("OK", f.name)
for f in sorted(M.glob("*.json")):
    json.load(open(f))
    print("OK", f.name)