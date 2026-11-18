
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from dataset import load_dataset

ROOT = Path(__file__).resolve().parent

# A második adathalmaz beolvasása
source = pd.read_csv(
    ROOT / "data" / "Phishing_validation_emails_v3.csv"
)

# Oszlopok átalakítása a meglévő program formátumára
source["Email Type"] = source["Email Type"].map({
    "Safe Email": "0",
    "Phishing Email": "1"
})

if source["Email Type"].isna().any():
    raise ValueError("Ismeretlen e-mail-kategória!")

converted = pd.DataFrame({
    "subject": "",
    "body": source["Email Text"].fillna(""),
    "label": source["Email Type"]
})

# A meglévő adattisztítás használata
temporary = ROOT / "data" / "_external_converted.csv"
converted.to_csv(temporary, index=False, encoding="utf-8-sig")

try:
    test, cleaning = load_dataset(temporary)
finally:
    temporary.unlink(missing_ok=True)

# Ellenőrizzük, nincs-e egyezés az eredeti adatokkal
membership = pd.read_csv(
    ROOT / "reports" / "split_membership.csv",
    dtype=str
)

for column in ("content_sha256", "text_sha256"):
    overlap = set(test[column]) & set(membership[column])
    if overlap:
        raise ValueError(
            f"Adatátfedés található: {column}, {len(overlap)} rekord"
        )

# A KORÁBBAN betanított modell betöltése
saved = joblib.load(ROOT / "models" / "baseline.joblib")
model = saved["pipeline"]

# Új adatok osztályozása, újratanítás nélkül
predicted = model.predict(test["text"])
actual = test["label"]

results = {
    "total": len(test),
    "cleaning": cleaning,
    "accuracy": accuracy_score(actual, predicted),
    "precision": precision_score(actual, predicted, zero_division=0),
    "recall": recall_score(actual, predicted, zero_division=0),
    "f1": f1_score(actual, predicted, zero_division=0),
    "confusion_matrix": confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).tolist()
}

print("\nMÁSODIK TESZT EREDMÉNYEI")
print(f"Vizsgált levelek: {results['total']}")

for name in ("accuracy", "precision", "recall", "f1"):
    print(f"{name}: {results[name]:.2%}")

print("Konfúziós mátrix:", results["confusion_matrix"])

report_path = ROOT / "reports" / "external_test.json"
report_path.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)
print(f"Eredmények mentve: {report_path}")
