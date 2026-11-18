"""Egy JSON-ban megadott levél besorolása a mentett modellel."""

import argparse
import json
from pathlib import Path

import joblib

from dataset import normalize_text
from features import assess_risk, extract_features, validate_risk_config

ROOT = Path(__file__).resolve().parent


def analyze_email(record, bundle):
    if not isinstance(record, dict):
        raise ValueError("A JSON bemenetnek egyetlen levélobjektumot kell tartalmaznia.")
    for key in ("subject", "body"):
        if key not in record or not isinstance(record[key], str):
            raise ValueError(f"A {key} mező kötelező szöveg.")
    for key in ("sender", "reply_to"):
        if record.get(key) is not None and not isinstance(record[key], str):
            raise ValueError(f"A {key} mező szöveg vagy null lehet.")
    text = (normalize_text(record["subject"]) + "\n" + normalize_text(record["body"])).strip()
    if not text:
        raise ValueError("A tárgy és a törzs egyszerre nem lehet üres.")
    config = bundle["risk_config"]
    validate_risk_config(config)
    features = extract_features(record)
    model = bundle["pipeline"]
    label = int(model.predict([text])[0])
    score = float(model.predict_proba([text])[0, list(model.classes_).index(1)])
    return {
        "predicted_label": label, "classification": "adathalász" if label else "normál",
        "model_score_uncalibrated": score,
        "risk": assess_risk(features, label, config), "features": features,
        "interpretation": "A modellpontszám nincs kalibrálva. A kockázati pontszám szabályalapú jelzés, nem bizonyított valószínűség.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", type=Path, default=ROOT / "examples" / "gyanus_level.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "baseline.joblib")
    args = parser.parse_args()
    if not args.model.exists():
        parser.error("Hiányzik a modell. Először futtasd a train.py fájlt.")
    try:
        record = json.loads(args.email.read_text(encoding="utf-8-sig"))
        bundle = joblib.load(args.model)
        analysis = analyze_email(record, bundle)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(analysis, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
