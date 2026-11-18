"""TF-IDF + MultinomialNB baseline: tanítás, független teszt, mentett eredmények."""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from dataset import load_dataset
from download_data import DATA_FILE, EXPECTED_MD5, checksum
from features import assess_risk, extract_features, validate_risk_config


def build_model():
    
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            max_features=20000, sublinear_tf=True, min_df=1,
        )),
        ("classifier", MultinomialNB(alpha=1.0)),
    ])


def split_data(frame, seed=42, test_size=0.2):
    train, test = train_test_split(
        frame, test_size=test_size, random_state=seed, stratify=frame["label"]
    )
    for key in ("content_sha256", "text_sha256"):
        if not set(train[key]).isdisjoint(test[key]):
            raise ValueError("Azonos szöveg került a tanító- és teszthalmazba.")
    return train, test


def evaluate(y_true, predicted):
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predicted, labels=[0, 1], target_names=["normal", "phishing"],
            output_dict=True, zero_division=0,
        ),
    }


def class_counts(frame):
    return {str(key): int(value) for key, value in frame["label"].value_counts().items()}


def write_summary(report, output):
    scores = report["baseline"]
    clean = report["cleaning"]
    tn, fp = scores["confusion_matrix"][0]
    fn, tp = scores["confusion_matrix"][1]
    lines = [
        "# Első baseline: valóban lefuttatott mérés", "",
        "TF-IDF + MultinomialNB, a tárgy és a törzs alapján. Pozitív osztály: 1 = adathalász.", "",
        f"- Forrásfájl: `{report['dataset']['filename']}`.",
        f"- Forrás: {report['dataset']['record_url']}",
        f"- Bemeneti levelek: {clean['raw_rows']}.",
        f"- Eltávolított üres / ellentmondásos / ismétlődő sorok: "
        f"{clean['empty_rows_removed']} / {clean['conflicting_label_rows_removed']} / {clean['duplicate_rows_removed']}.",
        f"- Megmaradt levelek: {clean['clean_rows']}.",
        f"- Tanítás: {report['split']['train_rows']}; teszt: {report['split']['test_rows']}.",
        f"- Rétegzett 80/20 felosztás, véletlenmag: {report['split']['seed']}.", "",
        "| Mutató | Mért érték |", "|---|---:|",
        *[f"| {name} | {scores[name]:.6f} ({scores[name]:.2%}) |" for name in ("accuracy", "precision", "recall", "f1")],
        "", "## Konfúziós mátrix", "",
        "| Valós címke / jóslat | Normál (0) | Adathalász (1) |",
        "|---|---:|---:|", f"| Normál (0) | {tn} (TN) | {fp} (FP) |",
        f"| Adathalász (1) | {fn} (FN) | {tp} (TP) |", "",
        f"Téves riasztás: {fp}. Fel nem ismert adathalász levél: {fn}.", "",
        "![Konfúziós mátrix](confusion_matrix.png)", "",
        "## Mit jelentenek a mutatók?", "",
        "- Accuracy: az összes levél mekkora részét soroltuk helyesen be.",
        "- Precision: a riasztások mekkora része volt valóban adathalász.",
        "- Recall: a valódi adathalász levelek mekkora részét ismertük fel.",
        "- F1: a precision és recall harmonikus átlaga.", "",
        "## Kockázati kategóriák", "",
        "A külön szabályrendszer megfigyelt kategóriaszámai a teszthalmazon:", "",
        *[f"- {name}: {count}." for name, count in report["risk_category_counts_on_test"].items()], "",
        "Ezek leíró darabszámok. Az adathalmaz nem tartalmaz alacsony/közepes/magas "
        "kockázati alapigazságot, ezért a kategóriák pontosságát nem mértük.", "",
        "## A következtetések határai", "",
        "A mérés erre a történeti, jellemzően angol nyelvű kutatási adathalmazra és erre a "
        "felosztásra érvényes. Nem igazolja a magyar vagy az éles vállalati alkalmazás minőségét. "
        "A források és levélsablonok sajátosságai javíthatják a belső teszteredményt. "
        "Az ismétlődő normalizált szövegeket eltávolítottuk, de a közel azonos sablonok, "
        "levélszálak és időbeli eltérések elkülönítése további feladat.", "",
        "A melléklet- és Reply-To-adatok ebből a CSV-ből hiányoznak; ezek ellenőrzése ismeretlen. "
        "A kockázati pontszám heurisztika. A Naive Bayes modellpontszáma nincs kalibrálva, "
        "így nem tekinthető megbízható támadási valószínűségnek.", "",
        "A teljes mérési adat, szoftververziók és fájlellenőrzőösszegek: `metrics.json`.", "",
    ]
    (output / "EREDMENYEK.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.exists():
        parser.error("Hiányzik az adathalmaz. Először futtasd a download_data.py fájlt.")
    if args.data.resolve() == DATA_FILE.resolve() and checksum(args.data, "md5") != EXPECTED_MD5:
        parser.error("A kutatási adathalmaz ellenőrzőösszege eltér. Töltsd le újra.")
    config = json.loads((ROOT / "risk_config.json").read_text(encoding="utf-8"))
    validate_risk_config(config)
    frame, cleaning = load_dataset(args.data)
    train, test = split_data(frame, seed=args.seed)
    model = build_model()
    model.fit(train["text"], train["label"])
    predicted = model.predict(test["text"])
    positive_column = list(model.classes_).index(1)
    model_scores = model.predict_proba(test["text"])[:, positive_column]
    scores = evaluate(test["label"], predicted)

    # A kiegészítő szabályokat külön értékeljük; nem módosítják a baseline tanítását.
    all_features = [extract_features(record) for record in frame.to_dict("records")]
    test_features = [extract_features(record) for record in test.to_dict("records")]
    risk = [assess_risk(feature, label, config) for feature, label in zip(test_features, predicted)]
    categories = {name: sum(item["category"] == name for item in risk) for name in ("alacsony", "közepes", "magas")}
    reports = ROOT / "reports"
    models = ROOT / "models"
    reports.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    software = {name: version(name) for name in ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "matplotlib")}
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "filename": args.data.name, "sha256": checksum(args.data),
            "record_url": "https://zenodo.org/records/8339691" if args.data.resolve() == DATA_FILE.resolve() else "egyedi bemenet",
            "labels": {"0": "normal", "1": "phishing"},
        },
        "python": platform.python_version(), "platform": platform.platform(), "software": software,
        "cleaning": cleaning,
        "split": {
            "seed": args.seed, "test_fraction": 0.2, "stratified": True,
            "train_rows": len(train), "test_rows": len(test),
            "train_class_counts": class_counts(train), "test_class_counts": class_counts(test),
            "exact_content_overlap": 0, "exact_text_overlap": 0,
        },
        "model": {
            "name": "TF-IDF + MultinomialNB", "text_columns": ["subject", "body"],
            "max_features": 20000, "vocabulary_size": len(model["tfidf"].vocabulary_),
            "ngram_range": [1, 2], "sublinear_tf": True, "strip_accents": "unicode",
            "min_df": 1, "alpha": 1.0, "fit_on_training_only": True,
        },
        "baseline": scores,
        "risk_config": config, "risk_category_counts_on_test": categories,
        "feature_coverage_on_clean_dataset": {
            "text_checked_rows": len(frame),
            "sender_available_rows": sum(item["sender_known"] for item in all_features),
            "reply_to_comparable_rows": sum(item["reply_to_domain_mismatch"] is not None for item in all_features),
            "attachments_known_rows": sum(item["attachments_known"] for item in all_features),
            "rows_with_url_extracted_from_text": sum(item["url_count"] > 0 for item in all_features),
        },
        "code_sha256": {name: checksum(ROOT / name) for name in ("dataset.py", "features.py", "train.py", "risk_config.json")},
    }
    (reports / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result = test[["source_row", "content_sha256", "label"]].copy()
    result["predicted_label"] = predicted
    result["model_score_uncalibrated"] = model_scores
    result["risk_score"] = [item["score"] for item in risk]
    result["risk_category"] = [item["category"] for item in risk]
    result.to_csv(reports / "test_predictions.csv", index=False, encoding="utf-8-sig")
    membership = pd.concat([train.assign(split="train"), test.assign(split="test")])
    membership[["source_row", "content_sha256", "text_sha256", "label", "split"]].sort_values("source_row").to_csv(
        reports / "split_membership.csv", index=False, encoding="utf-8-sig"
    )
    figure, axis = plt.subplots(figsize=(6.2, 5.2), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        test["label"], predicted, labels=[0, 1], display_labels=["Normál (0)", "Adathalász (1)"],
        ax=axis, cmap="Blues", colorbar=False, values_format="d"
    )
    axis.set(title="TF-IDF + MultinomialNB: teszteredmény", xlabel="Becsült címke", ylabel="Valós címke")
    figure.savefig(reports / "confusion_matrix.png", dpi=180)
    plt.close(figure)
    joblib.dump({"pipeline": model, "risk_config": config, "software": software,
                 "dataset_sha256": report["dataset"]["sha256"]}, models / "baseline.joblib")
    write_summary(report, reports)
    print(f"Tanítólevelek: {len(train)} | Tesztlevelek: {len(test)}")
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"{name:10s}: {scores[name]:.4f}")
    print("Konfúziós mátrix [[TN, FP], [FN, TP]]:", scores["confusion_matrix"])
    print("Részletek: reports/EREDMENYEK.md")


if __name__ == "__main__":
    main()
