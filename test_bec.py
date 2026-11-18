import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from dataset import fingerprint, normalize_text


ROOT = Path(__file__).resolve().parent

INPUTS = [
    ROOT / "data" / "bec" / "BEC-1-human.csv",
    ROOT / "data" / "bec" / "BEC-2-human.csv",
]

MODEL_PATH = ROOT / "models" / "baseline.joblib"
MEMBERSHIP_PATH = ROOT / "reports" / "split_membership.csv"
REPORT_DIR = ROOT / "reports"


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parts = []

    # 1. A ket BEC-adathalmaz beolvasasa
    for path in INPUTS:
        if not path.is_file():
            raise FileNotFoundError(
                f"Hianyzik a BEC-adatfajl: {path}"
            )

        part = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

        required = {"subject", "body", "Human"}

        if not required.issubset(part.columns):
            missing = sorted(required - set(part.columns))
            raise ValueError(
                f"Hianyzo oszlopok: {path.name}: {missing}"
            )

        part["source_file"] = path.name
        part["source_row"] = range(1, len(part) + 1)
        parts.append(part)

    source = pd.concat(parts, ignore_index=True)

    original_rows = len(source)

    source["human_rating"] = (
        source["Human"].str.strip().str.lower()
    )

    ratings = {
        str(k): int(v)
        for k, v in source["human_rating"].value_counts().items()
    }

    unknown = (
        set(source["human_rating"].unique())
        - {"positive", "neutral", "negative"}
    )

    if unknown:
        raise ValueError(
            f"Ismeretlen Human ertekek: {sorted(unknown)}"
        )

    # 2. Csak a pozitiv BEC-mintak kivalasztasa
    frame = source.loc[
        source["human_rating"].eq("positive")
    ].copy()

    excluded = original_rows - len(frame)

    # 3. Ugyanaz a normalizalas, mint az eredeti modellnel
    for column in ("subject", "body"):
        frame[column] = frame[column].map(normalize_text)

    frame["text"] = (
        frame["subject"] + "\n" + frame["body"]
    ).str.strip()

    empty_removed = int(frame["text"].eq("").sum())

    frame = frame.loc[
        frame["text"].ne("")
    ].copy()

    content = frame["body"].where(
        frame["body"].ne(""),
        frame["subject"]
    )

    frame["content_sha256"] = content.map(fingerprint)
    frame["text_sha256"] = frame["text"].map(fingerprint)

    # 4. Duplikatumok kiszurese
    before_dedup = len(frame)

    frame = (
        frame
        .drop_duplicates("content_sha256")
        .drop_duplicates("text_sha256")
        .reset_index(drop=True)
    )

    duplicates_removed = before_dedup - len(frame)

    if frame.empty:
        raise ValueError(
            "Nem maradt tesztelheto pozitiv BEC-minta."
        )

    # 5. Ellenorzes az eredeti tanito- es tesztadatokkal
    if not MEMBERSHIP_PATH.is_file():
        raise FileNotFoundError(
            f"Hianyzik az eredeti adatfelosztas: {MEMBERSHIP_PATH}"
        )

    membership = pd.read_csv(
        MEMBERSHIP_PATH,
        dtype=str,
        keep_default_na=False
    )

    for column in ("content_sha256", "text_sha256"):
        if column not in membership.columns:
            raise ValueError(
                f"Hianyzo oszlop az adatfelosztasban: {column}"
            )

        overlap = (
            set(frame[column])
            & set(membership[column])
        )

        if overlap:
            raise ValueError(
                f"Adatatfedes talalhato: {column}, "
                f"{len(overlap)} rekord"
            )

    # 6. A mar betanitott modell betoltese
    saved = joblib.load(MODEL_PATH)
    model = saved["pipeline"]

    # 7. Osztalyozas ujratanitas nelkul
    predicted = pd.Series(
        model.predict(frame["text"]),
        index=frame.index
    ).astype(int)

    if not predicted.isin([0, 1]).all():
        raise ValueError(
            "A modell 0/1-tol eltero cimket adott vissza."
        )

    # 8. Felismeresi arany kiszamitasa
    detected = int(predicted.eq(1).sum())
    missed = int(predicted.eq(0).sum())

    recall = detected / len(frame)

    # 9. Eredmenyek osszeallitasa
    report = {
        "test_type": "synthetic_BEC_positive_only",
        "measured_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "data_sources": {
            p.name: sha256_file(p)
            for p in INPUTS
        },

        "model_sha256": sha256_file(MODEL_PATH),
        "raw_rows": original_rows,
        "human_ratings_raw": ratings,
        "excluded_nonpositive_rows": excluded,
        "empty_positive_rows_removed": empty_removed,
        "duplicate_positive_rows_removed": duplicates_removed,

        "tested_positive_BEC_emails": len(frame),
        "detected_as_phishing": detected,
        "missed_as_normal": missed,
        "bec_detection_rate_recall": recall,

        "note": (
            "Szintetikus BEC-mintakon mert felismeresi arany. "
            "Legitim kontrollhalmaz nelkul accuracy, precision "
            "es F1 nem szamithato. "
            "A teszt nem igazolja a vallalati kontextus megerteset."
        )
    }

    # 10. JSON eredmenyfajl mentese
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = REPORT_DIR / "bec_test.json"

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    # 11. Egyedi elorejelzesek mentese
    predictions = frame[
        [
            "source_file",
            "source_row",
            "content_sha256",
            "text_sha256"
        ]
    ].copy()

    predictions["predicted_label"] = predicted

    predictions.to_csv(
        REPORT_DIR / "bec_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 12. Eredmenyek megjelenitese
    print("\nHARMADIK TESZT: SZINTETIKUS BEC-MINTAK")

    print(f"Nyers rekordok: {original_rows}")
    print(f"Human ertekelesek: {ratings}")
    print(f"Kizart nem pozitiv sorok: {excluded}")

    print(
        f"Kiszurt ures / duplikalt sorok: "
        f"{empty_removed} / {duplicates_removed}"
    )

    print(f"Tesztelt pozitiv BEC-mintak: {len(frame)}")
    print(f"Felismert tamadasok (1): {detected}")
    print(f"Nem felismert tamadasok (0): {missed}")

    print(
        f"BEC-felismeresi arany (recall): {recall:.2%}"
    )

    print(f"Eredmenyek mentve: {output}")

    print(
        "Megjegyzes: legitim levelek nelkul "
        "nem szamithato accuracy, precision vagy F1."
    )


if __name__ == "__main__":
    main()