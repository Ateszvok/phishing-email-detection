"""Determinista adattisztítás. Ebben a lépésben semmit nem tanítunk a szövegekből."""

import hashlib
import html
import unicodedata
from pathlib import Path

import pandas as pd


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", html.unescape(str(value))).split())


def fingerprint(text):
    return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()


def load_dataset(path):
    frame = pd.read_csv(Path(path), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"subject", "body", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Hiányzó oszlopok: {sorted(required - set(frame.columns))}")
    if not frame["label"].isin(["0", "1"]).all():
        raise ValueError("A label oszlop csak 0 (normál) vagy 1 (adathalász) lehet.")
    frame["label"] = frame["label"].astype(int)
    frame["source_row"] = range(1, len(frame) + 1)
    for column in ("subject", "body"):
        frame[column] = frame[column].map(normalize_text)
    frame["text"] = (frame["subject"] + "\n" + frame["body"]).str.strip()
    stats = {"raw_rows": len(frame)}
    empty = frame["text"].eq("")
    stats["empty_rows_removed"] = int(empty.sum())
    frame = frame.loc[~empty].copy()

    # Azonos törzs eltérő tárggyal se kerülhessen két külön részhalmazba.
    content = frame["body"].where(frame["body"].ne(""), frame["subject"])
    frame["content_sha256"] = content.map(fingerprint)
    frame["text_sha256"] = frame["text"].map(fingerprint)
    conflict = pd.Series(False, index=frame.index)
    for key in ("content_sha256", "text_sha256"):
        conflict |= frame.groupby(key)["label"].transform("nunique").gt(1)
    stats["conflicting_label_rows_removed"] = int(conflict.sum())
    frame = frame.loc[~conflict].copy()
    before = len(frame)
    frame = frame.drop_duplicates("content_sha256").drop_duplicates("text_sha256")
    stats["duplicate_rows_removed"] = before - len(frame)
    frame = frame.reset_index(drop=True)
    stats["clean_rows"] = len(frame)
    stats["class_counts"] = {str(k): int(v) for k, v in frame["label"].value_counts().items()}
    if frame["label"].nunique() != 2 or frame["label"].value_counts().min() < 2:
        raise ValueError("A tisztítás után mindkét osztályból legalább 2 levél szükséges.")
    return frame, stats
