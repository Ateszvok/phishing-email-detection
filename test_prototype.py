"""Működési próbák. A kitalált tesztminták nem kutatási mérési adatok."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dataset import load_dataset
from features import assess_risk, extract_features, validate_risk_config
from predict import analyze_email
from train import build_model, evaluate, split_data

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "risk_config.json").read_text(encoding="utf-8"))


class PrototypeTests(unittest.TestCase):
    def make_frame(self, rows):
        scratch = ROOT / ".cache" / "tests"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory) / "emails.csv"
            pd.DataFrame(rows, columns=["subject", "body", "label"]).to_csv(path, index=False)
            return load_dataset(path)

    def test_conflicting_labels_and_duplicate_bodies_are_removed(self):
        rows = [
            ("one", "same body", 0), ("other subject", "same body", 0),
            ("conflict a", "conflicting body", 0), ("conflict b", "conflicting body", 1),
            ("", "", 0), ("meeting", "project meeting", 0),
            ("warning", "verify password", 1), ("urgent", "account suspended", 1),
        ]
        frame, stats = self.make_frame(rows)
        self.assertEqual(len(frame), 4)
        self.assertEqual(stats["empty_rows_removed"], 1)
        self.assertEqual(stats["conflicting_label_rows_removed"], 2)
        self.assertEqual(stats["duplicate_rows_removed"], 1)

    def test_invalid_label_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            self.make_frame([("test", "test body", "spam")])

    def test_reproducible_split_has_no_shared_content(self):
        frame, _ = self.make_frame([(f"subject {i}", f"unique email content {i}", i % 2) for i in range(20)])
        train_a, test_a = split_data(frame)
        train_b, test_b = split_data(frame)
        self.assertEqual(train_a["source_row"].tolist(), train_b["source_row"].tolist())
        self.assertEqual(test_a["source_row"].tolist(), test_b["source_row"].tolist())
        self.assertTrue(set(train_a["content_sha256"]).isdisjoint(test_a["content_sha256"]))

    def test_test_only_word_is_not_learned(self):
        model = build_model()
        model.fit(["meeting schedule project", "urgent verify password"], [0, 1])
        before = model["tfidf"].idf_.copy()
        model.predict(["unseentesttoken password"])
        self.assertNotIn("unseentesttoken", model["tfidf"].vocabulary_)
        self.assertTrue((before == model["tfidf"].idf_).all())

    def test_metrics_use_phishing_as_positive_and_correct_matrix_axes(self):
        measured = evaluate([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0, 1])
        self.assertEqual(measured["confusion_matrix"], [[2, 1], [3, 1]])
        self.assertAlmostEqual(measured["accuracy"], 3 / 7)
        self.assertAlmostEqual(measured["precision"], 0.5)
        self.assertAlmostEqual(measured["recall"], 0.25)
        self.assertAlmostEqual(measured["f1"], 1 / 3)

    def test_missing_attachments_are_unknown_not_absent(self):
        missing = extract_features({"subject": "Meeting", "body": "Project notes"})
        absent = extract_features({"subject": "Meeting", "body": "Project notes", "attachments": []})
        self.assertIsNone(missing["dangerous_attachment_extension"])
        self.assertFalse(absent["dangerous_attachment_extension"])
        self.assertIn("mellékletek", assess_risk(missing, 0, CONFIG)["unknown_checks"])
        self.assertNotIn("mellékletek", assess_risk(absent, 0, CONFIG)["unknown_checks"])

    def test_url_sender_attachment_and_hungarian_urgency_features(self):
        features = extract_features({
            "sender": "IT <it@company.example>", "reply_to": "other@elsewhere.example",
            "subject": "SÜRGŐS: azonnal", "body": "Jelszó: http://192.0.2.25/login",
            "attachments": ["invoice.pdf.exe"],
        })
        for key in ("reply_to_domain_mismatch", "url_ip_host", "url_http", "urgency", "credential_request", "dangerous_attachment_extension"):
            self.assertTrue(features[key], key)
        self.assertEqual(assess_risk(features, 1, CONFIG)["category"], "magas")
        self.assertLessEqual(assess_risk(features, 1, CONFIG)["score"], 100)

    def test_mixed_source_url_metadata_is_ignored(self):
        plain = {"subject": "Meeting", "body": "Project notes"}
        self.assertEqual(extract_features(plain), extract_features({**plain, "urls": "1"}))
        self.assertFalse(extract_features({**plain, "body": "www.company.example"})["url_http"])

    def test_invalid_config_and_invalid_json_fields_fail_clearly(self):
        bad = {**CONFIG, "thresholds": {"medium": 60, "high": 30}}
        with self.assertRaises(ValueError):
            validate_risk_config(bad)
        with self.assertRaises(ValueError):
            analyze_email({"subject": "x", "body": 123}, {})
        with self.assertRaises(ValueError):
            extract_features({"attachments": "invoice.exe"})


if __name__ == "__main__":
    unittest.main()
