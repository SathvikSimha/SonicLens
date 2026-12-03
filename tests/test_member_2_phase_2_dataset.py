"""Verification tests for SonicLens Member 2 Phase 2 Dataset Preparation."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from scripts.prepare_clap_dataset import (
    DIRECT_FSD50K_LABELS,
    PROXY_FSD50K_LABELS,
    classify_label_match_type,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SELECTION_DIR = REPO_ROOT / "outputs" / "fsd50k_selection"
FSD50K_META_DIR = REPO_ROOT / "data" / "metadata" / "fsd50k"
PILOT_AUDIO_DIR = REPO_ROOT / "data" / "raw" / "fsd50k_pilot"
MAPPING_PATH = REPO_ROOT / "scripts" / "fsd50k_label_mapping.json"

SIX_CATEGORIES = {
    "Human Distress",
    "Emergency Signals",
    "Explosions and Impacts",
    "Water-related Events",
    "Weather Events",
    "Rescue and Machinery",
}

ALLOWED_PILOT_LICENCES = {
    "http://creativecommons.org/publicdomain/zero/1.0/",
    "http://creativecommons.org/licenses/by/3.0/",
    "http://creativecommons.org/licenses/by-nc/3.0/",
}


class TestMember2Phase2Dataset(unittest.TestCase):
    def test_dev_eval_manifest_integrity_and_split_separation(self) -> None:
        dev_path = SELECTION_DIR / "dev_candidates.csv"
        eval_path = SELECTION_DIR / "eval_candidates.csv"
        self.assertTrue(dev_path.is_file())
        self.assertTrue(eval_path.is_file())

        with dev_path.open("r", encoding="utf-8", newline="") as f:
            dev_rows = list(csv.DictReader(f))
        with eval_path.open("r", encoding="utf-8", newline="") as f:
            eval_rows = list(csv.DictReader(f))

        dev_ids = [r["clip_id"] for r in dev_rows]
        eval_ids = [r["clip_id"] for r in eval_rows]

        # No duplicates within splits
        self.assertEqual(len(dev_ids), len(set(dev_ids)))
        self.assertEqual(len(eval_ids), len(set(eval_ids)))
        # Strict dev/eval separation
        self.assertEqual(len(set(dev_ids) & set(eval_ids)), 0)
        # Official dev split values preserved
        self.assertTrue({r["official_split"] for r in dev_rows}.issubset({"train", "val"}))
        self.assertEqual({r["official_split"] for r in eval_rows}, {"eval"})

    def test_category_mapping_validity_and_direct_vs_proxy_coverage(self) -> None:
        vocab_path = FSD50K_META_DIR / "ground_truth" / "vocabulary.csv"
        with vocab_path.open("r", encoding="utf-8", newline="") as f:
            vocab_labels = {row[1].strip() for row in csv.reader(f)}

        mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        cats = mapping["categories"]
        self.assertEqual(set(cats.keys()), SIX_CATEGORIES)

        all_mapped = set()
        for cat, labels in cats.items():
            self.assertGreater(len(labels), 0, f"Empty mapping for {cat}")
            for lbl in labels:
                self.assertIn(lbl, vocab_labels)
                all_mapped.add(lbl)

        # Broad labels intentionally excluded
        for broad in ("Water", "Human_voice", "Liquid", "Speech", "Vehicle"):
            self.assertNotIn(broad, all_mapped)

        # Direct vs proxy classification covers 100% of mapped labels cleanly
        self.assertEqual(DIRECT_FSD50K_LABELS & PROXY_FSD50K_LABELS, set())
        self.assertEqual(all_mapped, DIRECT_FSD50K_LABELS | PROXY_FSD50K_LABELS)
        self.assertEqual(classify_label_match_type(["Siren"]), "direct")
        self.assertEqual(classify_label_match_type(["Tools"]), "proxy")
        self.assertEqual(classify_label_match_type(["Siren", "Tools"]), "mixed")

    def test_text_descriptions_completeness(self) -> None:
        desc_csv = SELECTION_DIR / "clap_text_descriptions.csv"
        desc_json = SELECTION_DIR / "clap_text_descriptions.json"
        self.assertTrue(desc_csv.is_file())
        self.assertTrue(desc_json.is_file())

        with desc_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        desc_ids = [r["description_id"] for r in rows]
        self.assertEqual(len(desc_ids), len(set(desc_ids)))
        self.assertTrue(all(r["description"].strip() for r in rows))

        disaster_cats = {
            r["sonic_lens_category"] for r in rows if r["is_disaster"] == "True"
        }
        self.assertEqual(disaster_cats, SIX_CATEGORIES)

    def test_pilot_audio_label_description_associations(self) -> None:
        assoc_csv = SELECTION_DIR / "pilot_audio_label_description.csv"
        desc_csv = SELECTION_DIR / "clap_text_descriptions.csv"
        self.assertTrue(assoc_csv.is_file())

        with desc_csv.open("r", encoding="utf-8", newline="") as f:
            valid_desc_ids = {r["description_id"] for r in csv.DictReader(f)}

        with assoc_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 60)
        clip_ids = [r["clip_id"] for r in rows]
        self.assertEqual(len(clip_ids), len(set(clip_ids)))

        for r in rows:
            self.assertEqual(r["dataset_split"], "dev")
            self.assertEqual(r["official_split"], "train")
            self.assertIn(r["primary_candidate_category"], SIX_CATEGORIES)
            self.assertIn(r["license"], ALLOWED_PILOT_LICENCES)
            self.assertTrue(r["uploader"].strip())
            self.assertTrue(r["original_labels"].strip())
            self.assertIn(r["label_match_type"], {"direct", "proxy", "mixed"})

            audio_file = REPO_ROOT / r["audio_path"]
            self.assertEqual(r["audio_exists"], "True")
            self.assertTrue(audio_file.is_file(), f"Missing pilot audio: {audio_file}")
            self.assertGreater(audio_file.stat().st_size, 0)

            row_desc_ids = [d for d in r["description_ids"].split(";") if d]
            self.assertGreater(len(row_desc_ids), 0)
            self.assertTrue(set(row_desc_ids).issubset(valid_desc_ids))


if __name__ == "__main__":
    unittest.main()
