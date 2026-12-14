"""Unit tests for SonicLens Phase 2 CLAP module (mocked model / embeddings)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import src.clap as clap
from src.clap.encoder import CLAPEncoder
from src.clap.inference import (
    CLAPInferenceResult,
    CLAPPredictor,
    compute_cosine_similarities,
    evaluate_pilot_manifest,
    rank_prompts_and_categories,
)
from src.clap.model import (
    CHECKPOINT_REGISTRY,
    DEFAULT_CHECKPOINT,
    DEFAULT_LOCAL_CHECKPOINT_PATH,
    CLAPConfig,
    CLAPModelWrapper,
)
from src.clap.prompts import (
    DISASTER_CATEGORIES,
    NON_DISASTER_CATEGORY,
    PromptEntry,
    flatten_prompts,
    get_prompt_entries,
)


class MockCLAPBackend:
    """Deterministic in-memory mock implementing ``CLAPBackend``."""

    def __init__(self, embedding_dim: int = 8) -> None:
        self.embedding_dim = embedding_dim
        self.ckpt_calls: list[str | None] = []
        self.audio_calls: int = 0
        self.text_calls: int = 0

    def load_ckpt(self, ckpt: str | None = None, **kwargs) -> None:
        self.ckpt_calls.append(ckpt)

    def get_audio_embedding_from_data(self, x, use_tensor: bool = False) -> np.ndarray:
        self.audio_calls += 1
        batch = np.asarray(x, dtype=np.float32)
        n = batch.shape[0]
        # Deterministic embedding aligned with index 0 (Human Distress in our test setup)
        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def get_audio_embedding_from_filelist(
        self, x: list[str], use_tensor: bool = False
    ) -> np.ndarray:
        self.audio_calls += 1
        n = len(x)
        out = np.zeros((n, self.embedding_dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def get_text_embedding(self, x: list[str], use_tensor: bool = False) -> np.ndarray:
        self.text_calls += 1
        out = np.zeros((len(x), self.embedding_dim), dtype=np.float32)
        for i, text in enumerate(x):
            lower = text.lower()
            if "help" in lower or "scream" in lower or "rescue" in lower or "crying" in lower:
                out[i, 0] = 1.0
            elif "siren" in lower or "alarm" in lower:
                out[i, 1] = 1.0
            elif "explosion" in lower or "blast" in lower or "collaps" in lower or "debris" in lower:
                out[i, 2] = 1.0
            elif "flood" in lower or "water" in lower:
                out[i, 3] = 1.0
            elif "wind" in lower or "storm" in lower or "thunder" in lower or "rocks" in lower:
                out[i, 4] = 1.0
            else:
                out[i, 5] = 1.0
        return out


class TestCLAPPrompts(unittest.TestCase):
    def test_all_six_disaster_categories_loaded(self) -> None:
        entries = get_prompt_entries(include_non_disaster=False)
        cats = {e.category for e in entries}
        self.assertEqual(cats, set(DISASTER_CATEGORIES))
        self.assertTrue(all(e.is_disaster for e in entries))
        self.assertGreaterEqual(len(entries), 20)

    def test_include_non_disaster_prompts(self) -> None:
        entries = get_prompt_entries(include_non_disaster=True)
        cats = {e.category for e in entries}
        self.assertIn(NON_DISASTER_CATEGORY, cats)
        non_disaster = [e for e in entries if not e.is_disaster]
        self.assertEqual(len(non_disaster), 4)

    def test_category_filter_and_flatten_alignment(self) -> None:
        descs, cats = flatten_prompts(categories=["Human Distress", "Emergency Signals"])
        self.assertEqual(len(descs), len(cats))
        self.assertEqual(set(cats), {"Human Distress", "Emergency Signals"})

    def test_unknown_category_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_prompt_entries(categories=["Unknown Category"])


class TestCLAPModelWrapper(unittest.TestCase):
    def test_checkpoint_presets_cover_all_five_models(self) -> None:
        expected = {
            "630k-audioset-best.pt",
            "630k-audioset-fusion-best.pt",
            "630k-best.pt",
            "630k-fusion-best.pt",
            "music_speech_audioset_epoch_15_esc_89.98.pt",
        }
        self.assertEqual(set(CHECKPOINT_REGISTRY.keys()), expected)
        cfg = CLAPConfig.from_checkpoint_preset("630k-audioset-fusion-best.pt")
        self.assertTrue(cfg.enable_fusion)
        self.assertEqual(cfg.sample_rate, 48000)

    def test_unknown_checkpoint_preset_raises(self) -> None:
        with self.assertRaises(ValueError):
            CLAPConfig.from_checkpoint_preset("nonexistent.pt")

    def test_missing_laion_clap_raises_clear_import_error(self) -> None:
        wrapper = CLAPModelWrapper(config=CLAPConfig(checkpoint_path=None))
        with patch.dict("sys.modules", {"laion_clap": None}):
            with self.assertRaises(ImportError) as ctx:
                wrapper.load()
        self.assertIn("laion_clap", str(ctx.exception))

    def test_module_factory_lazy_load(self) -> None:
        mock_backend = MockCLAPBackend()
        wrapper = CLAPModelWrapper(
            config=CLAPConfig(checkpoint_path="dummy.pt"),
            module_factory=lambda **kwargs: mock_backend,
        )
        self.assertFalse(wrapper.is_loaded)
        wrapper.load()
        self.assertTrue(wrapper.is_loaded)
        self.assertEqual(mock_backend.ckpt_calls, ["dummy.pt"])

    def test_default_clap_config_uses_local_non_fusion_checkpoint(self) -> None:
        cfg = CLAPConfig()
        self.assertEqual(cfg.checkpoint_name, DEFAULT_CHECKPOINT)
        self.assertEqual(cfg.checkpoint_path, DEFAULT_LOCAL_CHECKPOINT_PATH)
        self.assertFalse(cfg.enable_fusion)

    def test_direct_fusion_and_other_presets_do_not_inherit_non_fusion_checkpoint(
        self,
    ) -> None:
        fusion_cfg = CLAPConfig(checkpoint_name="630k-audioset-fusion-best.pt")
        self.assertIsNone(fusion_cfg.checkpoint_path)

        other_cfg = CLAPConfig(checkpoint_name="630k-best.pt")
        self.assertIsNone(other_cfg.checkpoint_path)

    def test_default_preset_uses_local_non_fusion_checkpoint(self) -> None:
        cfg = CLAPConfig.from_checkpoint_preset()
        self.assertEqual(cfg.checkpoint_name, DEFAULT_CHECKPOINT)
        self.assertEqual(cfg.checkpoint_path, DEFAULT_LOCAL_CHECKPOINT_PATH)
        self.assertFalse(cfg.enable_fusion)

    def test_fusion_and_other_presets_do_not_inherit_non_fusion_checkpoint(self) -> None:
        fusion_cfg = CLAPConfig.from_checkpoint_preset("630k-audioset-fusion-best.pt")
        self.assertTrue(fusion_cfg.enable_fusion)
        self.assertIsNone(fusion_cfg.checkpoint_path)

        other_cfg = CLAPConfig.from_checkpoint_preset("630k-best.pt")
        self.assertFalse(other_cfg.enable_fusion)
        self.assertIsNone(other_cfg.checkpoint_path)

    def test_explicit_none_checkpoint_path_preserved(self) -> None:
        direct_cfg = CLAPConfig(checkpoint_path=None)
        self.assertIsNone(direct_cfg.checkpoint_path)

        preset_cfg = CLAPConfig.from_checkpoint_preset(
            DEFAULT_CHECKPOINT, checkpoint_path=None
        )
        self.assertIsNone(preset_cfg.checkpoint_path)

    def test_explicit_checkpoint_path_overrides_defaults(self) -> None:
        direct_cfg = CLAPConfig(checkpoint_path="custom/direct.pt")
        self.assertEqual(direct_cfg.checkpoint_path, "custom/direct.pt")

        preset_default_cfg = CLAPConfig.from_checkpoint_preset(
            DEFAULT_CHECKPOINT, checkpoint_path="custom/preset_default.pt"
        )
        self.assertEqual(preset_default_cfg.checkpoint_path, "custom/preset_default.pt")

        preset_fusion_cfg = CLAPConfig.from_checkpoint_preset(
            "630k-audioset-fusion-best.pt", checkpoint_path="custom/fusion.pt"
        )
        self.assertEqual(preset_fusion_cfg.checkpoint_path, "custom/fusion.pt")


class TestCLAPEncoder(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = MockCLAPBackend(embedding_dim=8)
        self.wrapper = CLAPModelWrapper(backend=self.backend)
        self.encoder = CLAPEncoder(model=self.wrapper)

    def test_encode_mono_48k_waveform_returns_unit_vector(self) -> None:
        waveform = np.sin(np.linspace(0.0, 10.0, 48000, dtype=np.float32))
        emb = self.encoder.encode_audio(waveform, sample_rate=48000)
        self.assertEqual(emb.shape, (8,))
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=5)

    def test_long_audio_uses_deterministic_center_crop(self) -> None:
        class CapturingBackend(MockCLAPBackend):
            def get_audio_embedding_from_data(self, x, use_tensor=False):
                self.last_audio = np.asarray(x).copy()
                return super().get_audio_embedding_from_data(x, use_tensor)

        backend = CapturingBackend()
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))

        waveform = np.arange(12 * 48000, dtype=np.float32)
        encoder.encode_audio(waveform, sample_rate=48000)

        expected = waveform[48000:528000]
        self.assertEqual(backend.last_audio.shape, (1, 480000))
        np.testing.assert_array_equal(backend.last_audio[0], expected)

    def test_encode_audio_batch_long_waveforms_use_deterministic_center_crop(
        self,
    ) -> None:
        class BatchCapturingBackend(MockCLAPBackend):
            def __init__(self) -> None:
                super().__init__()
                self.captured_batches: list[np.ndarray] = []

            def get_audio_embedding_from_data(self, x, use_tensor=False):
                self.captured_batches.append(np.asarray(x).copy())
                return super().get_audio_embedding_from_data(x, use_tensor)

        backend = BatchCapturingBackend()
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))

        w_12s = np.arange(12 * 48000, dtype=np.float32)
        w_15s = np.arange(15 * 48000, dtype=np.float32) + 1000.0
        batch_emb = encoder.encode_audio_batch([w_12s, w_15s], sample_rate=48000)

        self.assertEqual(batch_emb.shape, (2, 8))
        self.assertEqual(len(backend.captured_batches), 1)
        captured = backend.captured_batches[0]
        self.assertEqual(captured.shape, (2, 480000))
        np.testing.assert_array_equal(captured[0], w_12s[48000:528000])
        np.testing.assert_array_equal(captured[1], w_15s[120000:600000])

    def test_fusion_enabled_bypasses_ten_second_crop(self) -> None:
        class CapturingBackend(MockCLAPBackend):
            def get_audio_embedding_from_data(self, x, use_tensor=False):
                self.last_audio = np.asarray(x).copy()
                return super().get_audio_embedding_from_data(x, use_tensor)

        backend = CapturingBackend()
        fusion_cfg = CLAPConfig.from_checkpoint_preset(
            "630k-audioset-fusion-best.pt", checkpoint_path="dummy_fusion.pt"
        )
        encoder = CLAPEncoder(
            model=CLAPModelWrapper(config=fusion_cfg, backend=backend)
        )

        waveform = np.arange(12 * 48000, dtype=np.float32)
        encoder.encode_audio(waveform, sample_rate=48000)

        self.assertEqual(backend.last_audio.shape, (1, 12 * 48000))
        np.testing.assert_array_equal(backend.last_audio[0], waveform)

    def test_short_and_exact_ten_second_audio_unchanged(self) -> None:
        class CapturingBackend(MockCLAPBackend):
            def __init__(self) -> None:
                super().__init__()
                self.captured: list[np.ndarray] = []

            def get_audio_embedding_from_data(self, x, use_tensor=False):
                self.captured.append(np.asarray(x).copy())
                return super().get_audio_embedding_from_data(x, use_tensor)

        backend = CapturingBackend()
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))

        short_wave = np.arange(2 * 48000, dtype=np.float32)
        exact_10s_wave = np.arange(10 * 48000, dtype=np.float32)
        encoder.encode_audio(short_wave, sample_rate=48000)
        encoder.encode_audio(exact_10s_wave, sample_rate=48000)

        self.assertEqual(backend.captured[0].shape, (1, 2 * 48000))
        np.testing.assert_array_equal(backend.captured[0][0], short_wave)
        self.assertEqual(backend.captured[1].shape, (1, 10 * 48000))
        np.testing.assert_array_equal(backend.captured[1][0], exact_10s_wave)

    def test_rejects_wrong_sample_rate(self) -> None:
        waveform = np.zeros(16000, dtype=np.float32)
        with self.assertRaises(ValueError):
            self.encoder.encode_audio(waveform, sample_rate=16000)

    def test_rejects_multichannel_audio(self) -> None:
        stereo = np.zeros((2, 48000), dtype=np.float32)
        with self.assertRaises(ValueError):
            self.encoder.encode_audio(stereo, sample_rate=48000)

    def test_rejects_empty_or_nonfinite_waveform(self) -> None:
        with self.assertRaises(ValueError):
            self.encoder.encode_audio(np.array([], dtype=np.float32), sample_rate=48000)
        bad = np.array([0.0, np.nan, 0.1], dtype=np.float32)
        with self.assertRaises(ValueError):
            self.encoder.encode_audio(bad, sample_rate=48000)

    def test_encode_audio_batch_variable_length(self) -> None:
        w1 = np.ones(24000, dtype=np.float32)
        w2 = np.ones(48000, dtype=np.float32)
        batch_emb = self.encoder.encode_audio_batch([w1, w2], sample_rate=48000)
        self.assertEqual(batch_emb.shape, (2, 8))

    def test_encode_texts_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            self.encoder.encode_texts(["   "])


class TestCLAPInference(unittest.TestCase):
    def test_cosine_similarity_values(self) -> None:
        audio = np.array([2.0, 0.0, 0.0], dtype=np.float32)
        texts = np.array(
            [
                [3.0, 0.0, 0.0],   # identical direction -> +1.0
                [0.0, 5.0, 0.0],   # orthogonal -> 0.0
                [-1.0, 0.0, 0.0],  # opposite -> -1.0
            ],
            dtype=np.float32,
        )
        sims = compute_cosine_similarities(audio, texts)
        np.testing.assert_allclose(sims, [1.0, 0.0, -1.0], atol=1e-6)

    def test_category_ranking_max_vs_mean(self) -> None:
        prompts = [
            PromptEntry("Emergency Signals", "Siren wailing"),
            PromptEntry("Emergency Signals", "Distant alarm"),
            PromptEntry("Human Distress", "Person shouting for help"),
            PromptEntry("Human Distress", "People screaming in panic"),
        ]
        # Emergency Signals has max=0.90, mean=0.50
        # Human Distress has max=0.80, mean=0.75
        sims = np.array([0.90, 0.10, 0.80, 0.70], dtype=np.float32)

        cat_max, desc_max, score_max, alts_max, _ = rank_prompts_and_categories(
            sims, prompts, aggregation="max", top_k_alternatives=2
        )
        self.assertEqual(cat_max, "Emergency Signals")
        self.assertEqual(desc_max, "Siren wailing")
        self.assertAlmostEqual(score_max, 0.90, places=5)
        self.assertEqual(len(alts_max), 2)
        self.assertEqual(alts_max[0]["rank"], 1)
        self.assertEqual(alts_max[0]["category"], "Human Distress")

        cat_mean, desc_mean, score_mean, _, _ = rank_prompts_and_categories(
            sims, prompts, aggregation="mean", top_k_alternatives=2
        )
        self.assertEqual(cat_mean, "Human Distress")
        self.assertEqual(desc_mean, "Person shouting for help")
        self.assertAlmostEqual(score_mean, 0.75, places=5)

    def test_predictor_output_schema_and_dict(self) -> None:
        backend = MockCLAPBackend(embedding_dim=8)
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))
        predictor = CLAPPredictor(encoder=encoder, top_k_alternatives=4)

        waveform = np.sin(np.linspace(0.0, 4.0, 48000, dtype=np.float32))
        result = predictor.predict_from_waveform("clip_001", waveform, sample_rate=48000)

        self.assertIsInstance(result, CLAPInferenceResult)
        payload = result.to_dict()
        self.assertEqual(
            set(payload.keys()),
            {
                "clip_id",
                "predicted_category",
                "matched_description",
                "similarity_score",
                "ranked_alternatives",
            },
        )
        self.assertEqual(payload["clip_id"], "clip_001")
        self.assertEqual(payload["predicted_category"], "Human Distress")
        self.assertAlmostEqual(payload["similarity_score"], 1.0, places=5)
        self.assertEqual(len(payload["ranked_alternatives"]), 4)
        # Ensure text embeddings were cached on repeated call
        predictor.predict_from_waveform("clip_002", waveform, sample_rate=48000)
        self.assertEqual(backend.text_calls, 1)

    def test_evaluate_pilot_manifest_with_temp_files(self) -> None:
        import soundfile as sf

        backend = MockCLAPBackend(embedding_dim=8)
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))
        predictor = CLAPPredictor(encoder=encoder)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = root / "pilot_manifest.csv"
            audio_dir = root / "audio"
            audio_dir.mkdir()

            # Write one valid 48kHz mono WAV and leave second clip missing
            sf.write(audio_dir / "101.wav", np.zeros(4800, dtype=np.float32), 48000)

            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["clip_id", "primary_candidate_category"]
                )
                writer.writeheader()
                writer.writerow(
                    {"clip_id": "101", "primary_candidate_category": "Human Distress"}
                )
                writer.writerow(
                    {"clip_id": "102", "primary_candidate_category": "Emergency Signals"}
                )

            summary = evaluate_pilot_manifest(
                manifest_path=manifest_path,
                audio_dir=audio_dir,
                predictor=predictor,
            )
            self.assertEqual(summary["total_rows"], 2)
            self.assertEqual(summary["evaluated_count"], 1)
            self.assertEqual(summary["missing_count"], 1)
            self.assertEqual(summary["missing_clips"], ["102"])
            self.assertEqual(summary["coarse_category_matches"], 1)
            self.assertAlmostEqual(summary["coarse_category_match_rate"], 1.0, places=5)

    def test_public_exports_available(self) -> None:
        self.assertTrue(hasattr(clap, "CLAPPredictor"))
        self.assertTrue(hasattr(clap, "DEFAULT_CHECKPOINT"))
        self.assertTrue(hasattr(clap, "resolve_device"))
        self.assertTrue(hasattr(clap, "export_predictions_csv"))

    def test_resolve_device_and_cpu_fallback(self) -> None:
        self.assertEqual(clap.resolve_device("cpu"), "cpu")
        with self.assertRaises(ValueError):
            clap.resolve_device("tpu:0")

        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.device_count", return_value=2
        ):
            self.assertEqual(clap.resolve_device("auto"), "cuda:0")
            self.assertEqual(clap.resolve_device("cuda"), "cuda:0")
            self.assertEqual(clap.resolve_device("cuda:1"), "cuda:1")
            self.assertEqual(
                clap.resolve_device("cuda:5", allow_cpu_fallback=True), "cpu"
            )
            with self.assertRaises(RuntimeError):
                clap.resolve_device("cuda:5", allow_cpu_fallback=False)
            with self.assertRaises(ValueError):
                clap.resolve_device("cuda:abc")
            with self.assertRaises(ValueError):
                clap.resolve_device("cuda:-1")

        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(clap.resolve_device("auto"), "cpu")
            self.assertEqual(clap.resolve_device("cuda:0", allow_cpu_fallback=True), "cpu")
            with self.assertRaises(RuntimeError):
                clap.resolve_device("cuda:0", allow_cpu_fallback=False)

    def test_injected_backend_device_reporting(self) -> None:
        # Injected backend without .device attr and config.device="auto" -> "unknown"
        wrapper_unknown = CLAPModelWrapper(
            config=CLAPConfig(device="auto"),
            backend=MockCLAPBackend(),
        )
        self.assertEqual(wrapper_unknown.resolved_device, "unknown")

        # Injected backend exposing .device -> uses backend's device
        backend_cuda = MockCLAPBackend()
        backend_cuda.device = "cuda:0"  # type: ignore[attr-defined]
        wrapper_cuda = CLAPModelWrapper(
            config=CLAPConfig(device="auto"),
            backend=backend_cuda,
        )
        self.assertEqual(wrapper_cuda.resolved_device, "cuda:0")

    def test_missing_checkpoint_path_raises_file_not_found(self) -> None:
        cfg = CLAPConfig.from_checkpoint_preset(
            "630k-audioset-best.pt",
            checkpoint_path="models/clap/does_not_exist.pt",
            device="cpu",
        )
        wrapper = CLAPModelWrapper(config=cfg)
        with self.assertRaises(FileNotFoundError):
            wrapper.load()

    def test_eval_called_and_csv_metrics_exported(self) -> None:
        import json
        import soundfile as sf

        class EvalTrackingBackend(MockCLAPBackend):
            def __init__(self) -> None:
                super().__init__(embedding_dim=8)
                self.eval_called = False

            def eval(self) -> None:
                self.eval_called = True

        backend = EvalTrackingBackend()
        cfg = CLAPConfig.from_checkpoint_preset("630k-audioset-best.pt", device="cpu")
        wrapper = CLAPModelWrapper(config=cfg, module_factory=lambda **_: backend)
        wrapper.load()
        self.assertTrue(backend.eval_called)

        predictor = CLAPPredictor(encoder=CLAPEncoder(model=wrapper))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = root / "pilot_manifest.csv"
            audio_dir = root / "audio"
            audio_dir.mkdir()
            sf.write(audio_dir / "101.wav", np.zeros(4800, dtype=np.float32), 48000)
            sf.write(audio_dir / "102.wav", np.zeros(4800, dtype=np.float32), 48000)

            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["clip_id", "primary_candidate_category", "license", "uploader"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "clip_id": "101",
                        "primary_candidate_category": "Human Distress",
                        "license": "http://creativecommons.org/publicdomain/zero/1.0/",
                        "uploader": "user_a",
                    }
                )
                writer.writerow(
                    {
                        "clip_id": "102",
                        "primary_candidate_category": "Emergency Signals",
                        "license": "http://creativecommons.org/licenses/by/3.0/",
                        "uploader": "user_b",
                    }
                )

            out_csv = root / "preds.csv"
            out_json = root / "summary.json"
            summary = evaluate_pilot_manifest(
                manifest_path=manifest_path,
                audio_dir=audio_dir,
                predictor=predictor,
                output_csv=out_csv,
                output_summary_json=out_json,
            )
            self.assertAlmostEqual(summary["top_1_accuracy"], 0.5, places=5)
            self.assertAlmostEqual(summary["top_5_accuracy"], 1.0, places=5)
            self.assertEqual(len(summary["misclassified_samples"]), 1)
            self.assertEqual(summary["misclassified_samples"][0]["clip_id"], "102")
            self.assertIn("Human Distress", summary["per_category_accuracy"])
            self.assertIn("Emergency Signals", summary["confusion_matrix"])
            self.assertIn("Human Distress", summary["prediction_distribution"])
            self.assertTrue(out_csv.is_file())
            self.assertTrue(out_json.is_file())
            loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["evaluated_count"], 2)
            self.assertEqual(loaded_json["labeled_count"], 2)

    def test_evaluate_excludes_unlabeled_clips_from_accuracy(self) -> None:
        import soundfile as sf

        backend = MockCLAPBackend(embedding_dim=8)
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))
        predictor = CLAPPredictor(encoder=encoder)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = root / "mixed_manifest.csv"
            audio_dir = root / "audio"
            audio_dir.mkdir()

            # 1: valid target + audio present; 2: empty target + audio present; 3: valid target + missing audio
            sf.write(audio_dir / "201.wav", np.zeros(4800, dtype=np.float32), 48000)
            sf.write(audio_dir / "202.wav", np.zeros(4800, dtype=np.float32), 48000)

            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["clip_id", "primary_candidate_category"]
                )
                writer.writeheader()
                writer.writerow({"clip_id": "201", "primary_candidate_category": "Human Distress"})
                writer.writerow({"clip_id": "202", "primary_candidate_category": ""})
                writer.writerow({"clip_id": "203", "primary_candidate_category": "Emergency Signals"})

            summary = evaluate_pilot_manifest(
                manifest_path=manifest_path,
                audio_dir=audio_dir,
                predictor=predictor,
            )
            self.assertEqual(summary["total_rows"], 3)
            self.assertEqual(summary["evaluated_count"], 2)
            self.assertEqual(summary["labeled_count"], 1)
            self.assertEqual(summary["missing_count"], 1)
            self.assertEqual(summary["missing_clips"], ["203"])
            self.assertAlmostEqual(summary["top_1_accuracy"], 1.0, places=5)
            self.assertAlmostEqual(summary["top_5_accuracy"], 1.0, places=5)
            self.assertAlmostEqual(summary["coarse_category_match_rate"], 1.0, places=5)
            self.assertEqual(len(summary["predictions"]), 2)
            unlabeled_pred = next(
                p for p in summary["predictions"] if p["clip_id"] == "202"
            )
            self.assertEqual(unlabeled_pred["target_category"], "")
            self.assertFalse(unlabeled_pred["coarse_category_match"])
            self.assertGreaterEqual(unlabeled_pred["inference_time_sec"], 0.0)

            expected_avg = sum(
                p["inference_time_sec"] for p in summary["predictions"]
            ) / 2.0
            self.assertAlmostEqual(
                summary["avg_inference_time_sec"], expected_avg, places=5
            )
            self.assertEqual(sum(summary["prediction_distribution"].values()), 2)

    def test_evaluate_configurable_recall_at_k_and_edge_cases(self) -> None:
        import json
        import soundfile as sf

        backend = MockCLAPBackend(embedding_dim=8)
        encoder = CLAPEncoder(model=CLAPModelWrapper(backend=backend))

        # Build deterministic prompts & text embeddings so category ranks are
        # strictly ordered on np.zeros (audio embedding [1, 0, 0, ...]):
        # Rank 1: Human Distress (sim=1.0)
        # Rank 2: Emergency Signals (sim=0.8)
        # Rank 3: Weather Events (sim=0.5)
        # Rank 4: Water-related Events (sim=0.2)
        # Rank 5: Rescue and Machinery (sim=0.0)
        # Rank 6: Explosions and Impacts (sim=-0.5)
        ordered_specs = [
            ("Human Distress", [1.0, 0.0]),
            ("Emergency Signals", [0.8, 0.6]),
            ("Weather Events", [0.5, 0.8660254]),
            ("Water-related Events", [0.2, 0.9797959]),
            ("Rescue and Machinery", [0.0, 1.0]),
            ("Explosions and Impacts", [-0.5, 0.8660254]),
        ]
        prompts = [
            PromptEntry(category=cat, description=f"prompt {cat}", is_disaster=True)
            for cat, _ in ordered_specs
        ]
        text_embs = np.zeros((len(ordered_specs), 8), dtype=np.float32)
        for idx, (_, (x0, x1)) in enumerate(ordered_specs):
            text_embs[idx, 0] = x0
            text_embs[idx, 1] = x1

        predictor = CLAPPredictor(
            encoder=encoder, prompts=prompts, text_embeddings=text_embs
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audio_dir = root / "audio"
            audio_dir.mkdir()
            for cid in ("301", "302", "303", "304"):
                sf.write(audio_dir / f"{cid}.wav", np.zeros(4800, dtype=np.float32), 48000)

            manifest_path = root / "recall_manifest.csv"
            with manifest_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["clip_id", "primary_candidate_category"]
                )
                writer.writeheader()
                # Rank 1 hit, Rank 2 hit, Rank 4 hit (missed at K=1,2,3), Rank 6 hit (missed at K=1..5)
                writer.writerow({"clip_id": "301", "primary_candidate_category": "Human Distress"})
                writer.writerow({"clip_id": "302", "primary_candidate_category": "Emergency Signals"})
                writer.writerow({"clip_id": "303", "primary_candidate_category": "Water-related Events"})
                writer.writerow({"clip_id": "304", "primary_candidate_category": "Explosions and Impacts"})

            out_json = root / "recall_summary.json"
            summary = evaluate_pilot_manifest(
                manifest_path=manifest_path,
                audio_dir=audio_dir,
                predictor=predictor,
                recall_ks=(5, 1, 2, 10, 2),
                output_summary_json=out_json,
            )
            self.assertEqual(summary["recall_ks"], [1, 2, 5, 10])
            self.assertAlmostEqual(summary["recall_at_k"]["R@1"], 0.25, places=5)
            self.assertAlmostEqual(summary["recall_at_k"]["R@2"], 0.50, places=5)
            self.assertAlmostEqual(summary["recall_at_k"]["R@5"], 0.75, places=5)
            self.assertAlmostEqual(summary["recall_at_k"]["R@10"], 1.00, places=5)
            self.assertAlmostEqual(summary["top_1_accuracy"], 0.25, places=5)
            self.assertAlmostEqual(summary["top_5_accuracy"], 0.75, places=5)
            self.assertIn("Human Distress", summary["per_category_accuracy"])

            persisted = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(persisted["recall_ks"], [1, 2, 5, 10])
            self.assertEqual(persisted["recall_at_k"], summary["recall_at_k"])

            # Edge case: zero labeled clips returns 0.0 for all Recall@K without error.
            unlabeled_manifest = root / "unlabeled.csv"
            with unlabeled_manifest.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["clip_id", "primary_candidate_category"]
                )
                writer.writeheader()
                writer.writerow({"clip_id": "301", "primary_candidate_category": ""})

            zero_summary = evaluate_pilot_manifest(
                manifest_path=unlabeled_manifest,
                audio_dir=audio_dir,
                predictor=predictor,
                recall_ks=(1, 3),
            )
            self.assertEqual(zero_summary["labeled_count"], 0)
            self.assertEqual(zero_summary["recall_at_k"], {"R@1": 0.0, "R@3": 0.0})

            # Edge case: invalid recall_ks rejected cleanly.
            for bad_ks in ((), (0,), (-1, 3), (True,)):
                with self.assertRaises(ValueError):
                    evaluate_pilot_manifest(
                        manifest_path=manifest_path,
                        audio_dir=audio_dir,
                        predictor=predictor,
                        recall_ks=bad_ks,
                    )


if __name__ == "__main__":
    unittest.main()
