"""Unit and integration tests for the SonicLens Phase 2 audio processing pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_processing import (
    AudioProcessingPipeline,
    PipelineConfig,
    create_mono_derivative,
    extract_log_mel_spectrogram,
    extract_multichannel_log_mel,
    extract_multichannel_stft,
    extract_stft,
    inspect_audio_metadata,
    load_audio,
    resample_audio,
    segment_audio,
)


def _write_synthetic_wav(
    path: Path,
    sample_rate: int,
    duration_sec: float,
    channels: int,
    base_freq: float = 440.0,
) -> np.ndarray:
    """Create a deterministic synthetic WAV file and return its (channels, samples) array."""
    num_samples = int(round(sample_rate * duration_sec))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    signals = []
    for ch in range(channels):
        freq = base_freq * (ch + 1)
        amp = 0.25 / (ch + 1)
        signals.append(amp * np.sin(2.0 * np.pi * freq * t))
    audio = np.stack(signals, axis=0).astype(np.float32)
    sf.write(str(path), audio.T, sample_rate, subtype="FLOAT")
    return audio


class TestLoader(unittest.TestCase):
    """Tests for audio loading and metadata inspection."""

    def test_load_mono_stereo_and_four_channel_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            specs = [
                ("mono.wav", 16000, 1.0, 1),
                ("stereo.wav", 44100, 1.5, 2),
                ("quad.wav", 48000, 1.25, 4),
            ]
            for filename, sr, dur, ch in specs:
                wav_path = root / filename
                expected = _write_synthetic_wav(wav_path, sr, dur, ch)

                meta = inspect_audio_metadata(wav_path)
                self.assertEqual(meta.sample_rate, sr)
                self.assertEqual(meta.channels, ch)
                self.assertEqual(meta.num_samples, expected.shape[1])
                self.assertAlmostEqual(meta.duration, dur, places=4)

                loaded = load_audio(wav_path)
                self.assertEqual(loaded.audio.shape, (ch, expected.shape[1]))
                self.assertEqual(loaded.audio.dtype, np.float32)
                self.assertEqual(loaded.sample_rate, sr)
                self.assertEqual(loaded.channels, ch)
                np.testing.assert_allclose(loaded.audio, expected, atol=1e-5)

    def test_load_missing_or_corrupt_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                load_audio(root / "does_not_exist.wav")
            with self.assertRaises(FileNotFoundError):
                inspect_audio_metadata(root / "does_not_exist.wav")

            bad_file = root / "corrupt.wav"
            bad_file.write_text("not audio data", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_audio(bad_file)


class TestTransforms(unittest.TestCase):
    """Tests for resampling, mono derivative, STFT, and log-Mel extraction."""

    def test_resample_preserves_channels_and_does_not_mutate_original(self) -> None:
        orig_sr = 16000
        target_sr = 48000
        t = np.arange(orig_sr, dtype=np.float32) / float(orig_sr)
        audio = np.stack([np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 330 * t)], axis=0)
        original_copy = audio.copy()

        res = resample_audio(audio, orig_sr=orig_sr, target_sr=target_sr)

        np.testing.assert_array_equal(audio, original_copy)
        self.assertEqual(res.channels, 2)
        self.assertEqual(res.sample_rate, target_sr)
        self.assertEqual(res.original_sample_rate, orig_sr)
        self.assertEqual(res.audio.shape[0], 2)
        self.assertEqual(res.num_samples, target_sr)
        self.assertAlmostEqual(res.duration, 1.0, places=3)

    def test_resample_same_sr_returns_independent_copy(self) -> None:
        audio = np.ones((2, 1000), dtype=np.float32)
        res = resample_audio(audio, orig_sr=48000, target_sr=48000)
        self.assertIsNot(res.audio, audio)
        res.audio[0, 0] = 99.0
        self.assertEqual(audio[0, 0], 1.0)

    def test_create_mono_derivative_keeps_multichannel_intact(self) -> None:
        ch0 = np.ones((1, 100), dtype=np.float32) * 2.0
        ch1 = np.ones((1, 100), dtype=np.float32) * 4.0
        stereo = np.concatenate([ch0, ch1], axis=0)
        stereo_before = stereo.copy()

        mono_mean = create_mono_derivative(stereo, mode="mean")
        mono_ch0 = create_mono_derivative(stereo, mode="channel_0")

        np.testing.assert_array_equal(stereo, stereo_before)
        self.assertEqual(mono_mean.shape, (1, 100))
        self.assertEqual(mono_ch0.shape, (1, 100))
        np.testing.assert_allclose(mono_mean, 3.0)
        np.testing.assert_allclose(mono_ch0, 2.0)

        with self.assertRaises(ValueError):
            create_mono_derivative(stereo, mode="invalid_mode")

    def test_stft_and_log_mel_shapes_and_validation(self) -> None:
        sr = 48000
        audio = np.random.default_rng(42).normal(0, 0.1, size=(4, sr)).astype(np.float32)

        stft = extract_stft(audio, channel=2, n_fft=1024, hop_length=256)
        self.assertEqual(stft.shape[0], 1 + 1024 // 2)
        self.assertGreater(stft.shape[1], 0)
        self.assertTrue(np.all(stft >= 0.0))

        mc_stft = extract_multichannel_stft(audio, n_fft=1024, hop_length=256)
        self.assertEqual(mc_stft.shape, (4, 1 + 1024 // 2, stft.shape[1]))

        mel = extract_log_mel_spectrogram(
            audio, sample_rate=sr, channel=1, n_mels=64, n_fft=1024, hop_length=256
        )
        self.assertEqual(mel.shape, (64, stft.shape[1]))
        self.assertLessEqual(float(np.max(mel)), 1e-5)

        mc_mel = extract_multichannel_log_mel(
            audio, sample_rate=sr, n_mels=64, n_fft=1024, hop_length=256
        )
        self.assertEqual(mc_mel.shape, (4, 64, stft.shape[1]))

        with self.assertRaises(ValueError):
            extract_stft(audio, channel=4)
        with self.assertRaises(ValueError):
            extract_log_mel_spectrogram(audio, sample_rate=0)
        with self.assertRaises(ValueError):
            extract_log_mel_spectrogram(np.zeros((0, 100), dtype=np.float32), sample_rate=sr)


class TestSegmentation(unittest.TestCase):
    """Tests for configurable audio segmentation and edge cases."""

    def test_segmentation_overlap_and_pad_last(self) -> None:
        sr = 1000
        # 2.5 seconds = 2500 samples; segment=1.0s (1000), overlap=0.5s (500), step=500
        # Starts: 0, 500, 1000, 1500, 2000 (end=2500 -> incomplete 500 samples)
        audio = np.ones((4, 2500), dtype=np.float32)

        padded = segment_audio(audio, sr, segment_duration=1.0, overlap=0.5, pad_last=True)
        self.assertEqual(len(padded), 4)
        # Wait: 0..1000, 500..1500, 1000..2000, 1500..2500 -> 1500..2500 is exact 1000!
        self.assertTrue(all(seg.is_complete for seg in padded))
        self.assertFalse(any(seg.is_padded for seg in padded))

        # Now 2.6 seconds = 2600 samples -> last segment 2000..2600 (600 samples, padded to 1000)
        audio_short_tail = np.ones((4, 2600), dtype=np.float32)
        segs_padded = segment_audio(
            audio_short_tail, sr, segment_duration=1.0, overlap=0.5, pad_last=True
        )
        self.assertEqual(len(segs_padded), 5)
        self.assertEqual(segs_padded[-1].audio.shape, (4, 1000))
        self.assertEqual(segs_padded[-1].actual_samples, 600)
        self.assertFalse(segs_padded[-1].is_complete)
        self.assertTrue(segs_padded[-1].is_padded)
        self.assertAlmostEqual(segs_padded[-1].start_time, 2.0)
        self.assertAlmostEqual(segs_padded[-1].end_time, 2.6)
        self.assertTrue(np.all(segs_padded[-1].audio[:, 600:] == 0.0))

        segs_unpadded = segment_audio(
            audio_short_tail, sr, segment_duration=1.0, overlap=0.5, pad_last=False
        )
        self.assertEqual(len(segs_unpadded), 5)
        self.assertEqual(segs_unpadded[-1].audio.shape, (4, 600))
        self.assertFalse(segs_unpadded[-1].is_complete)
        self.assertFalse(segs_unpadded[-1].is_padded)

    def test_shorter_than_segment_duration(self) -> None:
        sr = 1000
        audio = np.ones((2, 400), dtype=np.float32)
        segs = segment_audio(audio, sr, segment_duration=1.0, overlap=0.0, pad_last=True)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].audio.shape, (2, 1000))
        self.assertEqual(segs[0].actual_samples, 400)
        self.assertFalse(segs[0].is_complete)
        self.assertTrue(segs[0].is_padded)

    def test_invalid_segmentation_params_raise(self) -> None:
        audio = np.ones((1, 1000), dtype=np.float32)
        with self.assertRaises(ValueError):
            segment_audio(audio, 1000, segment_duration=0.0)
        with self.assertRaises(ValueError):
            segment_audio(audio, 1000, segment_duration=1.0, overlap=-0.1)
        with self.assertRaises(ValueError):
            segment_audio(audio, 1000, segment_duration=1.0, overlap=1.0)
        with self.assertRaises(ValueError):
            segment_audio(audio, 0, segment_duration=1.0)


class TestAudioProcessingPipeline(unittest.TestCase):
    """Integration tests for single-file and batch pipeline execution."""

    def test_config_roundtrip_and_validation(self) -> None:
        cfg_dict = {
            "target_sr": 48000,
            "segment_duration": 1.0,
            "overlap": 0.25,
            "pad_last": True,
            "n_fft": 1024,
            "hop_length": 256,
            "n_mels": 64,
            "generate_clap_mono": True,
            "clap_target_sr": 48000,
        }
        cfg = PipelineConfig.from_dict(cfg_dict)
        self.assertEqual(cfg.to_dict()["n_mels"], 64)

        with self.assertRaises(ValueError):
            PipelineConfig(target_sr=-1)
        with self.assertRaises(ValueError):
            PipelineConfig(segment_duration=1.0, overlap=1.5)

    def test_single_file_multichannel_and_clap_mono_derivative(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "quad_44k.wav"
            _write_synthetic_wav(wav_path, sample_rate=44100, duration_sec=2.3, channels=4)

            pipeline = AudioProcessingPipeline(
                PipelineConfig(
                    target_sr=48000,
                    segment_duration=1.0,
                    overlap=0.5,
                    n_fft=1024,
                    hop_length=256,
                    n_mels=64,
                    extract_all_channels=True,
                    generate_clap_mono=True,
                    clap_target_sr=16000,
                )
            )
            result = pipeline.process_file(wav_path)

            # Multichannel SELD stream preserved at 48 kHz with all 4 channels
            self.assertEqual(result.resampled_sample_rate, 48000)
            self.assertEqual(result.multichannel_audio.shape[0], 4)

            # Separate CLAP mono derivative generated at 16 kHz
            self.assertIsNotNone(result.clap_mono_audio)
            assert result.clap_mono_audio is not None
            self.assertEqual(result.clap_mono_audio.shape[0], 1)
            self.assertEqual(result.clap_sample_rate, 16000)

            # Segments carry both multichannel features and separate CLAP mono features
            self.assertGreater(len(result.segments), 0)
            first = result.segments[0]
            self.assertEqual(first.segment.audio.shape, (4, 48000))
            assert first.stft is not None
            assert first.log_mel is not None
            assert first.clap_mono_audio is not None
            assert first.clap_mono_log_mel is not None
            self.assertEqual(first.stft.shape[0], 4)
            self.assertEqual(first.log_mel.shape[:2], (4, 64))
            self.assertEqual(first.clap_mono_audio.shape, (1, 16000))
            self.assertEqual(first.clap_mono_log_mel.shape[0], 64)

            summary = result.summary()
            self.assertEqual(summary["recording_id"], "quad_44k")
            self.assertEqual(summary["multichannel_shape"][0], 4)
            self.assertEqual(summary["clap_mono_shape"][0], 1)

    def test_batch_directory_and_manifest_processing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wav1 = root / "clip_1.wav"
            wav2 = root / "clip_2.wav"
            bad_wav = root / "broken.wav"

            _write_synthetic_wav(wav1, sample_rate=16000, duration_sec=1.0, channels=1)
            _write_synthetic_wav(wav2, sample_rate=44100, duration_sec=1.5, channels=2)
            bad_wav.write_bytes(b"corrupt")

            pipeline = AudioProcessingPipeline(
                {
                    "target_sr": 48000,
                    "segment_duration": 1.0,
                    "overlap": 0.0,
                    "n_fft": 1024,
                    "hop_length": 256,
                    "n_mels": 64,
                    "generate_clap_mono": False,
                }
            )

            batch = pipeline.process_directory(root, fail_fast=False)
            self.assertEqual(batch.total_files, 3)
            self.assertEqual(batch.succeeded, 2)
            self.assertEqual(batch.failed, 1)
            self.assertEqual(batch.errors[0].file_path, str(bad_wav))
            self.assertIsNone(batch.results[0].clap_mono_audio)

            with self.assertRaises(RuntimeError):
                pipeline.process_directory(root, fail_fast=True)

            # Test CSV manifest (e.g., FSD50K pilot manifest style)
            csv_manifest = root / "pilot_manifest.csv"
            with csv_manifest.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["file_path", "label"])
                writer.writeheader()
                writer.writerow({"file_path": "clip_1.wav", "label": "siren"})
                writer.writerow({"file_path": "clip_2.wav", "label": "alarm"})

            csv_batch = pipeline.process_manifest(csv_manifest)
            self.assertEqual(csv_batch.succeeded, 2)
            self.assertEqual(csv_batch.failed, 0)

            # Test JSON manifest
            json_manifest = root / "pilot_manifest.json"
            json_manifest.write_text(
                json.dumps([{"file_path": "clip_1.wav"}, {"file_path": "clip_2.wav"}]),
                encoding="utf-8",
            )
            json_batch = pipeline.process_manifest(json_manifest)
            self.assertEqual(json_batch.succeeded, 2)
            self.assertEqual(json_batch.failed, 0)

            # Test FSD50K clip_id manifest style
            clip_id_manifest = root / "clip_id_manifest.csv"
            with clip_id_manifest.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["clip_id", "primary_candidate_category"])
                writer.writeheader()
                writer.writerow({"clip_id": "clip_1", "primary_candidate_category": "Emergency Signals"})
                writer.writerow({"clip_id": "clip_2", "primary_candidate_category": "Human Distress"})

            clip_batch = pipeline.process_manifest(clip_id_manifest, base_dir=root)
            self.assertEqual(clip_batch.succeeded, 2)
            self.assertEqual(clip_batch.failed, 0)
            self.assertEqual(clip_batch.results[0].recording_id, "clip_1")
            self.assertEqual(clip_batch.results[1].recording_id, "clip_2")


if __name__ == "__main__":
    unittest.main()
