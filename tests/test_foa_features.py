"""Unit tests for STARSS23 FOA log-Mel and Intensity Vector feature extraction."""

from __future__ import annotations

import unittest

import numpy as np

from src.audio_processing.foa_features import (
    FOA_CHANNEL_ORDER,
    OUTPUT_CHANNEL_NAMES,
    FOAConfig,
    compute_foa_intensity_vectors,
    extract_foa_features,
)


def _make_directional_foa(
    duration_sec: float = 1.0,
    sr: int = 24000,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    freq_hz: float = 1000.0,
) -> np.ndarray:
    """Synthesize a clean 4-channel FOA plane wave in (W, Y, Z, X) ACN/SN3D order."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.5 * np.sin(2.0 * np.pi * freq_hz * t)

    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    w = sig
    x = sig * np.cos(el) * np.cos(az)
    y = sig * np.cos(el) * np.sin(az)
    z = sig * np.sin(el)
    return np.stack([w, y, z, x], axis=0).astype(np.float32)


class TestFOAFeatures(unittest.TestCase):
    def test_output_shape_dtype_finite_and_immutability(self) -> None:
        audio = _make_directional_foa(duration_sec=1.0, sr=24000, azimuth_deg=45.0)
        snapshot = audio.copy()

        features = extract_foa_features(audio, sample_rate=24000)

        self.assertEqual(FOA_CHANNEL_ORDER, ("W", "Y", "Z", "X"))
        self.assertEqual(
            OUTPUT_CHANNEL_NAMES,
            ("log_mel_W", "log_mel_Y", "log_mel_Z", "log_mel_X", "iv_Y", "iv_Z", "iv_X"),
        )
        self.assertEqual(features.ndim, 3)
        self.assertEqual(features.shape, (7, 64, 50))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertTrue(np.array_equal(audio, snapshot))

    def test_exact_frame_count_truncation(self) -> None:
        # 24,500 samples / 480 hop_length = 51 frames (not 52 from centered STFT)
        audio = _make_directional_foa(duration_sec=24500 / 24000.0, sr=24000)
        features = extract_foa_features(audio, sample_rate=24000)
        self.assertEqual(features.shape, (7, 64, int(audio.shape[1] / 480)))

    def test_exact_iv_normalization_formula(self) -> None:
        # Construct unit complex spectrum: W=1, Y=1, Z=0, X=0
        # Reference E = eps + |W|^2 + (|Y|^2 + |Z|^2 + |X|^2)/3 = 1 + 1/3 = 4/3
        # Normalized IV_Y = 1 / (4/3) = 0.75
        spec = np.zeros((4, 3, 2), dtype=np.complex64)
        spec[0, :, :] = 1.0 + 0.0j  # W
        spec[1, :, :] = 1.0 + 0.0j  # Y
        mel_basis = np.eye(3, dtype=np.float32)
        iv = compute_foa_intensity_vectors(spec, mel_basis, eps=1e-8)
        self.assertEqual(iv.shape, (3, 3, 2))
        self.assertTrue(np.allclose(iv[0], 0.75, atol=1e-6))
        self.assertTrue(np.allclose(iv[1], 0.0, atol=1e-7))
        self.assertTrue(np.allclose(iv[2], 0.0, atol=1e-7))

    def test_silent_input_remains_finite(self) -> None:
        silence = np.zeros((4, 24000), dtype=np.float32)
        features = extract_foa_features(silence, sample_rate=24000)
        self.assertEqual(features.shape[:2], (7, 64))
        self.assertTrue(np.all(np.isfinite(features)))
        # Intensity vectors on zero signal should be exactly 0
        self.assertTrue(np.allclose(features[4:], 0.0, atol=1e-7))

    def test_intensity_vector_directional_signs(self) -> None:
        # Output IV order is (iv_Y, iv_Z, iv_X) at channels (4, 5, 6)
        # Source at +Y (azimuth=90, elevation=0) -> iv_Y (ch 4) > 0
        foa_py = _make_directional_foa(azimuth_deg=90.0, elevation_deg=0.0)
        feat_py = extract_foa_features(foa_py, sample_rate=24000)
        self.assertGreater(float(np.max(feat_py[4])), 0.01)
        self.assertAlmostEqual(float(np.mean(feat_py[5])), 0.0, places=5)
        self.assertAlmostEqual(float(np.mean(feat_py[6])), 0.0, places=5)

        # Source at +Z (elevation=90) -> iv_Z (ch 5) > 0
        foa_pz = _make_directional_foa(azimuth_deg=0.0, elevation_deg=90.0)
        feat_pz = extract_foa_features(foa_pz, sample_rate=24000)
        self.assertAlmostEqual(float(np.mean(feat_pz[4])), 0.0, places=5)
        self.assertGreater(float(np.max(feat_pz[5])), 0.01)
        self.assertAlmostEqual(float(np.mean(feat_pz[6])), 0.0, places=5)

        # Source at +X (azimuth=0, elevation=0) -> iv_X (ch 6) > 0
        foa_px = _make_directional_foa(azimuth_deg=0.0, elevation_deg=0.0)
        feat_px = extract_foa_features(foa_px, sample_rate=24000)
        self.assertAlmostEqual(float(np.mean(feat_px[4])), 0.0, places=5)
        self.assertAlmostEqual(float(np.mean(feat_px[5])), 0.0, places=5)
        self.assertGreater(float(np.max(feat_px[6])), 0.01)

    def test_validation_rejects_invalid_inputs(self) -> None:
        # Wrong channel count (mono / stereo)
        with self.assertRaises(ValueError):
            extract_foa_features(np.zeros((1, 24000), dtype=np.float32), sample_rate=24000)
        with self.assertRaises(ValueError):
            extract_foa_features(np.zeros((2, 24000), dtype=np.float32), sample_rate=24000)

        # Wrong sample rate (must not silently resample)
        with self.assertRaises(ValueError):
            extract_foa_features(np.zeros((4, 16000), dtype=np.float32), sample_rate=16000)

        # Too short (< hop_length)
        with self.assertRaises(ValueError):
            extract_foa_features(np.zeros((4, 100), dtype=np.float32), sample_rate=24000)

        # Non-finite values
        bad = np.zeros((4, 24000), dtype=np.float32)
        bad[0, 50] = np.nan
        with self.assertRaises(ValueError):
            extract_foa_features(bad, sample_rate=24000)

        # Invalid FOAConfig
        with self.assertRaises(ValueError):
            FOAConfig(win_length=2048, n_fft=1024)

    def test_package_exports_foa_public_api(self) -> None:
        import src.audio_processing as audio_pkg

        for name in (
            "FOA_CHANNEL_ORDER",
            "OUTPUT_CHANNEL_NAMES",
            "FOAConfig",
            "validate_foa_audio",
            "compute_foa_stft",
            "compute_foa_log_mel",
            "compute_foa_intensity_vectors",
            "extract_foa_features",
        ):
            self.assertTrue(hasattr(audio_pkg, name), f"Missing export: {name}")
            self.assertIn(name, audio_pkg.__all__)
        self.assertIs(audio_pkg.extract_foa_features, extract_foa_features)
        self.assertIs(audio_pkg.FOAConfig, FOAConfig)


if __name__ == "__main__":
    unittest.main()
