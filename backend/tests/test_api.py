"""Automated FastAPI TestClient tests for SonicLens backend."""

from __future__ import annotations

import io
import tempfile
import unittest
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def _make_wav_bytes(channels: int = 4, sample_rate: int = 24000, frames: int = 2400) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * channels * frames)
    return buf.getvalue()


class TestSonicLensBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self._tmp.name) / "uploads"
        self.app = create_app(upload_dir=self.upload_dir, max_upload_bytes=1024 * 1024)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {"status": "success", "message": "SonicLens API is running"},
        )

    def test_upload_valid_multichannel_wav_and_get_metadata(self) -> None:
        wav_bytes = _make_wav_bytes(channels=4, sample_rate=24000, frames=2400)
        resp = self.client.post(
            "/api/audio/upload",
            files={"file": ("foa_test.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(resp.status_code, 201)
        body = resp.json()
        self.assertEqual(body["status"], "success")
        audio_id = body["audio_id"]
        meta = body["metadata"]
        self.assertEqual(meta["original_filename"], "foa_test.wav")
        self.assertEqual(meta["sample_rate"], 24000)
        self.assertEqual(meta["channels"], 4)
        self.assertTrue(meta["is_multichannel"])
        self.assertAlmostEqual(meta["duration"], 0.1, places=3)

        saved_path = self.upload_dir / f"{audio_id}.wav"
        self.assertTrue(saved_path.exists())
        self.assertEqual(saved_path.read_bytes(), wav_bytes)

        get_resp = self.client.get(f"/api/audio/{audio_id}")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.json()["audio_id"], audio_id)

    def test_duplicate_filename_does_not_overwrite(self) -> None:
        wav_bytes = _make_wav_bytes(channels=1, sample_rate=48000, frames=4800)
        r1 = self.client.post("/api/audio/upload", files={"file": ("clip.wav", wav_bytes, "audio/wav")})
        r2 = self.client.post("/api/audio/upload", files={"file": ("clip.wav", wav_bytes, "audio/wav")})
        self.assertEqual(r1.status_code, 201)
        self.assertEqual(r2.status_code, 201)
        self.assertNotEqual(r1.json()["audio_id"], r2.json()["audio_id"])

    def test_reject_invalid_extension(self) -> None:
        resp = self.client.post(
            "/api/audio/upload",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_reject_corrupted_or_spoofed_wav(self) -> None:
        resp = self.client.post(
            "/api/audio/upload",
            files={"file": ("spoofed.wav", b"this is actually plain text!", "audio/wav")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_reject_empty_file(self) -> None:
        resp = self.client.post(
            "/api/audio/upload",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_reject_oversized_file(self) -> None:
        app_small = create_app(upload_dir=self.upload_dir, max_upload_bytes=100)
        client_small = TestClient(app_small)
        wav_bytes = _make_wav_bytes(channels=1, sample_rate=16000, frames=1600)
        resp = client_small.post(
            "/api/audio/upload",
            files={"file": ("big.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(resp.status_code, 413)

    def test_get_metadata_not_found_and_invalid_id(self) -> None:
        resp_bad = self.client.get("/api/audio/not-a-valid-id")
        self.assertEqual(resp_bad.status_code, 400)
        resp_missing = self.client.get("/api/audio/" + "0" * 32)
        self.assertEqual(resp_missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
