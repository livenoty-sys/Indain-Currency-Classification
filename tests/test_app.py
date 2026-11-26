"""End-to-end API and preprocessing tests for the Indian Currency Classification web app."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.model_service import CLASS_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CurrencyAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)

    def test_health_reports_loaded_model_and_verified_classes(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["model_loaded"], msg=f"Health error: {data.get('error')}")
        self.assertEqual(data["class_names"], list(CLASS_NAMES))
        self.assertEqual(data["input_shape"], [128, 128, 3])

    def test_index_serves_html(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Indian Currency Classifier", res.text)

    def test_predict_real_test_banknote_image(self) -> None:
        sample = PROJECT_ROOT / "test" / "all-new-Rs-10-note-1.jpg"
        self.assertTrue(sample.exists(), f"Missing sample test image: {sample}")
        with sample.open("rb") as f:
            res = self.client.post(
                "/api/predict",
                files={"file": ("all-new-Rs-10-note-1.jpg", f, "image/jpeg")},
            )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["denomination"], "10")
        self.assertEqual(data["display_label"], "₹10")
        self.assertEqual(data["class_index"], 0)
        self.assertGreater(data["confidence"], 0.9)
        self.assertEqual(len(data["probabilities"]), 7)

    def test_predict_multiple_denominations_from_dataset(self) -> None:
        samples = [
            ("50", PROJECT_ROOT / "test" / "50-note.jpg"),
            ("200", PROJECT_ROOT / "test" / "India,_200_INR,_2018,_obverse.jpg"),
            ("2000", PROJECT_ROOT / "test" / "India_new_2000_INR,_MG_series,_2016,_reverse.jpg"),
        ]
        for expected_denom, img_path in samples:
            self.assertTrue(img_path.exists(), f"Missing sample: {img_path}")
            with img_path.open("rb") as f:
                res = self.client.post(
                    "/api/predict",
                    files={"file": (img_path.name, f, "image/jpeg")},
                )
            self.assertEqual(res.status_code, 200, res.text)
            data = res.json()
            self.assertEqual(
                data["denomination"],
                expected_denom,
                f"Expected ₹{expected_denom} for {img_path.name}, got {data}",
            )

    def test_invalid_file_is_rejected(self) -> None:
        res = self.client.post(
            "/api/predict",
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Invalid file type", res.json()["detail"])

    def test_corrupt_image_bytes_are_rejected(self) -> None:
        res = self.client.post(
            "/api/predict",
            files={"file": ("fake.jpg", b"not-real-jpeg-bytes", "image/jpeg")},
        )
        self.assertEqual(res.status_code, 400)

    def test_empty_file_is_rejected(self) -> None:
        res = self.client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
