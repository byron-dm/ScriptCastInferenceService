from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image
from spandrel import ImageModelDescriptor
import torch

from app.engines.upscaler import SpandrelUpscalerEngine
from app.main import app


def _save_test_image(path: Path, width: int, height: int) -> str:
    Image.new("RGB", (width, height), color=(80, 120, 200)).save(path)
    return str(path)


class TestUpscaleImage(unittest.TestCase):
    def test_endpoint_rejects_missing_dimensions_and_logs_error(self) -> None:
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = _save_test_image(tmp_path / "src.png", 128, 128)
            dst = str(tmp_path / "out.png")

            with self.assertLogs("app.main", level="ERROR") as log_ctx:
                response = client.post(
                    "/upscale_image",
                    json={
                        "input_file_path": src,
                        "output_file_path": dst,
                    },
                )

            self.assertEqual(response.status_code, 422)
            self.assertTrue(
                any("Request validation error on POST /upscale_image" in msg for msg in log_ctx.output)
            )

    def test_engine_rejects_missing_dimensions_and_logs_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = _save_test_image(tmp_path / "src.png", 128, 128)
            dst = str(tmp_path / "out.png")
            engine = SpandrelUpscalerEngine(models_dir=tmp_path)

            with self.assertLogs("app.engines.upscaler", level="ERROR") as log_ctx:
                with self.assertRaisesRegex(ValueError, "width and height are required"):
                    engine.upscale_image(
                        input_file_path=src,
                        output_file_path=dst,
                        width=None,  # type: ignore[arg-type]
                        height=256,
                    )

            self.assertTrue(
                any("Upscale target dimensions are required" in msg for msg in log_ctx.output)
            )

    def test_upscale_image_resizes_to_target_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = _save_test_image(tmp_path / "src.png", 64, 64)
            dst = tmp_path / "out.png"
            fake_model = tmp_path / "upscalers" / "4x-UltraSharp.pth"
            fake_model.parent.mkdir(parents=True, exist_ok=True)
            fake_model.touch()

            engine = SpandrelUpscalerEngine(models_dir=tmp_path)
            engine._device = "cpu"

            mock_descriptor = MagicMock(spec=ImageModelDescriptor)
            mock_descriptor.scale = 4
            mock_descriptor.architecture = MagicMock()
            mock_descriptor.architecture.name = "MockESRGAN"
            mock_descriptor.side_effect = (
                lambda t: torch.ones((t.shape[0], 3, t.shape[2] * 4, t.shape[3] * 4), dtype=t.dtype) * 0.5
            )
            engine._descriptor = mock_descriptor
            engine._loaded_model_path = fake_model

            saved = engine.upscale_image(
                input_file_path=src,
                output_file_path=str(dst),
                width=200,
                height=150,
            )

            self.assertTrue(Path(saved).is_file())
            with Image.open(saved) as result_img:
                self.assertEqual(result_img.size, (200, 150))


if __name__ == "__main__":
    unittest.main()