from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from PIL import Image
import torch

from app.engines.ideogram4.engine import Ideogram4Engine
from app.engines.ideogram4.ideogram4_arch import ideogram4_sigmas
from app.utils.quant.w4a8_quant import unpack_w4a8_codes


class TestIdeogram4Engine(unittest.TestCase):
    @staticmethod
    def _build_mocked_engine(model_dir: str) -> tuple[Ideogram4Engine, MagicMock, MagicMock]:
        engine = Ideogram4Engine(model_dir=model_dir)
        engine._device = "cpu"

        mock_te = MagicMock()
        mock_te.encode_taps.return_value = torch.zeros((1, 8, 53248))
        mock_tr = MagicMock()
        mock_tr.side_effect = lambda x, **_: torch.zeros_like(x)
        mock_vae = MagicMock()
        mock_vae.bn = None
        mock_vae.post_quant_conv = None
        mock_vae.parameters.return_value = iter([])
        mock_vae.encode.return_value = torch.zeros((1, 32, 64, 64))
        mock_vae.decode.return_value = torch.zeros((1, 3, 512, 512))

        engine._text_encoder = mock_te
        engine._transformer = mock_tr
        engine._vae = mock_vae
        return engine, mock_tr, mock_vae

    def test_ideogram4_sigmas_descending_and_zero_end(self) -> None:
        sigmas = ideogram4_sigmas(12, 832, 1216, mu=1.25, std=2.25, alpha=0.25)
        self.assertEqual(len(sigmas), 13)
        self.assertEqual(sigmas[-1], 0.0)
        self.assertTrue(all(sigmas[i] >= sigmas[i + 1] for i in range(len(sigmas) - 1)))

    def test_ideogram4_rejects_reference_images_and_bad_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = Ideogram4Engine(model_dir=tmp)
            out = str(Path(tmp) / "out.png")
            with self.assertRaisesRegex(ValueError, "multiples of 64"):
                engine.generate_image("test", out, width=528, height=512)
            with self.assertRaisesRegex(ValueError, "Reference image not found"):
                engine.generate_image(
                    "test",
                    out,
                    width=512,
                    height=512,
                    reference_image_paths=[out],
                )

    def test_unpack_w4a8_4bit_nibbles(self) -> None:
        packed = torch.tensor([[0x21, 0xF0]], dtype=torch.uint8).view(torch.int8)
        codes = unpack_w4a8_codes(packed, k=4, bits=4)
        self.assertEqual(codes.tolist(), [[1, 2, 0, 15]])

    def test_ideogram4_generate_image_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.png"
            engine, _, _ = self._build_mocked_engine(tmp)

            saved = engine.generate_image(
                "a cabin",
                str(out),
                width=512,
                height=512,
                steps=2,
                seed=42,
            )
            self.assertTrue(Path(saved).is_file())
            with Image.open(saved) as img:
                self.assertEqual(img.size, (512, 512))

    def test_ideogram4_i2i_generate_image_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref = tmp_path / "ref.png"
            out = tmp_path / "out.png"
            Image.new("RGB", (512, 512), color=(100, 120, 140)).save(ref)

            engine, mock_tr, mock_vae = self._build_mocked_engine(str(tmp_path))

            saved = engine.generate_image(
                "remove the groceries",
                str(out),
                steps=2,
                seed=42,
                reference_image_paths=[str(ref)],
            )
            self.assertTrue(Path(saved).is_file())
            with Image.open(saved) as img:
                self.assertEqual(img.size, (512, 512))
            self.assertTrue(mock_vae.encode.called)
            self.assertIsNotNone(mock_tr.call_args.kwargs.get("ref_latents"))