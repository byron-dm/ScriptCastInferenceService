from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from gguf import GGMLQuantizationType
from PIL import Image
import torch

from app.engines.qwen_image.dit import QwenImage21Transformer
from app.engines.qwen_image.engine import QwenImageEngine
from app.utils.gguf_quant import GGUFLinear


def _save_test_image(path: Path, width: int, height: int) -> str:
    Image.new("RGB", (width, height), color=(120, 140, 160)).save(path)
    return str(path)


def _init_dummy_gguf_weights(module: torch.nn.Module) -> None:
    for mod in module.modules():
        if isinstance(mod, GGUFLinear):
            weight = torch.randn((mod.out_features, mod.in_features), dtype=torch.float32) * 0.02
            raw_bytes = torch.frombuffer(bytearray(weight.numpy().tobytes()), dtype=torch.uint8)
            mod.set_quantized_weight(raw_bytes, GGMLQuantizationType.F32)


class TestQwenImageEngine(unittest.TestCase):
    def test_qwen_image_rejects_non_multiple_of_32_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_ref = _save_test_image(tmp_path / "bad_ref.png", 528, 512)
            out_file = tmp_path / "out.png"
            engine = QwenImageEngine(model_dir=str(tmp_path))

            with self.assertLogs("app.engines.qwen_image.engine", level="ERROR") as log_ctx:
                with self.assertRaisesRegex(ValueError, "multiples of 32"):
                    engine.generate_image(
                        prompt="test scene",
                        output_file_path=str(out_file),
                        width=512,
                        height=512,
                        reference_image_paths=[bad_ref],
                    )

            self.assertTrue(
                any("Invalid reference image #1 dimensions 528x512" in msg for msg in log_ctx.output)
            )

    def test_qwen_image_preserves_reference_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref1 = _save_test_image(tmp_path / "ref1.png", 640, 384)
            ref2 = _save_test_image(tmp_path / "ref2.png", 512, 768)
            out_file = tmp_path / "out.png"

            engine = QwenImageEngine(model_dir=str(tmp_path))
            engine._device = "cpu"

            mock_transformer = MagicMock(spec=QwenImage21Transformer)
            mock_transformer.blocks = [MagicMock() for _ in range(2)]
            mock_transformer.side_effect = lambda x, **_: torch.zeros_like(x)

            mock_te = MagicMock()
            mock_te.encode.return_value = (torch.zeros((1, 8, 4096)), [2, 5])

            mock_vae = MagicMock()
            mock_vae.encode_image.side_effect = (
                lambda img, w, h, *_, **__: torch.zeros((1, 64, h // 16, w // 16))
            )
            mock_vae.decode_latents.return_value = Image.new("RGB", (1024, 576), color=(10, 20, 30))

            engine._transformer = mock_transformer
            engine._text_encoder = mock_te
            engine._vision_encoder = MagicMock()
            engine._vae = mock_vae

            with patch(
                "app.engines.qwen_image.engine.maybe_upscale_image",
                side_effect=lambda image, **_: image,
            ):
                saved = engine.generate_image(
                    prompt="a quiet studio",
                    output_file_path=str(out_file),
                    width=1024,
                    height=576,
                    steps=2,
                    cfg_scale=1.0,
                    reference_image_paths=[ref1, ref2],
                    seed=42,
                )

            self.assertTrue(Path(saved).is_file())
            encoded_sizes = [
                (call.args[1], call.args[2]) for call in mock_vae.encode_image.call_args_list
            ]
            self.assertEqual(encoded_sizes, [(640, 384), (512, 768)])

    def test_qwen_transformer_prefix_kv_cache_reuses_prefix_and_matches_output(self) -> None:
        torch.manual_seed(0)
        transformer = QwenImage21Transformer()
        transformer.blocks = torch.nn.ModuleList(list(transformer.blocks)[:2])
        _init_dummy_gguf_weights(transformer)
        transformer.eval()

        x_step1 = torch.randn((1, 64, 16, 16), dtype=torch.float32)
        x_step2 = torch.randn((1, 64, 16, 16), dtype=torch.float32)
        txt_embeds = torch.randn((1, 6, 4096), dtype=torch.float32)
        ref_latents = [torch.randn((1, 64, 12, 20), dtype=torch.float32)]

        with torch.inference_mode():
            transformer.enable_prefix_cache(True)
            _ = transformer(
                x=x_step1,
                timestep=torch.tensor([1.0]),
                txt_embeds=txt_embeds,
                ref_latents=ref_latents,
                image_slots=[3],
            )
            cached_out = transformer(
                x=x_step2,
                timestep=torch.tensor([0.5]),
                txt_embeds=txt_embeds,
                ref_latents=ref_latents,
                image_slots=[3],
            )

            transformer.enable_prefix_cache(False)
            uncached_out = transformer(
                x=x_step2,
                timestep=torch.tensor([0.5]),
                txt_embeds=txt_embeds,
                ref_latents=ref_latents,
                image_slots=[3],
            )

        self.assertTrue(torch.allclose(cached_out, uncached_out, atol=1e-5))


if __name__ == "__main__":
    unittest.main()