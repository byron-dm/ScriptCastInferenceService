from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import torch

from app.config import settings
from app.engines.qwen_image.dit import QwenImage21Transformer
from app.engines.qwen_image.vae import QwenImageVAE


def main() -> None:
    if len(sys.argv) < 2:
        print("Uso: python scripts/test_qwen_stages.py <ruta_a_imagen_de_prueba.png> --cache-dir E:\\scriptcast")
        return

    img_path = Path(sys.argv[1])
    device = settings.DEVICE
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_dir = settings.QWEN_IMAGE_MODEL_DIR

    # 1) Test VAE Roundtrip (Encode -> Decode)
    print("--- [1/2] Probando VAE (Encode -> Decode) ---")
    vae = QwenImageVAE.from_safetensors(model_dir / settings.QWEN_IMAGE_VAE_FILENAME, dtype=dtype)
    vae.to(device=device, dtype=dtype)

    orig_img = Image.open(img_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    latents = vae.encode_image(orig_img, 512, 512, device, dtype)

    print(f"Latents shape: {tuple(latents.shape)}")
    print(f"Latents mean:  {latents.float().mean().item():.4f}")
    print(f"Latents std:   {latents.float().std().item():.4f}")
    print(f"Latents min/max: {latents.float().min().item():.4f} / {latents.float().max().item():.4f}")

    reconstructed = vae.decode_latents(latents)
    out_vae_path = img_path.parent / "test_vae_roundtrip.png"
    reconstructed.save(out_vae_path)
    print(f"Imagen reconstruida guardada en: {out_vae_path}")

    vae.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2) Test DiT single forward pass stats
    print("\n--- [2/2] Probando DiT (1 forward pass) ---")
    dit = QwenImage21Transformer.from_gguf(model_dir / settings.QWEN_IMAGE_UNET_FILENAME, dtype=dtype)
    dit.move_heads_to(device)

    noise = torch.randn((1, 64, 32, 32), device=device, dtype=dtype)
    dummy_txt = torch.randn((1, 16, 4096), device=device, dtype=dtype) * 0.5
    t_tensor = torch.tensor([1.0], device=device, dtype=torch.float32)

    with torch.inference_mode():
        pred = dit(x=noise, timestep=t_tensor, txt_embeds=dummy_txt).float()

    print(f"DiT pred mean: {pred.mean().item():.4f}")
    print(f"DiT pred std:  {pred.std().item():.4f}")
    print(f"DiT pred min/max: {pred.min().item():.4f} / {pred.max().item():.4f}")


if __name__ == "__main__":
    main()