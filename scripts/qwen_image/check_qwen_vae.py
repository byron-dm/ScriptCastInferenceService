"""Verifica el VAE de Qwen-Image 2.1 en dos pasos, sin tocar el DiT.

Uso:
    python scripts/check_qwen_vae.py <ruta_al_vae.safetensors> [imagen_de_prueba.png]

Paso 1: compara claves y formas del checkpoint contra el modelo (ambos sentidos).
        Si no reconoce los nombres de clave, imprime las claves reales y se detiene.
Paso 2 (si das una imagen): roundtrip encode -> decode, guarda el resultado y
        calcula PSNR. Una reconstruccion correcta suele dar PSNR claramente
        por encima de ~25 dB; ruido puro queda por debajo de ~12 dB.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from app.engines.qwen_image.vae import (
    QwenImageVAE,
    WanVAE,
    convert_diffusers_key,
    describe_keys,
    detect_key_prefix,
    fix_conv_shape,
    is_diffusers_layout,
)


def check_keys(vae_path: Path) -> bool:
    with safe_open(str(vae_path), framework="pt", device="cpu") as f:
        raw = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}

    prefix = detect_key_prefix(raw.keys())
    if prefix is None:
        print("No reconozco el formato de claves de este checkpoint.")
        print(describe_keys(raw.keys(), limit=60))
        print("\n>>> Pega esta salida completa para poder adaptar el cargador.")
        return False

    ckpt = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    print(f"Prefijo detectado: {prefix!r} | claves del VAE: {len(ckpt)} de {len(raw)} en el archivo")

    if is_diffusers_layout(ckpt):
        converted, unmapped = {}, []
        for k, v in ckpt.items():
            nk = convert_diffusers_key(k)
            if nk is None:
                unmapped.append(k)
            else:
                converted[nk] = v
        print(f"Formato diffusers detectado: {len(converted)} claves convertidas, {len(unmapped)} sin mapear")
        for k in unmapped[:25]:
            print(f"   sin mapear: {k} {ckpt[k]}")
        ckpt = converted

    needed = ["encoder.conv1.weight", "decoder.head.0.gamma", "decoder.conv1.weight", "decoder.head.2.weight"]
    missing = [k for k in needed if k not in ckpt]
    if missing:
        print(f"Faltan claves ancla: {missing}")
        print(describe_keys(ckpt.keys(), limit=60))
        print("\n>>> Pega esta salida completa para poder adaptar el cargador.")
        return False

    dim = ckpt["encoder.conv1.weight"][0]
    dec_dim = ckpt["decoder.head.0.gamma"][0]
    z_dim = ckpt["decoder.conv1.weight"][1]
    img_ch = ckpt["decoder.head.2.weight"][0]
    print(f"Config derivada: dim={dim} dec_dim={dec_dim} z_dim={z_dim} image_channels={img_ch}")
    print(f"decoder.head.2.weight: {ckpt['decoder.head.2.weight']}  (se espera kernel temporal = 1)")

    model = WanVAE(dim=dim, dec_dim=dec_dim, z_dim=z_dim, image_channels=img_ch)
    target = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ckpt = {k: fix_conv_shape(v, target[k]) if k in target else v for k, v in ckpt.items()}

    only_ckpt = sorted(set(ckpt) - set(target))
    only_model = sorted(set(target) - set(ckpt))
    bad_shape = sorted(k for k in set(ckpt) & set(target) if ckpt[k] != target[k])

    print(f"\nClaves en checkpoint: {len(ckpt)} | en modelo: {len(target)}")
    print(f"Solo en checkpoint (se perderian): {len(only_ckpt)}")
    for k in only_ckpt[:25]:
        print(f"   {k} {ckpt[k]}")
    print(f"Solo en modelo (quedarian aleatorias): {len(only_model)}")
    for k in only_model[:25]:
        print(f"   {k} {target[k]}")
    print(f"Con forma distinta: {len(bad_shape)}")
    for k in bad_shape[:25]:
        print(f"   {k}: ckpt={ckpt[k]} modelo={target[k]}")

    ok = not (only_ckpt or only_model or bad_shape)
    print("\n>>> ARQUITECTURA COINCIDE" if ok else "\n>>> HAY DIFERENCIAS: pega esta salida completa")
    return ok


def roundtrip(vae_path: Path, img_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    vae = QwenImageVAE.from_safetensors(vae_path, dtype=dtype)
    vae.to(device=device, dtype=dtype)

    # Conserva la proporcion: lado mayor ~512 y ambos lados multiplos de 16 (compresion 16x).
    src = Image.open(img_path).convert("RGB")
    scale = 512 / max(src.size)
    width = max(16, round(src.width * scale / 16) * 16)
    height = max(16, round(src.height * scale / 16) * 16)
    orig = src.resize((width, height), Image.Resampling.LANCZOS)
    print(f"Tamano de prueba: {width}x{height} (original {src.width}x{src.height})")

    mu = vae.encode_image(orig, width, height, device, dtype)
    print(f"\nLatente crudo: shape={tuple(mu.shape)} mean={mu.float().mean():.3f} std={mu.float().std():.3f}")
    norm = vae.normalize_latents(mu)
    print(f"Latente normalizado: mean={norm.float().mean():.3f} std={norm.float().std():.3f} (esperado ~0 y ~1)")

    rec = vae.decode_latents(mu)
    out = img_path.parent / "test_vae_roundtrip.png"
    rec.save(out)

    a = np.asarray(orig, dtype=np.float32)
    b = np.asarray(rec, dtype=np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    print(f"PSNR roundtrip: {psnr:.2f} dB  -> guardado en {out}")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    vae_path = Path(sys.argv[1])
    ok = check_keys(vae_path)
    if ok and len(sys.argv) > 2:
        roundtrip(vae_path, Path(sys.argv[2]))
    elif not ok:
        print("No se ejecuta el roundtrip hasta que las claves coincidan.")


if __name__ == "__main__":
    main()