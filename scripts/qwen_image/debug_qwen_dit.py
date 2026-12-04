# Guardar como scripts/debug_qwen_dit.py y ejecutar:
# python scripts/debug_qwen_dit.py --cache-dir E:\scriptcast
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from app.config import settings
from app.engines.qwen_image.dit import QwenImage21Transformer
from app.engines.qwen_image.text_encoder import Qwen3VLTextEncoder

device = "cuda"
dtype = torch.bfloat16
model_dir = settings.QWEN_IMAGE_MODEL_DIR

te = Qwen3VLTextEncoder.from_gguf(model_dir / settings.QWEN_IMAGE_TE_FILENAME, dtype=dtype)
emb = te.encode("a red apple on a wooden table", None, None, device, dtype)
print(f"[TE] shape={emb.shape} mean={emb.float().mean():.4f} std={emb.float().std():.4f} min={emb.float().min():.4f} max={emb.float().max():.4f}")

dit = QwenImage21Transformer.from_gguf(model_dir / settings.QWEN_IMAGE_UNET_FILENAME, dtype=dtype)
dit.move_heads_to(device)

x = torch.randn((1, 64, 48, 84), device=device, dtype=dtype)
t = torch.tensor([1.0], device=device, dtype=torch.float32)

with torch.inference_mode():
    t_vec = dit.timestep_embedder(t, dtype=dtype)
    mod_raw = dit.modulation(torch.nn.functional.silu(t_vec)).unsqueeze(1)
    chunks = mod_raw.chunk(4, dim=-1)
    for idx, c in enumerate(chunks):
        print(f"[MOD chunk {idx}] mean={c.float().mean():.4f} std={c.float().std():.4f} min={c.float().min():.4f} max={c.float().max():.4f}")

    vel = dit(x, t, emb).float()
    print(f"[VEL t=1.0] mean={vel.mean():.4f} std={vel.std():.4f} min={vel.min():.4f} max={vel.max():.4f}")