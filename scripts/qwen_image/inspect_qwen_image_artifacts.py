from pathlib import Path
import shutil
import sys

# Ensure project root is importable when running from scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gguf import GGUFReader
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

from app.config import settings


def resolve_and_download(
    api: HfApi,
    repo_id: str,
    pattern: str,
    dest_path: Path,
    staging_dir: Path,
) -> Path:
    """Find matching artifact in HF repo, download it, and place at dest_path."""
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        print(f"[OK] Already exists: {dest_path}")
        return dest_path

    repo_files = api.list_repo_files(repo_id=repo_id)
    matches = [f for f in repo_files if pattern.lower() in f.lower()]
    if not matches:
        raise FileNotFoundError(
            f"No file matching '{pattern}' found in '{repo_id}'. "
            f"Available files: {repo_files}"
        )

    # Prefer shortest path if multiple matches exist
    hf_filename = sorted(matches, key=len)[0]
    print(f"[DOWNLOADING] {repo_id} :: {hf_filename} -> {dest_path}")

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=hf_filename,
        local_dir=str(staging_dir),
    )
    shutil.move(downloaded, str(dest_path))
    return dest_path


def inspect_gguf_file(gguf_path: Path, out_lines: list[str]) -> None:
    """Extract architecture metadata and full tensor inventory from a GGUF file."""
    reader = GGUFReader(str(gguf_path), mode="r")
    out_lines.append("=" * 80)
    out_lines.append(f"GGUF FILE: {gguf_path.name} ({len(reader.tensors)} tensors)")
    out_lines.append("=" * 80)

    out_lines.append("--- Metadata KV ---")
    for key, field in reader.fields.items():
        # Skip massive tokenizer arrays for readability
        if "tokens" in key or "merges" in key or "scores" in key or "token_type" in key:
            out_lines.append(f"  {key}: <array len={len(field.parts)}>")
            continue
        try:
            val = field.contents()
            out_lines.append(f"  {key}: {val}")
        except Exception:
            out_lines.append(f"  {key}: <unreadable field>")

    out_lines.append("\n--- Tensors (name | shape | quant_type) ---")
    for tensor in reader.tensors:
        shape_str = "x".join(str(d) for d in tensor.shape)
        qtype_name = tensor.tensor_type.name
        out_lines.append(f"  {tensor.name} | [{shape_str}] | {qtype_name}")
    out_lines.append("")


def inspect_safetensors_file(st_path: Path, out_lines: list[str]) -> None:
    """Extract full tensor inventory from a safetensors file."""
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        out_lines.append("=" * 80)
        out_lines.append(f"SAFETENSORS FILE: {st_path.name} ({len(keys)} tensors)")
        out_lines.append("=" * 80)
        meta = f.metadata()
        if meta:
            out_lines.append(f"--- Metadata: {meta} ---")
        for key in keys:
            tensor_slice = f.get_slice(key)
            shape_str = "x".join(str(d) for d in tensor_slice.get_shape())
            dtype_str = tensor_slice.get_dtype()
            out_lines.append(f"  {key} | [{shape_str}] | {dtype_str}")
        out_lines.append("")


def main() -> None:
    target_dir = settings.QWEN_IMAGE_MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = target_dir / ".hf_staging"

    api = HfApi(token=settings.HF_TOKEN)

    try:
        unet_path = resolve_and_download(
            api=api,
            repo_id=settings.QWEN_IMAGE_UNET_REPO_ID,
            pattern=settings.QWEN_IMAGE_UNET_QUANT_PATTERN,
            dest_path=target_dir / settings.QWEN_IMAGE_UNET_FILENAME,
            staging_dir=staging_dir,
        )
        te_path = resolve_and_download(
            api=api,
            repo_id=settings.QWEN_IMAGE_TE_REPO_ID,
            pattern=settings.QWEN_IMAGE_TE_QUANT_PATTERN,
            dest_path=target_dir / settings.QWEN_IMAGE_TE_FILENAME,
            staging_dir=staging_dir,
        )
        mmproj_path = resolve_and_download(
            api=api,
            repo_id=settings.QWEN_IMAGE_TE_REPO_ID,
            pattern=settings.QWEN_IMAGE_MMPROJ_PATTERN,
            dest_path=target_dir / settings.QWEN_IMAGE_MMPROJ_FILENAME,
            staging_dir=staging_dir,
        )
        vae_path = resolve_and_download(
            api=api,
            repo_id=settings.QWEN_IMAGE_VAE_REPO_ID,
            pattern=settings.QWEN_IMAGE_VAE_PATTERN,
            dest_path=target_dir / settings.QWEN_IMAGE_VAE_FILENAME,
            staging_dir=staging_dir,
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    report_lines: list[str] = []
    inspect_gguf_file(unet_path, report_lines)
    inspect_gguf_file(te_path, report_lines)
    inspect_gguf_file(mmproj_path, report_lines)
    inspect_safetensors_file(vae_path, report_lines)

    report_path = target_dir / "qwen_image_2.1_schema_dump.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n[DONE] Schema dump saved to: {report_path}")


if __name__ == "__main__":
    main()