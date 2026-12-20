"""Download and attach the AHC LoRA on a 4-bit Qwen2.5-VL base.

Load order is fixed: quantize the base first, then inject LoRA. Merging
then quantizing (or attaching LoRA to an fp16 base that was trained in
QLoRA) is a different model than the one that was trained.
"""
from pathlib import Path

DEFAULT_HUB = "hackiit-neeraj/qwen25vl-ahc-lora-ckpt400"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL = REPO / "weights" / "qwen25vl-ahc-lora-ckpt400"


def _is_hub_id(src):
    """`org/name` on the Hub, not a local relative path like weights/..."""
    s = str(src).replace("\\", "/")
    parts = s.split("/")
    if len(parts) != 2:
        return False
    if parts[0] in ("weights", "out", "train", ".", ".."):
        return False
    return ":" not in s


def ensure_adapter(src=None):
    """Return a local folder that contains adapter_config.json.

    `src` may be a local path, a Hub repo id, or None (default Hub id into
    weights/qwen25vl-ahc-lora-ckpt400). Downloads once; later calls reuse it.
    """
    if src in (None, "", "default"):
        dest = DEFAULT_LOCAL
        hub = DEFAULT_HUB
    else:
        p = Path(src)
        if not p.is_absolute():
            p = REPO / p
        if (p / "adapter_config.json").exists():
            return str(p)
        if _is_hub_id(src):
            hub, dest = str(src), DEFAULT_LOCAL
        else:
            hub, dest = DEFAULT_HUB, p

    if (dest / "adapter_config.json").exists():
        return str(dest)

    dest.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    from pipeline.retry import retry
    print(f"[lora] downloading {hub} -> {dest}")
    retry(snapshot_download, hub, attempts=3, label=f"download {hub}",
          local_dir=str(dest))
    if not (dest / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"[lora] {hub} downloaded to {dest} but adapter_config.json is missing")
    return str(dest)


def attach_lora(model, src=None):
    """Inject LoRA onto an already-loaded (usually 4-bit) base model."""
    from peft import PeftModel
    path = ensure_adapter(src)
    model = PeftModel.from_pretrained(model, path)
    n_lora = sum(1 for n, _ in model.named_modules() if "lora" in n.lower())
    if n_lora == 0:
        raise RuntimeError(
            f"[lora] adapter at {path} matched NO modules - the base id must "
            f"be Qwen/Qwen2.5-VL-3B-Instruct (same as training). Refusing to "
            f"run as a silent zero-shot base.")
    print(f"[lora] attached {path} ({n_lora} LoRA modules)")
    return model
