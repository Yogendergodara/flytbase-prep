"""Fetch hackiit-neeraj/qwen25vl-ahc-lora-ckpt400 into weights/.

    python scripts/download_ahc_lora.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.ahc_lora import DEFAULT_HUB, ensure_adapter


def main():
    path = ensure_adapter()
    print(f"[lora] ready: {path} (from {DEFAULT_HUB})")


if __name__ == "__main__":
    main()
