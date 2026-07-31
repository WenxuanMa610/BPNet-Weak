"""
Download Qwen2-VL-2B base model from HuggingFace into ./models/.

Usage:
    python download_qwen_model.py
    python download_qwen_model.py --model Qwen/Qwen2-VL-2B --dir ./models
    python download_qwen_model.py --mirror   # use hf-mirror.com endpoint
"""

import argparse
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download Qwen2-VL-2B base model")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2-VL-2B",
                        help="HuggingFace model id (default: Qwen/Qwen2-VL-2B)")
    parser.add_argument("--dir", "-d", default="./models",
                        help="Local directory to store the model (default: ./models)")
    parser.add_argument("--mirror", action="store_true",
                        help="Use https://hf-mirror.com endpoint (China access)")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="Parallel download workers (default: 4)")
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[INFO] Using HF_ENDPOINT=https://hf-mirror.com")

    # Allow long file paths on Windows
    if os.name == "nt":
        try:
            Path(args.dir).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"[WARN] mkdir issue: {e}")

    local_dir = Path(args.dir).resolve() / args.model.split("/")[-1]
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Downloading {args.model} -> {local_dir}")
    t0 = time.time()
    path = snapshot_download(
        repo_id=args.model,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=args.max_workers,
    )
    dt = time.time() - t0
    print(f"[OK] Downloaded in {dt:.1f}s")
    print(f"[OK] Path: {path}")

    # Show what was downloaded
    files = sorted(Path(path).rglob("*"))
    total_size = sum(f.stat().st_size for f in files if f.is_file())
    print(f"[OK] Files: {sum(1 for f in files if f.is_file())} | "
          f"Total size: {total_size/1e9:.2f} GB")
    print("\nTop-level contents:")
    for f in sorted(Path(path).iterdir()):
        if f.is_file():
            print(f"  {f.name}  ({f.stat().st_size/1e6:.1f} MB)")
        else:
            print(f"  {f.name}/")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOP] Interrupted. Re-run to resume download (resume_download=True).")
        sys.exit(130)
