"""
Robust per-file download for Qwen2-VL-2B with retry and resume.

Downloads each required file individually with explicit retry logic, which is
more resilient to network drops than snapshot_download when the connection is
flaky. Already-complete files are skipped; partial files are resumed.

Usage:
    python download_qwen_model_robust.py
    python download_qwen_model_robust.py --mirror --retries 10
"""

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.utils import HfHubHTTPError


def main():
    parser = argparse.ArgumentParser(description="Robust per-file Qwen2-VL-2B download")
    parser.add_argument("--model", "-m", default="Qwen/Qwen2-VL-2B")
    parser.add_argument("--dir", "-d", default="./models/Qwen2-VL-2B")
    parser.add_argument("--mirror", action="store_true",
                        help="Use https://hf-mirror.com endpoint")
    parser.add_argument("--retries", type=int, default=10,
                        help="Max retries per file (default: 10)")
    parser.add_argument("--retry_wait", type=int, default=5,
                        help="Seconds to wait between retries (default: 5)")
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[INFO] Using HF_ENDPOINT=https://hf-mirror.com")

    local_dir = Path(args.dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    # List all files in the repo
    print(f"[INFO] Listing files in {args.model} ...")
    files = list_repo_files(args.model)
    # Skip already-downloaded files
    pending = []
    for fn in files:
        dest = local_dir / fn
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [SKIP] {fn} (already exists)")
        else:
            pending.append(fn)
    print(f"[INFO] {len(pending)} files to download, {len(files)-len(pending)} skipped.")

    failed = []
    for i, fn in enumerate(pending, 1):
        success = False
        for attempt in range(1, args.retries + 1):
            try:
                print(f"\n[{i}/{len(pending)}] {fn}  (attempt {attempt}/{args.retries})")
                t0 = time.time()
                path = hf_hub_download(
                    repo_id=args.model,
                    filename=fn,
                    local_dir=str(local_dir),
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                dt = time.time() - t0
                sz = Path(path).stat().st_size
                print(f"  [OK] {sz/1e6:.1f} MB in {dt:.1f}s "
                      f"({sz/1e6/max(dt,0.1):.1f} MB/s)")
                success = True
                break
            except (HfHubHTTPError, ConnectionError, TimeoutError,
                    OSError, Exception) as e:
                print(f"  [ERR] {type(e).__name__}: {str(e)[:150]}")
                if attempt < args.retries:
                    print(f"  retrying in {args.retry_wait}s ...")
                    time.sleep(args.retry_wait)
        if not success:
            failed.append(fn)
            print(f"  [FAIL] {fn} after {args.retries} attempts")

    print("\n" + "=" * 60)
    if failed:
        print(f"[PARTIAL] {len(failed)} file(s) failed:")
        for f in failed:
            print(f"  - {f}")
        print("Re-run this script to resume (resume_download=True).")
    else:
        # Verify total
        total = sum(f.stat().st_size for f in local_dir.rglob('*') if f.is_file())
        print(f"[OK] All {len(pending)} files downloaded. "
              f"Total size: {total/1e9:.2f} GB")
        print(f"[OK] Model ready at: {local_dir}")


if __name__ == "__main__":
    main()
