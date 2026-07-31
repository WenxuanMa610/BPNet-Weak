"""
BPNet case report generation & SFT dataset preparation.

Two modes:
  1. report (default): extract morphological features from segmentation masks
     and write structured case_reports.json + case_reports_simplified.json.
  2. sft: convert case_reports.json + images/ into Qwen2-VL instruction-tuning
     JSONL (sft_train.jsonl / sft_val.jsonl).

Usage:
    # Mode 1: generate case reports from masks
    python generate_case_report.py --mode report --masks_dir masks

    # Mode 2: prepare SFT dataset from case reports
    python generate_case_report.py --mode sft --reports case_reports.json \
        --images images --val_ratio 0.1
"""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Morphological feature extraction
# ---------------------------------------------------------------------------

def _size_category(area_ratio: float) -> str:
    """Classify polyp size by area ratio (polyp area / image area)."""
    if area_ratio < 0.05:
        return "small"
    if area_ratio < 0.20:
        return "medium"
    return "large"


def _boundary_description(roughness: float) -> str:
    """Map boundary roughness ratio to a clinical description."""
    if roughness < 1.10:
        return "smooth and well-defined"
    if roughness < 1.25:
        return "slightly irregular"
    return "serrated or indented"


def _shape_name(circularity: float, aspect_ratio: float) -> str:
    if circularity > 0.8:
        return "round"
    if 0.55 < circularity <= 0.8 and 0.7 < aspect_ratio < 1.4:
        return "oval"
    return "irregular"


def _relative_position(cx: float, cy: float) -> str:
    """Convert normalized center (0..1, 0..1) to a positional label."""
    h = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
    v = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "center")
    return f"{v}_{h}" if v != "center" or h != "center" else "center_center"


def analyze_mask(mask_path: Path, image_shape=None) -> dict:
    """
    Extract morphological features from a single binary segmentation mask.

    Args:
        mask_path: Path to the mask image file.
        image_shape: Optional (H, W) of the original colonoscopy image.

    Returns:
        List of per-polyp feature dicts (or None if no polyp region is found).
    """
    mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if mask_bgr is None:
        return None

    gray = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    H, W = binary.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return None

    polyps = []
    img_area = float(H * W)
    for polyp_id in range(1, num_labels):
        region = (labels == polyp_id).astype(np.uint8)
        area = int(stats[polyp_id, cv2.CC_STAT_AREA])
        if area < 30:
            continue

        x, y, w, h, _ = cv2.boundingRect(region)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(cnt, True))

        eps = 0.02 * perimeter
        approx = cv2.approxPolyDP(cnt, eps, True)
        approx_len = float(cv2.arcLength(approx, True)) or 1.0
        roughness = perimeter / approx_len

        circularity = (4 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
        aspect_ratio = float(w) / float(h) if h > 0 else 0.0
        area_ratio = area / img_area

        cx_norm = (x + w / 2.0) / W
        cy_norm = (y + h / 2.0) / H
        cx_px = int(x + w / 2.0)
        cy_px = int(y + h / 2.0)

        polyps.append({
            "polyp_id": len(polyps) + 1,
            "size_category": _size_category(area_ratio),
            "size_area_ratio": round(area_ratio, 4),
            "size_width": int(w),
            "size_height": int(h),
            "boundary_perimeter": round(perimeter, 2),
            "boundary_roughness": round(roughness, 4),
            "boundary_description": _boundary_description(roughness),
            "location_position": _relative_position(cx_norm, cy_norm),
            "location_center_x": cx_px,
            "location_center_y": cy_px,
            "circularity": round(circularity, 4),
            "aspect_ratio": round(aspect_ratio, 4),
            "shape": _shape_name(circularity, aspect_ratio),
        })

    if not polyps:
        return None
    return polyps


def build_summary(polyps: list) -> str:
    """Compose a single-paragraph clinical case report for a case."""
    n = len(polyps)
    size_dist = {"small": 0, "medium": 0, "large": 0}
    for p in polyps:
        size_dist[p["size_category"]] += 1
    size_str = ", ".join(f"{v} {k}" for k, v in size_dist.items() if v > 0)

    # Overall boundary summary
    boundaries = [p["boundary_description"] for p in polyps]
    if all(b == "smooth and well-defined" for b in boundaries):
        bnd_str = "all polyps have smooth and well-defined boundaries"
    elif all("irregular" in b or "serrated" in b for b in boundaries):
        bnd_str = "all polyps show irregular or serrated boundaries"
    else:
        bnd_str = "polyps have mixed boundary characteristics"

    # Per-polyp detail, woven into one flowing sentence each
    polyp_parts = []
    for p in polyps:
        parts = [
            f"Polyp {p['polyp_id']} is a {p['size_category']} lesion "
            f"({p['size_width']}x{p['size_height']} px, area ratio {p['size_area_ratio']}) "
            f"with a {p['boundary_description']} boundary "
            f"(perimeter {p['boundary_perimeter']}, roughness {p['boundary_roughness']}"
        ]
        # Only include circularity/shape if available (absent when sourced from xlsx)
        if "circularity" in p:
            parts[0] += f", circularity {p['circularity']}"
        parts[0] += ")"
        if "shape" in p:
            parts.append(f"{p['shape']} shape")
        parts.append(f"located at the {p['location_position']} region of the image")
        polyp_parts.append(", ".join(parts))
    polyp_text = "; ".join(polyp_parts)

    return (f"A total of {n} polyp(s) were detected in this colonoscopy image, "
            f"with a size distribution of {size_str}. Overall, {bnd_str}. "
            f"{polyp_text}. "
            f"Clinical correlation and pathological examination are recommended "
            f"for definitive diagnosis.")


def process_directory(masks_dir: Path) -> list:
    """Iterate over all mask images and build case records."""
    masks = sorted([p for p in masks_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    cases = []
    for mp in masks:
        polyps = analyze_mask(mp)
        if polyps is None:
            print(f"[WARN] No polyp region in {mp.name}, skipped.")
            continue
        summary = build_summary(polyps)
        cases.append({
            "case_id": mp.stem,
            "polyp_count": len(polyps),
            "summary": summary,
            "polyps": polyps,
        })
    return cases


# ---------------------------------------------------------------------------
# SFT dataset preparation (merged from prepare_sft_dataset.py)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a medical vision-language assistant specialized in colonoscopy "
    "polyp diagnosis. Given the colonoscopy image and structured boundary "
    "prompts extracted from the segmentation mask, produce a concise clinical "
    "case description covering polyp count, size category, boundary "
    "characteristics, surface texture, and spatial localization."
)


def build_boundary_prompt(polyps: list) -> str:
    """Render the per-polyp morphological features as a natural-language prompt."""
    lines = []
    for p in polyps:
        seg = [
            f"- Polyp #{p['polyp_id']}: "
            f"size_category={p['size_category']} "
            f"(area_ratio={p['size_area_ratio']}, {p['size_width']}x{p['size_height']} px); "
            f"boundary: perimeter={p['boundary_perimeter']}, "
            f"roughness={p['boundary_roughness']} ({p['boundary_description']}); "
        ]
        # Only include shape fields if available (absent when sourced from xlsx)
        shape_parts = []
        if "circularity" in p:
            shape_parts.append(f"circularity={p['circularity']}")
        if "aspect_ratio" in p:
            shape_parts.append(f"aspect_ratio={p['aspect_ratio']}")
        if "shape" in p:
            shape_parts.append(f"shape={p['shape']}")
        if shape_parts:
            seg.append("shape: " + ", ".join(shape_parts) + "; ")
        seg.append(
            f"location: {p['location_position']} "
            f"(center={p['location_center_x']},{p['location_center_y']})."
        )
        lines.append("".join(seg))
    return "Boundary prompts:\n" + "\n".join(lines)


def resolve_image_path(case_id: str, images_dir: Path) -> str | None:
    """Find the image file (jpg/png) matching case_id in images_dir."""
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        candidate = images_dir / f"{case_id}{ext}"
        if candidate.exists():
            return str(candidate)
    return None


def prepare_sft(reports_path: Path, images_dir: Path,
                output: str, val_output: str, val_ratio: float,
                seed: int, allow_missing_images: bool):
    """Convert case_reports.json + images into Qwen2-VL SFT JSONL."""
    random.seed(seed)

    if not reports_path.exists():
        raise FileNotFoundError(f"Reports file not found: {reports_path}")

    data = json.loads(reports_path.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) and "cases" in data else data

    samples = []
    missing = 0
    for case in cases:
        case_id = case["case_id"]
        polyps = case.get("polyps", [])
        if not polyps:
            continue

        img_path = resolve_image_path(case_id, images_dir)
        if img_path is None:
            missing += 1
            if not allow_missing_images:
                continue
            img_path = f"images/{case_id}.jpg"

        boundary_prompt = build_boundary_prompt(polyps)
        target_text = build_summary(polyps)  # single source of truth

        user_content = (
            "<|image|>\n"
            "Analyze the colonoscopy image using the following boundary prompts "
            "and provide a structured clinical description.\n\n"
            f"{boundary_prompt}"
        )

        samples.append({
            "image": img_path,
            "case_id": case_id,
            "conversations": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": target_text},
            ],
        })

    if not samples:
        raise RuntimeError("No samples produced. Check case_reports.json / images dir.")

    random.shuffle(samples)
    n_val = max(1, int(len(samples) * val_ratio))
    val = samples[:n_val]
    train = samples[n_val:]

    Path(output).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in train) + "\n",
        encoding="utf-8")
    Path(val_output).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in val) + "\n",
        encoding="utf-8")

    print(f"[OK] Train: {len(train)} -> {output}")
    print(f"[OK] Val  : {len(val)} -> {val_output}")
    print(f"     Total cases: {len(samples)} | missing images: {missing}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="BPNet case report generation & SFT dataset preparation")
    parser.add_argument("--mode", default="report", choices=["report", "sft"],
                        help="report: generate case reports from masks; "
                             "sft: prepare SFT dataset from case_reports.json")

    # report mode args
    parser.add_argument("--masks_dir", "-m", default="masks",
                        help="Directory of polyp segmentation masks (report mode)")
    parser.add_argument("--output", "-o", default="case_reports.json",
                        help="Output JSON path (report mode)")
    parser.add_argument("--simplified", default="case_reports_simplified.json",
                        help="Simplified JSON output path (report mode)")

    # sft mode args
    parser.add_argument("--reports", "-r", default="case_reports.json",
                        help="Input case reports JSON (sft mode)")
    parser.add_argument("--images", "-i", default="images",
                        help="Directory of colonoscopy images (sft mode)")
    parser.add_argument("--train_output", default="sft_train.jsonl",
                        help="Output train JSONL path (sft mode)")
    parser.add_argument("--val_output", default="sft_val.jsonl",
                        help="Output validation JSONL path (sft mode)")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Validation split ratio (sft mode, default: 0.1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_missing_images", action="store_true",
                        help="Keep samples even if image file missing (sft mode)")
    args = parser.parse_args()

    if args.mode == "report":
        # --- Mode 1: generate case reports from masks ---
        masks_dir = Path(args.masks_dir).resolve()
        if not masks_dir.exists():
            raise FileNotFoundError(
                f"Masks directory not found: {masks_dir}. "
                f"Place Kvasir-SEG masks there or pass --masks_dir.")

        print(f"[INFO] Processing masks in {masks_dir} ...")
        cases = process_directory(masks_dir)
        print(f"[OK] {len(cases)} cases generated.")

        out = {
            "meta": {
                "source": str(masks_dir),
                "num_cases": len(cases),
                "num_polyps": sum(c["polyp_count"] for c in cases),
            },
            "cases": cases,
        }
        Path(args.output).write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Wrote {args.output}")

        simplified = [
            {"case_id": c["case_id"], "polyp_count": c["polyp_count"],
             "summary": c["summary"]}
            for c in cases
        ]
        Path(args.simplified).write_text(
            json.dumps(simplified, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Wrote {args.simplified}")

    elif args.mode == "sft":
        # --- Mode 2: prepare SFT dataset ---
        prepare_sft(
            reports_path=Path(args.reports),
            images_dir=Path(args.images),
            output=args.train_output,
            val_output=args.val_output,
            val_ratio=args.val_ratio,
            seed=args.seed,
            allow_missing_images=args.allow_missing_images,
        )


if __name__ == "__main__":
    main()
