"""
Inference & evaluation for the BPNet fine-tuned Qwen2-VL model.

Loads the base Qwen2-VL model + a LoRA adapter and runs generation on a set
of test (image, boundary-prompt) samples. Computes Count Accuracy, Size
Accuracy, Boundary Accuracy, BLEU-4, and ROUGE-L against the gold target.

Usage:
    python inference_qwen2vl.py \
        --model_path ./models/Qwen2-VL-2B \
        --adapter_path ./output/qwen2vl-2b-lora/final \
        --val sft_val.jsonl \
        --output_json eval_predictions.json
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def bleu(refs, hyp, max_n=4):
    """Sentence-level BLEU-4 with uniform weights (no smoothing fallback)."""
    hyp_tokens = hyp.split()
    if not hyp_tokens:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        hyp_ngrams = Counter(_ngrams(hyp_tokens, n))
        ref_ngrams = Counter()
        for r in refs:
            ref_ngrams.update(_ngrams(r.split(), n))
        overlap = sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
        total = max(sum(hyp_ngrams.values()), 1e-9)
        precisions.append(overlap / total)
    if min(precisions) == 0:
        return 0.0
    bp = 1.0 if len(hyp_tokens) > len(refs[0].split()) else \
        math.exp(1 - len(refs[0].split()) / max(len(hyp_tokens), 1))
    log_p = sum(math.log(p) for p in precisions) / max_n
    return bp * math.exp(log_p)


def rouge_l(ref, hyp):
    """Sentence-level ROUGE-L (F1 of longest common subsequence)."""
    ref_tokens = ref.split()
    hyp_tokens = hyp.split()
    if not ref_tokens or not hyp_tokens:
        return 0.0
    # LCS length via DP
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    p = lcs / n
    r = lcs / m
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------------------
# Accuracy helpers (count / size / boundary)
# ---------------------------------------------------------------------------

COUNT_RE = re.compile(r"(\d+)\s*polyp", re.IGNORECASE)
SIZE_RE = re.compile(r"(\d+)\s+(small|medium|large)", re.IGNORECASE)
BOUNDARY_MAP = {
    "smooth": "smooth and well-defined",
    "irregular": "slightly irregular",
    "serrated": "serrated or indented",
}


def extract_count(text: str) -> int:
    m = COUNT_RE.search(text)
    return int(m.group(1)) if m else 0


def extract_size_counts(text: str) -> Counter:
    out = Counter()
    for n, cat in SIZE_RE.findall(text):
        out[cat.lower()] += int(n)
    return out


def extract_boundary(text: str) -> str:
    t = text.lower()
    if "serrated" in t:
        return "serrated or indented"
    if "irregular" in t:
        return "slightly irregular"
    if "smooth" in t or "well-defined" in t:
        return "smooth and well-defined"
    return "unknown"


def gold_boundary(polyps: list) -> str:
    descs = {p["boundary_description"] for p in polyps}
    if descs == {"smooth and well-defined"}:
        return "smooth and well-defined"
    if any("serrated" in d for d in descs):
        return "serrated or indented"
    if any("irregular" in d for d in descs):
        return "slightly irregular"
    return "smooth and well-defined"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def build_messages(image_path: str, user_prompt: str, system_prompt: str):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": user_prompt},
        ]},
    ]


def generate(model, processor, messages, max_new_tokens=256,
             do_sample=False, device="cuda"):
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    if process_vision_info is not None:
        image_inputs, video_inputs = process_vision_info(messages)
    else:
        from PIL import Image
        image_inputs, video_inputs = None, None
        for m in messages:
            if isinstance(m["content"], list):
                for c in m["content"]:
                    if c.get("type") == "image" and c.get("image"):
                        try:
                            image_inputs = [Image.open(c["image"]).convert("RGB")]
                        except Exception:
                            pass

    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=do_sample)
    # Strip the prompt
    gen = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(gen, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a medical vision-language assistant specialized in colonoscopy "
    "polyp diagnosis. Given the colonoscopy image and structured boundary "
    "prompts, produce a concise clinical case description."
)


def main():
    parser = argparse.ArgumentParser(description="Inference & eval for Qwen2-VL BPNet")
    parser.add_argument("--model_path", "-m", required=True, help="Base Qwen2-VL path")
    parser.add_argument("--adapter_path", "-a", default=None,
                        help="LoRA adapter path (skip to evaluate base model)")
    parser.add_argument("--val", required=True, help="Validation JSONL")
    parser.add_argument("--image_root", default="")
    parser.add_argument("--output_json", default="eval_predictions.json")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit number of samples (0 = all)")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.bf16 and device == "cuda" else torch.float32

    print(f"[INFO] Loading base model: {args.model_path}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, device_map="auto" if device == "cuda" else None)
    processor = AutoProcessor.from_pretrained(args.model_path)

    if args.adapter_path:
        print(f"[INFO] Loading LoRA adapter: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()  # merge for faster inference

    model.eval()

    # Load val set
    samples = []
    with open(args.val, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if args.limit > 0:
        samples = samples[: args.limit]
    print(f"[INFO] Evaluating {len(samples)} samples")

    records = []
    n_count_ok = n_size_ok = n_bnd_ok = 0
    bleus, rouges = [], []

    for i, s in enumerate(samples):
        img = s["image"]
        p = Path(img)
        if not p.is_absolute() and args.image_root:
            p = Path(args.image_root) / img
        img = str(p) if p.exists() else img

        user_prompt = ""
        for turn in s["conversations"]:
            if turn["role"] == "user":
                user_prompt = turn["content"].replace("<|image|>", "").strip()
                break
        gold = next(t["content"] for t in s["conversations"]
                    if t["role"] == "assistant")

        # gold structured fields
        gold_count = extract_count(gold)
        gold_size = extract_size_counts(gold)
        # Use polyps summary line for boundary gold
        gold_bnd = extract_boundary(gold)

        messages = build_messages(img, user_prompt, SYSTEM_PROMPT)
        try:
            pred = generate(model, processor, messages,
                            max_new_tokens=args.max_new_tokens, device=device)
        except Exception as e:
            pred = ""
            print(f"[WARN] sample {i} failed: {e}")

        pred_count = extract_count(pred)
        pred_size = extract_size_counts(pred)
        pred_bnd = extract_boundary(pred)

        if pred_count == gold_count:
            n_count_ok += 1
        if pred_size == gold_size:
            n_size_ok += 1
        if pred_bnd == gold_bnd:
            n_bnd_ok += 1
        bleus.append(bleu([gold], pred))
        rouges.append(rouge_l(gold, pred))

        records.append({
            "case_id": s.get("case_id", i),
            "gold": gold,
            "pred": pred,
            "count_ok": pred_count == gold_count,
            "size_ok": pred_size == gold_size,
            "bnd_ok": pred_bnd == gold_bnd,
        })
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(samples)}] count={n_count_ok}/{i+1} "
                  f"size={n_size_ok}/{i+1} bnd={n_bnd_ok}/{i+1}")

    n = max(len(records), 1)
    summary = {
        "num_samples": len(records),
        "count_acc": round(n_count_ok / n, 4),
        "size_acc": round(n_size_ok / n, 4),
        "boundary_acc": round(n_bnd_ok / n, 4),
        "bleu4": round(sum(bleus) / n, 4),
        "rouge_l": round(sum(rouges) / n, 4),
        "adapter_path": args.adapter_path,
        "model_path": args.model_path,
    }
    Path(args.output_json).write_text(
        json.dumps({"summary": summary, "records": records},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== Evaluation Summary =====")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\n[OK] Predictions written to {args.output_json}")


if __name__ == "__main__":
    main()
