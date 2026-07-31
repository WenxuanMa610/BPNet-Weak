"""
LoRA fine-tuning for Qwen2-VL on the BPNet boundary-prompt polyp diagnosis task.

Supports both Qwen2-VL-2B and Qwen2.5-VL-7B backbones (and other Qwen2-VL
family models) via the --model_path argument.

Key design:
  - Loads model in 4-bit (bitsandbytes) when CUDA is available, otherwise
    falls back to bf16/fp16 on CPU (training on CPU is extremely slow and
    not recommended; the script will warn and proceed).
  - Applies LoRA to the language-model attention + MLP projections.
  - Custom collator that builds Qwen2-VL chat messages with an image token
    and tokenizes (image + prompt + response) with labels masked on the
    non-assistant tokens.
  - Saves the LoRA adapter to --output_dir; the base model is left untouched.

Prerequisites:
    pip install transformers>=4.45 peft>=0.11 accelerate bitsandbytes qwen-vl-utils

Usage:
    # 2B
    python finetune_qwen2vl.py \
        --model_path ./models/Qwen2-VL-2B \
        --train sft_train.jsonl --val sft_val.jsonl \
        --output_dir ./output/qwen2vl-2b-lora

    # 7B (Qwen2.5-VL-7B)
    python finetune_qwen2vl.py \
        --model_path ./models/Qwen2.5-VL-7B \
        --train sft_train.jsonl --val sft_val.jsonl \
        --output_dir ./output/qwen2vl-7b-lora \
        --lora_r 64 --lora_alpha 128 --bf16
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None  # will fall back to a manual loader


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class SFTExample:
    image: str
    conversations: list


class PolypSFTDataset(Dataset):
    """JSONL dataset where each line has {image, conversations}."""

    def __init__(self, jsonl_path: str, processor: AutoProcessor,
                 max_length: int = 1024, image_root: str = ""):
        self.examples: List[SFTExample] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self.examples.append(SFTExample(
                    image=obj["image"],
                    conversations=obj["conversations"],
                ))
        self.processor = processor
        self.max_length = max_length
        self.image_root = image_root

    def __len__(self):
        return len(self.examples)

    def _resolve_image(self, path: str) -> str:
        p = Path(path)
        if not p.is_absolute() and self.image_root:
            p = Path(self.image_root) / p
        if not p.exists():
            # graceful degradation: skip image if missing
            return None
        return str(p)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Build the chat message list in Qwen2-VL format.
        # The user message must contain an {"type": "image"} content entry.
        messages = []
        for turn in ex.conversations:
            role = turn["role"]
            content = turn["content"]
            if role == "user" and "<|image|>" in content:
                # Replace the placeholder with a proper image content block.
                text = content.replace("<|image|>", "").strip()
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self._resolve_image(ex.image)},
                        {"type": "text", "text": text},
                    ],
                })
            else:
                messages.append({"role": role, "content": content})

        # Apply chat template to obtain full text (without tokenizing yet).
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)

        # Load vision inputs.
        if process_vision_info is not None:
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            image_inputs = self._load_images_manually(messages)
            video_inputs = None

        # Tokenize text + images together.
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Build labels: mask everything except the assistant response.
        input_ids = inputs["input_ids"][0]
        labels = input_ids.clone()

        # Mask system + user tokens; keep only assistant tokens as targets.
        # Heuristic: find the assistant header and mask everything before the
        # assistant response body. We do a simpler mask: set label = -100 for
        # the prefix up to the last assistant turn.
        assistant_marker = "<|im_start|>assistant\n"
        marker_ids = self.processor.tokenizer.encode(
            assistant_marker, add_special_tokens=False)
        # Find the last occurrence of the marker in input_ids.
        marker_len = len(marker_ids)
        start = 0
        last_start = -1
        for i in range(len(input_ids) - marker_len + 1):
            if input_ids[i:i + marker_len].tolist() == marker_ids:
                last_start = i + marker_len
        if last_start >= 0:
            labels[:last_start] = -100
            # Mask the trailing im_end / pad after the assistant response too.
            end_marker = self.processor.tokenizer.encode(
                "<|im_end|>", add_special_tokens=False)
            end_len = len(end_marker)
            for i in range(last_start, len(input_ids) - end_len + 1):
                if input_ids[i:i + end_len].tolist() == end_marker:
                    labels[i + end_len:] = -100
                    break
        else:
            # Fallback: only train on last half of sequence
            labels[: len(input_ids) // 2] = -100

        # Mask pad tokens.
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[input_ids == pad_id] = -100

        item = {k: v[0] for k, v in inputs.items()}
        item["labels"] = labels
        return item

    def _load_images_manually(self, messages):
        """Fallback image loader when qwen_vl_utils is unavailable."""
        from PIL import Image
        images = []
        for m in messages:
            if isinstance(m["content"], list):
                for c in m["content"]:
                    if c.get("type") == "image" and c.get("image"):
                        try:
                            images.append(Image.open(c["image"]).convert("RGB"))
                        except Exception:
                            pass
        return images or None


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

@dataclass
class DataCollator:
    """Identity collator — samples are already padded in __getitem__."""

    def __call__(self, batch):
        keys = batch[0].keys()
        out = {}
        for k in keys:
            tensors = [b[k] for b in batch]
            if isinstance(tensors[0], torch.Tensor):
                out[k] = torch.stack(tensors)
            else:
                out[k] = tensors
        return out


# ---------------------------------------------------------------------------
# Main training entry
# ---------------------------------------------------------------------------

def build_model(model_path: str, use_4bit: bool, bf16: bool, fp16: bool):
    """Load the Qwen2-VL model with optional 4-bit quantization."""
    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)

    kwargs = {"torch_dtype": dtype}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    model.config.use_cache = False

    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    return model


def build_lora_config(r: int, alpha: int, dropout: float) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # Qwen2-VL: target the LLM attention + MLP projections.
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen2-VL for BPNet")
    parser.add_argument("--model_path", "-m", required=True,
                        help="Path or HF id of the base Qwen2-VL model")
    parser.add_argument("--train", required=True, help="Train JSONL")
    parser.add_argument("--val", default=None, help="Validation JSONL")
    parser.add_argument("--output_dir", "-o", default="./output/qwen2vl-lora")
    parser.add_argument("--image_root", default="", help="Prefix for relative image paths")

    # LoRA
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Training
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)

    # Precision / quantization
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--use_4bit", action="store_true",
                        help="4-bit QLoRA (requires CUDA + bitsandbytes)")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[WARN] CUDA not available. Training VLMs on CPU is extremely slow. "
              "Consider using a GPU or running only a tiny subset for sanity check.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Processor / tokenizer ----
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    # Pad on the right so generation works; for training we mask pads anyway.
    processor.tokenizer.padding_side = "right"

    # ---- Model + LoRA ----
    model = build_model(args.model_path, use_4bit=args.use_4bit,
                        bf16=args.bf16, fp16=args.fp16)
    lora_cfg = build_lora_config(args.lora_r, args.lora_alpha, args.lora_dropout)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- Datasets ----
    train_ds = PolypSFTDataset(args.train, processor, args.max_length, args.image_root)
    eval_ds = None
    if args.val:
        eval_ds = PolypSFTDataset(args.val, processor, args.max_length, args.image_root)
    print(f"[INFO] Train samples: {len(train_ds)} | Eval samples: "
          f"{len(eval_ds) if eval_ds else 0}")

    # ---- TrainingArguments ----
    targs = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if eval_ds else "no",
        eval_steps=args.eval_steps if eval_ds else None,
        save_total_limit=3,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=not args.use_4bit,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollator(),
    )

    print("[INFO] Starting training ...")
    trainer.train()

    # Save final adapter + processor
    trainer.save_model(str(output_dir / "final"))
    processor.save_pretrained(str(output_dir / "final"))
    print(f"[OK] LoRA adapter saved to {output_dir / 'final'}")


if __name__ == "__main__":
    main()
