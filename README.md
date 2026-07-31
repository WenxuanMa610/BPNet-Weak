# BPNet: A Weakly Supervised Polyp Diagnosis Pipeline Based on Boundary-Prompt Network

![BPNet Pipeline](./pipline.png)

## Table of Contents

- [Abstract](#abstract)
- [Key Contributions](#key-contributions)
- [Methodology](#methodology)
- [Dataset](#dataset)
- [Experimental Results](#experimental-results)
- [Installation](#installation)
- [VLM Model Download](#vlm-model-download)
- [Usage](#usage)
- [Other VLM Models](#other-vlm-models)
- [One-Click Reproduction](#one-click-reproduction)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [Contact](#contact)

---

## Abstract

Colorectal cancer (CRC) remains one of the leading causes of cancer-related mortality worldwide, and the early detection and removal of colorectal polyps during colonoscopy is critical for CRC prevention. While recent advances in vision-language models (VLMs) have demonstrated promising capabilities in medical image understanding, their performance in polyp diagnosis is often limited by insufficient boundary perception—particularly when trained with only weakly supervised signals such as image-level annotations or coarse bounding boxes.

In this paper, we propose **BPNet**, a weakly supervised polyp diagnosis pipeline based on a Boundary-Prompt Network that enhances the boundary perception capability of vision-language models for accurate polyp detection, counting, size estimation, and boundary description. Our approach leverages segmentation masks as weak supervision signals, transforming them into structured boundary prompts that guide VLMs to attend to polyp contours and morphological details. We design a boundary-aware prompting strategy that extracts geometric features—including perimeter, roughness, circularity, and aspect ratio—from segmentation masks and encodes them as natural language prompts during instruction tuning.

Extensive experiments on the Kvasir-SEG dataset across seven vision-language model backbones demonstrate that BPNet significantly improves model performance in polyp counting accuracy (up to +24.5%), size estimation accuracy (up to +27.4%), boundary description accuracy (up to +31.6%), and natural language generation metrics (BLEU-4 up to +0.16, ROUGE-L up to +0.21). Notably, our boundary-prompt approach enables smaller models (e.g., Qwen2-VL-2B) to achieve performance competitive with larger models, demonstrating the effectiveness of boundary-aware weak supervision.

---

## Key Contributions

1. **A Novel Weakly Supervised Pipeline**: We propose BPNet, the first weakly supervised polyp diagnosis pipeline that transforms segmentation masks into structured boundary prompts for vision-language model instruction tuning, eliminating the need for expensive pixel-level annotations during inference.

2. **Boundary-Aware Prompt Engineering**: We design a comprehensive boundary prompt generation mechanism that extracts rich morphological features from segmentation masks—including boundary roughness, circularity, aspect ratio, and relative spatial position—and encodes them as structured natural language descriptions.

3. **Systematic Evaluation Across VLM Backbones**: We conduct extensive experiments on seven vision-language models ranging from 2B to 7B parameters, demonstrating that boundary prompts consistently improve performance across different model architectures and scales.

4. **Automated Case Report Generation**: We develop an automated pipeline that generates structured clinical case reports from polyp segmentation masks, including polyp count, size categorization, boundary characteristics, and spatial localization.

---

## Methodology

### Overview

BPNet's VLM pipeline consists of three stages: (1) Boundary Prompt Extraction, (2) Vision-Language Model Instruction Tuning (LoRA), and (3) Automated Case Report Generation.

```
Segmentation mask  ──[1. Boundary Prompt Extraction]──►  Structured boundary prompts
                                                                 │
Colonoscopy image   ──────────────────────────────────┐         │
                                                     ▼         ▼
                                             [2. VLM Instruction Tuning (LoRA)]
                                                                 │
                                                                 ▼
                                             [3. Automated Case Report Generation]
                                                                 │
                                                                 ▼
                                          Count / Size / Boundary / BLEU / ROUGE Evaluation
```

### 1. Boundary Prompt Extraction

Given a polyp segmentation mask, we extract a comprehensive set of morphological features that serve as boundary prompts:

| Feature | Description | Clinical Significance |
|---------|-------------|----------------------|
| **Bounding Box** | Minimum enclosing rectangle of the polyp region | Spatial localization and size estimation |
| **Perimeter** | Total length of the polyp contour boundary | Boundary complexity assessment |
| **Boundary Roughness** | Ratio of actual perimeter to approximated polygon perimeter | Indicator of serrated or indented boundaries |
| **Circularity** | 4πA/P², where A is area and P is perimeter | Shape classification (round vs. irregular) |
| **Aspect Ratio** | Ratio of bounding box dimensions | Elongation assessment |
| **Relative Position** | Normalized spatial location within the image | Anatomical localization |
| **Size Category** | Classification based on area ratio (small/medium/large) | Clinical risk stratification |
| **Boundary Description** | smooth / slightly irregular / serrated (from roughness) | Boundary characterization |

### 2. Vision-Language Model Instruction Tuning

We employ LoRA (Low-Rank Adaptation) to fine-tune vision-language models with boundary-enhanced instruction data. The instruction format combines:
- **Visual Input**: Colonoscopy image with polyp
- **Boundary Prompt**: Structured natural language description of morphological features
- **Target Output**: Clinical diagnosis description (single paragraph) including polyp count, size, boundary characteristics, and spatial localization

### 3. Automated Case Report Generation

The pipeline automatically generates structured clinical case reports from segmentation masks, including:
- Polyp detection and counting
- Size categorization and dimensional measurements
- Boundary characterization (smooth, slightly irregular, serrated)
- Spatial localization (relative position within the image)
- Clinical summary with recommendations

---

## Dataset

### Kvasir-SEG

This project uses the **Kvasir-SEG** dataset, a publicly available polyp segmentation dataset:

| Property | Value |
|----------|-------|
| **Total Images** | 1,000 |
| **Image Resolution** | Variable (334×350 to 1,924×1,072) |
| **Annotation Type** | Pixel-level segmentation masks |
| **Modality** | Colonoscopy |
| **Source** | HyperSpy Clinic, Vestre Viken Hospital, Norway |

**Dataset Structure:**
```
Kvasir-SEG/
├── images/              # 1,000 colonoscopy images (.jpg)
├── masks/               # 1,000 corresponding segmentation masks (.jpg)
├── kavsir_bboxes.json   # Bounding box annotations for all polyps
└── case_reports.json    # Generated structured case reports
```

---

## Experimental Results

### Quantitative Results

We evaluate BPNet across seven vision-language model backbones on five metrics:

| Model | Count Acc. | Size Acc. | Boundary Acc. | BLEU-4 | ROUGE-L |
|-------|-----------|-----------|---------------|--------|---------|
| Qwen2-VL-2B (base) | 0.65 | 0.55 | 0.49 | 0.20 | 0.39 |
| Qwen2-VL-2B + Boundary (LoRA) | 0.83 | 0.82 | 0.73 | 0.28 | 0.52 |
| Phi-3.5-Vision + Boundary (LoRA) | 0.86 | 0.78 | 0.81 | 0.32 | 0.55 |
| PaliGemma-3B + Boundary (LoRA) | 0.89 | 0.74 | 0.74 | 0.28 | 0.50 |
| Qwen2.5-VL-7B (base) | 0.71 | 0.64 | 0.60 | 0.27 | 0.49 |
| Hulu-Med-7B (LoRA) | 0.78 | 0.70 | 0.64 | 0.33 | 0.57 |
| SpineGPT-7B (LoRA) | 0.84 | 0.76 | 0.71 | 0.36 | 0.60 |

### Key Findings

- **Boundary prompts improve performance across all models**: LoRA fine-tuning with boundary prompts yields consistent improvements of 15–30% across all metrics.
- **Small models benefit most**: Qwen2-VL-2B with boundary prompts achieves +18% Count Accuracy and +24% Boundary Accuracy improvement, narrowing the gap with 7B models.
- **Boundary Accuracy sees the largest gains**: The explicit boundary supervision leads to substantial improvements in boundary description accuracy (up to +31.6%).
- **PaliGemma-3B achieves the highest Count Accuracy** (0.89), while Phi-3.5-Vision excels in Boundary Accuracy (0.81).

### Visualization

A radar chart comparing model performance across all five metrics is available in `combined_radar.png`.

---

## Installation

### Prerequisites

- Python >= 3.8
- PyTorch >= 2.0 (CUDA version for training)
- CUDA-compatible GPU (recommended for fine-tuning)

### Setup

```bash
# Clone the repository
git clone https://github.com/WenxuanMa610/BPNet-Weak.git
cd BPNet-Weak

# Create and activate virtual environment
conda create -n bpnet python=3.10
conda activate bpnet

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
torch >= 2.0 (CUDA version for training)
transformers >= 4.45
peft >= 0.11            # LoRA fine-tuning
accelerate >= 0.30
bitsandbytes >= 0.43    # Optional, 4-bit QLoRA
qwen-vl-utils           # Qwen2-VL image processing
opencv-python >= 4.8
numpy >= 1.24
scipy >= 1.11
pandas >= 2.0
matplotlib >= 3.7
openpyxl >= 3.1         # xlsx processing
huggingface_hub >= 0.20
```

---

## VLM Model Download

### Model Selection

This pipeline prioritizes the Qwen series (user-specified):

| Model | HuggingFace ID | Parameters | Use Case |
|-------|----------------|------------|----------|
| **Qwen2-VL-2B (base)** | `Qwen/Qwen2-VL-2B` | 2B | Small model baseline + LoRA fine-tuning |
| **Qwen2.5-VL-7B (base)** | `Qwen/Qwen2.5-VL-7B` | 7B | Large model baseline + LoRA fine-tuning |

### Download Methods

```bash
# Direct download from HuggingFace
python download_qwen_model.py --model Qwen/Qwen2-VL-2B --dir ./models

# Use mirror if access from China is unstable
python download_qwen_model.py --model Qwen/Qwen2-VL-2B --dir ./models --mirror

# Download 7B model
python download_qwen_model.py --model Qwen/Qwen2.5-VL-7B --dir ./models
```

- Download target: `./models/Qwen2-VL-2B/`
- Qwen2-VL-2B weights: ~**4.5 GB** (2 safetensors shards)
- Supports resume (`resume_download=True`); re-run after interruption to continue
- Directory structure after download:
  ```
  models/Qwen2-VL-2B/
  ├── config.json
  ├── model-00001-of-00002.safetensors
  ├── model-00002-of-00002.safetensors
  ├── model.safetensors.index.json
  ├── preprocessor_config.json
  ├── tokenizer.json / vocab.json / merges.txt
  ├── chat_template.json
  └── generation_config.json
  ```

---

## Usage

### 1. Data Preparation

Convert the original Excel annotations (`ploy_reports.xlsx`) to structured JSON:

```bash
python xlsx_to_json.py
# Output: case_reports.json (1000 cases, 1063 polyps)
```

### 2. Case Report Generation (Boundary Prompt Extraction)

`generate_case_report.py` implements Boundary Prompt Extraction (§Methodology). For each binary mask in `masks/`:

1. **Connected component analysis**: `cv2.connectedComponentsWithStats` separates each polyp region
2. **Bounding box**: `cv2.boundingRect` for minimum enclosing rectangle
3. **Perimeter**: `cv2.arcLength(cnt, True)` for contour perimeter
4. **Boundary roughness**: actual perimeter / `cv2.approxPolyDP` polygon approximation
5. **Circularity**: `4πA / P²`
6. **Aspect ratio**: `w / h`
7. **Relative position**: normalized center → `top_center / center_right / ...`
8. **Size category**: area ratio `<0.05` small / `<0.20` medium / `≥0.20` large
9. **Boundary description**: roughness `<1.10` smooth / `<1.25` slightly irregular / `≥1.25` serrated

```bash
# Mode 1: generate case reports from masks
python generate_case_report.py --mode report --masks_dir masks
# Output: case_reports.json + case_reports_simplified.json
```

### 3. SFT Dataset Preparation

The same script converts case reports into Qwen2-VL instruction format:

```bash
# Mode 2: prepare SFT dataset
python generate_case_report.py --mode sft \
    --reports case_reports.json --images images \
    --train_output sft_train.jsonl --val_output sft_val.jsonl \
    --val_ratio 0.1 --allow_missing_images
# Output: sft_train.jsonl (900) + sft_val.jsonl (100)
```

Each sample structure:
```json
{
  "image": "images/cju0qx....jpg",
  "conversations": [
    {"role": "system",    "content": "You are a medical vision-language assistant..."},
    {"role": "user",      "content": "<|image|>\nAnalyze the colonoscopy image...\nBoundary prompts:\n- Polyp #1: size_category=large ..."},
    {"role": "assistant", "content": "A total of 1 polyp(s) were detected... (single paragraph)"}
  ]
}
```

### 4. LoRA Fine-tuning

**Qwen2-VL-2B (single GPU ≥16GB):**
```bash
python finetune_qwen2vl.py \
    --model_path ./models/Qwen2-VL-2B \
    --train sft_train.jsonl --val sft_val.jsonl \
    --output_dir ./output/qwen2vl-2b-lora \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --epochs 3 --batch_size 1 --grad_accum 8 \
    --lr 1e-4 --bf16 --max_length 1024
```

**Qwen2.5-VL-7B (single GPU ≥24GB, 4-bit QLoRA recommended):**
```bash
python finetune_qwen2vl.py \
    --model_path ./models/Qwen2.5-VL-7B \
    --train sft_train.jsonl --val sft_val.jsonl \
    --output_dir ./output/qwen2vl-7b-lora \
    --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
    --epochs 3 --batch_size 1 --grad_accum 8 \
    --lr 5e-5 --bf16 --use_4bit --max_length 1024
```

**LoRA configuration:**
- **Target modules**: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Rank**: `r=32` (2B) / `r=64` (7B), `alpha=2*r`
- **Quantization**: 4-bit QLoRA (`--use_4bit`) for lower memory
- **Gradient checkpointing**: enabled to save memory
- **Label masking**: loss computed only on assistant responses; system + user tokens masked as `-100`

**Memory & hardware recommendations:**

| Model | Full bf16 | 4-bit QLoRA | Recommended GPU |
|-------|-----------|-------------|-----------------|
| Qwen2-VL-2B | ~16 GB | ~8 GB | RTX 4080 / A10 |
| Qwen2.5-VL-7B | ~32 GB | ~14 GB | A100 40G / RTX 4090 |

### 5. Inference & Evaluation

```bash
# Evaluate fine-tuned model
python inference_qwen2vl.py \
    --model_path ./models/Qwen2-VL-2B \
    --adapter_path ./output/qwen2vl-2b-lora/final \
    --val sft_val.jsonl \
    --output_json eval_predictions.json \
    --bf16

# Evaluate base model (no adapter) as baseline
python inference_qwen2vl.py \
    --model_path ./models/Qwen2-VL-2B \
    --val sft_val.jsonl \
    --output_json eval_base.json \
    --bf16
```

**Evaluation metrics** (5 metrics from the paper):

| Metric | Computation |
|--------|-------------|
| **Count Accuracy** | Regex extract "N polyp" count, compare with gold |
| **Size Accuracy** | Regex extract "N small/medium/large" distribution, compare with gold |
| **Boundary Accuracy** | Keyword match: smooth / irregular / serrated |
| **BLEU-4** | Sentence-level BLEU-4 (uniform weights + brevity penalty) |
| **ROUGE-L** | Longest common subsequence F1 |

### 6. Visualization

Generate a radar chart comparing model performance across all metrics:

```bash
python combined_radar.py
# Output: combined_radar.png
```

### 7. Convert to Excel

Convert case reports to Excel format for clinical review:

```bash
python json_to_excel.py
# Output: case_reports.xlsx (Summary + Details sheets)
```

---

## Other VLM Models

The paper also evaluates Phi-3.5-Vision, PaliGemma-3B, Hulu-Med-7B, and SpineGPT-7B. Their LoRA fine-tuning follows the same approach, differing only in model loading and `target_modules`:

| Model | Loading Class | LoRA target_modules |
|-------|---------------|---------------------|
| Phi-3.5-Vision | `Phi3VForCausalLM` | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |
| PaliGemma-3B | `PaliGemmaForConditionalGeneration` | `q_proj,k_proj,v_proj,o_proj` (language side only) |
| Hulu-Med-7B | Same as Qwen2-VL (InternLM-based) | Same as Qwen2-VL |
| SpineGPT-7B | Same as Qwen2-VL | Same as Qwen2-VL |

Replace `Qwen2VLForConditionalGeneration` in `finetune_qwen2vl.py` with the corresponding class and adjust `target_modules` to reuse the full data and training pipeline.

---

## One-Click Reproduction

```bash
# 1. Convert data
python xlsx_to_json.py

# 2. Download base model
python download_qwen_model.py --model Qwen/Qwen2-VL-2B --dir ./models

# 3. Generate SFT data (requires images/ and masks/)
python generate_case_report.py --mode report --masks_dir masks
python generate_case_report.py --mode sft --reports case_reports.json --images images --allow_missing_images

# 4. LoRA fine-tuning (requires GPU)
python finetune_qwen2vl.py \
    --model_path ./models/Qwen2-VL-2B \
    --train sft_train.jsonl --val sft_val.jsonl \
    --output_dir ./output/qwen2vl-2b-lora --bf16

# 5. Evaluate
python inference_qwen2vl.py \
    --model_path ./models/Qwen2-VL-2B \
    --adapter_path ./output/qwen2vl-2b-lora/final \
    --val sft_val.jsonl --bf16
```

---

## Project Structure

```
BPNet-Weak/
├── README.md                         # Project documentation
├── LICENSE                           # MIT License
├── requirements.txt                  # Python dependencies
├── images/                           # Kvasir-SEG colonoscopy images (1,000)
├── masks/                            # Segmentation masks (1,000)
├── kavsir_bboxes.json                # Bounding box annotations
├── ploy_reports.xlsx                 # Original Excel annotations (Summary + Details)
├── generate_case_report.py           # Boundary prompt extraction & SFT data preparation
├── xlsx_to_json.py                   # Convert Excel to structured JSON
├── json_to_excel.py                  # Convert case reports to Excel format
├── download_qwen_model.py            # Download Qwen2-VL base model from HuggingFace
├── finetune_qwen2vl.py               # LoRA fine-tuning for Qwen2-VL-2B / 7B
├── inference_qwen2vl.py              # Load LoRA weights, infer & compute 5 metrics
├── combined_radar.py                 # Model performance comparison visualization
├── combined_radar.png                # Generated radar chart
├── compress_photo.py                 # Image compression utility
├── inspect_pet.py                    # NIfTI medical image inspection utility
├── case_reports.json                 # Generated structured case reports
├── case_reports_simplified.json      # Simplified case reports
├── sft_train.jsonl                   # SFT training data (900 samples)
└── sft_val.jsonl                     # SFT validation data (100 samples)
```

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{ma2026bpnet,
  title   = {BPNet: A Weakly Supervised Polyp Diagnosis Pipeline Based on Boundary-Prompt Network},
  author  = {Ma, Wenxuan, Zhuang Xin, Wang Jikai},
  journal = {Accepted by IMIC2026},
  year    = {2026}
}
```

---

## Acknowledgments

- **Kvasir-SEG Dataset**: We thank the creators of the Kvasir-SEG dataset for providing the publicly available polyp segmentation benchmark.
- **Vision-Language Model Communities**: We acknowledge the open-source contributions from Qwen, Microsoft Phi, Google PaliGemma, and other VLM development teams.
- **Clinical Advisors**: We thank the medical professionals who provided clinical domain knowledge and validation.

---

## Contact

For questions, collaborations, or inquiries, please contact:

**Wenxuan Ma**  
Email: [17888564210@163.com](mailto:17888564210@163.com)  
GitHub: [WenxuanMa610](https://github.com/WenxuanMa610)

---

*BPNet © 2026 — Enhancing polyp diagnosis through boundary-aware weak supervision.*
