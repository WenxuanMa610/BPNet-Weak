# Qwen2-VL-7B-Instruct 模型文件清单

> 模型来源：HuggingFace `Qwen/Qwen2-VL-7B-Instruct`
> 仓库地址：https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct
> 查询时间：2026-07-31
>
> 注：`Qwen/Qwen2.5-VL-7B` 为 gated repo（需授权），此处使用公开可访问的 `Qwen2-VL-7B-Instruct`，文件结构与 7B 系列一致。

## 文件列表（共 17 个文件）

| 序号 | 文件名 | 大小 | 类别 | 说明 |
|------|--------|------|------|------|
| 1 | `.gitattributes` | 1.5 KB | 元数据 | Git LFS 配置 |
| 2 | `LICENSE` | 11.3 KB | 许可证 | 模型使用许可协议 |
| 3 | `README.md` | 17.7 KB | 文档 | 模型说明文档 |
| 4 | `chat_template.json` | 1.0 KB | 配置 | 对话模板定义 |
| 5 | `config.json` | 1.2 KB | 配置 | **模型主配置**：架构、隐藏层维度、层数等 |
| 6 | `generation_config.json` | 244 B | 配置 | 生成参数 |
| 7 | `merges.txt` | 1.67 MB | 分词器 | BPE 合并规则表 |
| 8 | `model-00001-of-00005.safetensors` | **3.90 GB** | 权重 | 模型权重分片 1/5 |
| 9 | `model-00002-of-00005.safetensors` | **3.86 GB** | 权重 | 模型权重分片 2/5 |
| 10 | `model-00003-of-00005.safetensors` | **3.86 GB** | 权重 | 模型权重分片 3/5 |
| 11 | `model-00004-of-00005.safetensors` | **3.86 GB** | 权重 | 模型权重分片 4/5 |
| 12 | `model-00005-of-00005.safetensors` | **1.09 GB** | 权重 | 模型权重分片 5/5 |
| 13 | `model.safetensors.index.json` | 56.5 KB | 权重索引 | 参数名 → 分片文件映射 |
| 14 | `preprocessor_config.json` | 347 B | 配置 | 图像预处理器配置 |
| 15 | `tokenizer.json` | 7.03 MB | 分词器 | 完整分词器数据 |
| 16 | `tokenizer_config.json` | 4.2 KB | 配置 | 分词器配置 |
| 17 | `vocab.json` | 2.78 MB | 分词器 | 词表映射 |

## 文件分类汇总

### 配置文件（小文件）
| 文件 | 大小 |
|------|------|
| `.gitattributes` | 1.5 KB |
| `LICENSE` | 11.3 KB |
| `README.md` | 17.7 KB |
| `chat_template.json` | 1.0 KB |
| `config.json` | 1.2 KB |
| `generation_config.json` | 244 B |
| `model.safetensors.index.json` | 56.5 KB |
| `preprocessor_config.json` | 347 B |
| `tokenizer_config.json` | 4.2 KB |
| **小计** | **~93 KB** |

### 分词器文件
| 文件 | 大小 |
|------|------|
| `merges.txt` | 1.67 MB |
| `tokenizer.json` | 7.03 MB |
| `vocab.json` | 2.78 MB |
| **小计** | **~11.5 MB** |

### 权重文件（大文件）
| 文件 | 大小 |
|------|------|
| `model-00001-of-00005.safetensors` | 3.90 GB |
| `model-00002-of-00005.safetensors` | 3.86 GB |
| `model-00003-of-00005.safetensors` | 3.86 GB |
| `model-00004-of-00005.safetensors` | 3.86 GB |
| `model-00005-of-00005.safetensors` | 1.09 GB |
| **小计** | **~16.58 GB** |

### 总计
- 文件数：17
- 总大小：**约 16.59 GB**

## 与 Qwen2-VL-2B 的对比

| 项目 | Qwen2-VL-2B | Qwen2-VL-7B-Instruct |
|------|-------------|----------------------|
| 文件数 | 14 | 17 |
| 权重分片数 | 2 | 5 |
| 权重大小 | 4.42 GB | 16.58 GB |
| 配置+分词器 | ~11.5 MB | ~11.6 MB |
| 总大小 | 4.43 GB | 16.59 GB |
| 单分片最大 | 3.99 GB | 3.90 GB |

> 两者配置/分词器文件几乎相同（~11.5 MB），差异主要在权重分片数量与总大小。

## 各文件作用说明

### `config.json` — 模型主配置
定义 Qwen2-VL-7B 的完整架构参数：
- 模型类型：`qwen2_vl`
- 视觉编码器（Vision Transformer）配置：hidden_size、num_hidden_layers、patch_size
- 语言模型配置：隐藏层维度 3584（7B）vs 1536（2B）、注意力头数、层数 28（7B）vs 28（2B）
- 词表大小、最大位置编码等

### `generation_config.json` — 生成配置
- `temperature`：采样温度
- `top_p`：核采样阈值
- `top_k`：top-k 采样
- `do_sample`：是否随机采样

### `preprocessor_config.json` — 图像预处理器
- 图像最小/最大像素数
- 归一化均值和方差
- 是否中心裁剪

### `tokenizer_config.json` — 分词器配置
- 特殊 token 定义（`<|im_start|>`、`<|im_end|>`、`<|vision_start|>` 等）
- padding token
- chat template 字符串
- 模型最大输入长度

### `tokenizer.json` — 完整分词器
HuggingFace fast tokenizer 的完整序列化数据。

### `vocab.json` + `merges.txt` — BPE 词表
- `vocab.json`：token 字符串到 ID 的映射
- `merges.txt`：BPE 合并规则

### `chat_template.json` — 对话模板
Qwen2-VL 使用 `<|im_start|>` / `<|im_end|>` 标记的多轮对话格式。

### `model.safetensors.index.json` — 权重索引
将每个参数名映射到对应的分片文件（7B 有 5 个分片，索引文件用于加载时定位）。

### `model-0000X-of-00005.safetensors` — 模型权重
safetensors 格式，分 5 个分片存储，包含：
- 视觉编码器权重（ViT）
- 视觉-语言适配器权重
- 语言模型权重（Qwen2 LLM，7B 参数）

## 下载方式

```bash
# 下载全部文件（含权重，约 16.59 GB）
python download_qwen_model.py --model Qwen/Qwen2-VL-7B-Instruct --dir ./models

# 仅下载配置文件（跳过权重，约 11.6 MB）
python download_qwen_configs.py --model Qwen/Qwen2-VL-7B-Instruct --dir ./models/Qwen2-VL-7B-Instruct

# 使用镜像（国内加速）
python download_qwen_model.py --model Qwen/Qwen2-VL-7B-Instruct --mirror
```

## 加载方式

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# 加载模型（需要权重文件，7B 建议用 4-bit 量化）
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "./models/Qwen2-VL-7B-Instruct",
    torch_dtype="auto",
    device_map="auto",
)

# 加载处理器（仅需配置 + 分词器文件）
processor = AutoProcessor.from_pretrained("./models/Qwen2-VL-7B-Instruct")
```

## 显存需求参考

| 精度 | 显存需求 | 适用场景 |
|------|----------|----------|
| fp32 | ~28 GB | 训练 / 精度敏感 |
| bf16/fp16 | ~16 GB | 推理 |
| 8-bit | ~10 GB | 低显存推理 |
| 4-bit (QLoRA) | ~8 GB | 微调 / 极低显存推理 |
