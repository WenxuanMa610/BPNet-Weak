# Qwen2-VL-2B 模型文件清单

> 模型来源：HuggingFace `Qwen/Qwen2-VL-2B`
> 仓库地址：https://huggingface.co/Qwen/Qwen2-VL-2B
> 查询时间：2026-07-31

## 文件列表（共 14 个文件）

| 序号 | 文件名 | 大小 | 类别 | 说明 |
|------|--------|------|------|------|
| 1 | `.gitattributes` | 1.5 KB | 元数据 | Git LFS 配置，标记大文件追踪规则 |
| 2 | `LICENSE` | 11.3 KB | 许可证 | 模型使用许可协议 |
| 3 | `README.md` | 3.4 KB | 文档 | 模型说明文档 |
| 4 | `chat_template.json` | 418 B | 配置 | 对话模板（chat template）定义 |
| 5 | `config.json` | 1.2 KB | 配置 | **模型主配置**：架构、隐藏层维度、层数等 |
| 6 | `generation_config.json` | 243 B | 配置 | 生成参数：temperature、top_p、top_k 等 |
| 7 | `merges.txt` | 1.67 MB | 分词器 | BPE 合并规则表 |
| 8 | `model-00001-of-00002.safetensors` | **3.99 GB** | 权重 | 模型权重分片 1/2（大文件） |
| 9 | `model-00002-of-00002.safetensors` | **429.4 MB** | 权重 | 模型权重分片 2/2（大文件） |
| 10 | `model.safetensors.index.json` | 56.4 KB | 权重索引 | 权重参数名 → 分片文件的映射表 |
| 11 | `preprocessor_config.json` | 347 B | 配置 | 图像预处理器配置（分辨率、归一化等） |
| 12 | `tokenizer.json` | 7.03 MB | 分词器 | 完整分词器数据（含词表 + 合并规则） |
| 13 | `tokenizer_config.json` | 3.6 KB | 配置 | 分词器配置：special tokens、padding 等 |
| 14 | `vocab.json` | 2.78 MB | 分词器 | 词表映射（token → ID） |

## 文件分类汇总

### 配置文件（小文件，可单独下载）
| 文件 | 大小 |
|------|------|
| `.gitattributes` | 1.5 KB |
| `LICENSE` | 11.3 KB |
| `README.md` | 3.4 KB |
| `chat_template.json` | 418 B |
| `config.json` | 1.2 KB |
| `generation_config.json` | 243 B |
| `model.safetensors.index.json` | 56.4 KB |
| `preprocessor_config.json` | 347 B |
| `tokenizer_config.json` | 3.6 KB |
| **小计** | **~77 KB** |

### 分词器文件
| 文件 | 大小 |
|------|------|
| `merges.txt` | 1.67 MB |
| `tokenizer.json` | 7.03 MB |
| `vocab.json` | 2.78 MB |
| **小计** | **~11.5 MB** |

### 权重文件（大文件，需 LFS 下载）
| 文件 | 大小 |
|------|------|
| `model-00001-of-00002.safetensors` | 3.99 GB |
| `model-00002-of-00002.safetensors` | 429.4 MB |
| **小计** | **~4.42 GB** |

### 总计
- 文件数：14
- 总大小：**约 4.43 GB**

## 各文件作用说明

### 1. `config.json` — 模型主配置
定义 Qwen2-VL-2B 的完整架构参数：
- 模型类型：`qwen2_vl`
- 视觉编码器（Vision Transformer）配置
- 语言模型配置（隐藏层维度、注意力头数、层数）
- 词表大小、最大位置编码等

### 2. `generation_config.json` — 生成配置
控制推理时的生成行为：
- `temperature`：采样温度
- `top_p`：核采样阈值
- `top_k`：top-k 采样
- `do_sample`：是否随机采样

### 3. `preprocessor_config.json` — 图像预处理器
定义视觉输入的预处理流程：
- 图像最小/最大像素数
- 归一化均值和方差
- 是否中心裁剪

### 4. `tokenizer_config.json` — 分词器配置
- 特殊 token 定义（`<|im_start|>`、`<|im_end|>`、`<|vision_start|>` 等）
- padding token
- chat template 字符串
- 模型最大输入长度

### 5. `tokenizer.json` — 完整分词器
HuggingFace fast tokenizer 的完整序列化数据，包含词表和合并规则，可直接用 `AutoTokenizer.from_pretrained()` 加载。

### 6. `vocab.json` + `merges.txt` — BPE 词表
- `vocab.json`：token 字符串到 ID 的映射
- `merges.txt`：BPE 合并规则，按优先级排序

### 7. `chat_template.json` — 对话模板
定义多轮对话的格式化模板，Qwen2-VL 使用 `<|im_start|>` / `<|im_end|>` 标记。

### 8. `model.safetensors.index.json` — 权重索引
将每个参数名映射到对应的分片文件，用于加载时定位权重。

### 9. `model-0000X-of-00002.safetensors` — 模型权重
safetensors 格式的模型权重，分为 2 个分片。包含：
- 视觉编码器权重（ViT）
- 视觉-语言适配器权重
- 语言模型权重（Qwen2 LLM）

## 下载方式

```bash
# 方式一：下载全部文件（含权重，约 4.43 GB）
python download_qwen_model.py --model Qwen/Qwen2-VL-2B --dir ./models

# 方式二：仅下载配置文件（跳过权重，约 11.5 MB）
python download_qwen_configs.py --model Qwen/Qwen2-VL-2B --dir ./models/Qwen2-VL-2B

# 方式三：使用镜像（国内加速）
python download_qwen_model.py --mirror
python download_qwen_configs.py --mirror
```

## 加载方式

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# 加载模型（需要权重文件）
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "./models/Qwen2-VL-2B",
    torch_dtype="auto",
    device_map="auto",
)

# 加载处理器（仅需配置 + 分词器文件）
processor = AutoProcessor.from_pretrained("./models/Qwen2-VL-2B")
```
