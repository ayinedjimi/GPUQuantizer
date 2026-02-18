<div align="center">

# GPUQuantizer

**LLM Quantization & Benchmarking on GPU**

*Quantification et benchmark de modeles LLM sur GPU*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![RTX 3090](https://img.shields.io/badge/GPU-RTX%203090%2024GB-76B900?logo=nvidia)](https://nvidia.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-AYI--NEDJIMI-FFD21E?logo=huggingface)](https://huggingface.co/AYI-NEDJIMI)

**Author / Auteur** : [Ayi NEDJIMI](https://ayinedjimi-consultants.fr) | [contact@ayinedjimi-consultants.fr](mailto:contact@ayinedjimi-consultants.fr)

---

[English](#english) | [Francais](#francais)

</div>

---

## English

### Overview

**GPUQuantizer** is a comprehensive toolkit for quantizing, benchmarking, and converting large language models on NVIDIA GPUs. It supports all major quantization formats and provides detailed performance analysis.

### Supported Quantization Formats

| Format | Bits | Engine | Quality | Speed | Size Reduction |
|--------|------|--------|---------|-------|----------------|
| `Q4_K_M` | 4.5 | GGUF/llama.cpp | Good | Very Fast | ~70% |
| `Q5_K_M` | 5.5 | GGUF/llama.cpp | Very Good | Fast | ~60% |
| `Q8_0` | 8 | GGUF/llama.cpp | Excellent | Moderate | ~45% |
| `gptq-4bit` | 4 | AutoGPTQ | Good | Fast | ~75% |
| `gptq-8bit` | 8 | AutoGPTQ | Excellent | Moderate | ~50% |
| `awq-4bit` | 4 | AutoAWQ | Very Good | Fast | ~75% |
| `bnb-nf4` | 4 | bitsandbytes | Good | Fast | ~75% |
| `bnb-int8` | 8 | bitsandbytes | Very Good | Moderate | ~50% |

### Architecture

```
+------------------------------------------------------------------+
|                       GPUQuantizer                                |
|                                                                   |
|  +------------------+    +-------------------+    +-------------+ |
|  | Quantization     |    | Benchmark Runner  |    | Model       | |
|  | Engine           |    |                   |    | Converter   | |
|  |                  |    | - tokens/sec      |    |             | |
|  | - GGUF (Q4-Q8)   |    | - latency P50/95  |    | - HF->GGUF | |
|  | - GPTQ (4/8bit)  |    | - peak VRAM       |    | - ST->bin  | |
|  | - AWQ  (4bit)    |    | - perplexity      |    | - Download  | |
|  | - bnb  (NF4/INT8)|    | - HTML reports    |    | - Upload   | |
|  +------------------+    +-------------------+    +-------------+ |
|           |                       |                      |        |
|           v                       v                      v        |
|  +----------------------------------------------------------+    |
|  |              GPU Monitor (pynvml)                         |    |
|  |  VRAM | Temperature | Power | Utilization | Fan Speed     |    |
|  +----------------------------------------------------------+    |
+------------------------------------------------------------------+
```

### Benchmarks (RTX 3090 24GB)

| Model (7B) | Format | Size | Tokens/s | VRAM | Perplexity |
|------------|--------|------|----------|------|------------|
| Llama-2-7B | FP16 | 13.5 GB | 32 | 14.2 GB | 5.47 |
| Llama-2-7B | Q4_K_M | 3.8 GB | 78 | 5.1 GB | 5.68 |
| Llama-2-7B | Q5_K_M | 4.7 GB | 65 | 6.0 GB | 5.53 |
| Llama-2-7B | GPTQ-4bit | 3.6 GB | 85 | 4.8 GB | 5.72 |
| Llama-2-7B | AWQ-4bit | 3.6 GB | 90 | 4.7 GB | 5.65 |
| Llama-2-7B | NF4 | 3.5 GB | 42 | 4.5 GB | 5.80 |

### Installation

```bash
git clone https://github.com/ayinedjimi/GPUQuantizer.git
cd GPUQuantizer
pip install -e .
```

### Quick Start

**Quantize a model:**
```bash
gpu-quantizer quantize meta-llama/Llama-2-7b-hf \
  -o ./output/llama2-q4 \
  -f Q4_K_M
```

**Benchmark a quantized model:**
```bash
gpu-quantizer benchmark ./output/llama2-q4 \
  --num-runs 20 \
  --report-dir ./reports
```

**Convert formats:**
```bash
# Download from HuggingFace
gpu-quantizer convert download meta-llama/Llama-2-7b-hf -o ./models/llama2

# HuggingFace to GGUF
gpu-quantizer convert hf-to-gguf ./models/llama2 -o ./models/llama2.gguf
```

**GPU information:**
```bash
gpu-quantizer gpu-info
```

### Python API

```python
from gpu_quantizer import QuantizationEngine, BenchmarkRunner
from gpu_quantizer.models import QuantConfig, QuantFormat, BenchmarkConfig

# Quantize
engine = QuantizationEngine(device="cuda:0")
config = QuantConfig(
    model_name_or_path="meta-llama/Llama-2-7b-hf",
    output_dir="./output/llama2-gptq",
    quant_format=QuantFormat.GPTQ_4BIT,
)
result = engine.quantize(config)
print(f"Compression: {result.compression_ratio:.1f}x")

# Benchmark
runner = BenchmarkRunner(device="cuda:0")
bench_config = BenchmarkConfig(model_path="./output/llama2-gptq")
bench_result = runner.run(bench_config)
print(f"Speed: {bench_result.tokens_per_second:.1f} tok/s")

# Generate report
runner.generate_report("./reports")
```

### Tests

```bash
pytest tests/ -v
```

---

## Francais

### Presentation

**GPUQuantizer** est une boite a outils complete pour quantifier, benchmarker et convertir des modeles de langage sur GPU NVIDIA. Il supporte tous les formats majeurs de quantification et fournit une analyse detaillee des performances.

### Installation

```bash
git clone https://github.com/ayinedjimi/GPUQuantizer.git
cd GPUQuantizer
pip install -e .
```

### Utilisation

```bash
# Quantifier un modele
gpu-quantizer quantize meta-llama/Llama-2-7b-hf -o ./sortie/llama2-q4 -f Q4_K_M

# Benchmark
gpu-quantizer benchmark ./sortie/llama2-q4 --num-runs 20

# Information GPU
gpu-quantizer gpu-info
```

---

## Related Projects / Projets lies

Part of the **Ayi NEDJIMI AI/CUDA Toolkit**:

- [KVortex](https://github.com/ayinedjimi/kvortex) - VRAM to RAM offloader for large language models
- [CUDAEmbeddings](https://github.com/ayinedjimi/CUDAEmbeddings) - GPU-accelerated embedding server for RAG
- [VRAMSwapper](https://github.com/ayinedjimi/VRAMSwapper) - Intelligent VRAM/RAM swapping for inference

**Links / Liens** :
- Website: [ayinedjimi-consultants.fr](https://ayinedjimi-consultants.fr)
- HuggingFace: [AYI-NEDJIMI](https://huggingface.co/AYI-NEDJIMI)

---

<div align="center">

**Built with passion by [Ayi NEDJIMI](https://ayinedjimi-consultants.fr)**

*Making LLMs accessible, one quant at a time.*

</div>
