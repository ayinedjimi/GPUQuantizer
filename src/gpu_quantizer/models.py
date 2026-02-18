"""
Pydantic models for GPUQuantizer configuration and results.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QuantFormat(str, Enum):
    """Supported quantization formats."""
    GGUF_Q4_K_M = "Q4_K_M"
    GGUF_Q5_K_M = "Q5_K_M"
    GGUF_Q8_0 = "Q8_0"
    GPTQ_4BIT = "gptq-4bit"
    GPTQ_8BIT = "gptq-8bit"
    AWQ_4BIT = "awq-4bit"
    BNB_NF4 = "bnb-nf4"
    BNB_INT8 = "bnb-int8"


class QuantConfig(BaseModel):
    """Configuration for a quantization run."""
    model_name_or_path: str = Field(description="HuggingFace model ID or local path")
    output_dir: str = Field(description="Output directory for quantized model")
    quant_format: QuantFormat = Field(description="Quantization format")
    group_size: int = Field(default=128, ge=32, le=1024)
    desc_act: bool = Field(default=False, description="Use descending activation order (GPTQ)")
    calibration_samples: int = Field(default=128, ge=8, le=1024)
    calibration_seq_length: int = Field(default=2048, ge=128, le=8192)
    use_triton: bool = Field(default=False)
    device: str = Field(default="cuda:0")
    trust_remote_code: bool = Field(default=False)


class QuantResult(BaseModel):
    """Result of a quantization run."""
    model_name: str
    quant_format: str
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    elapsed_seconds: float
    output_path: str
    peak_vram_mb: float
    success: bool
    error: Optional[str] = None


class BenchmarkConfig(BaseModel):
    """Configuration for benchmark runs."""
    model_path: str = Field(description="Path to quantized model")
    prompt: str = Field(default="The quick brown fox jumps over the lazy dog")
    max_new_tokens: int = Field(default=128, ge=1, le=4096)
    num_runs: int = Field(default=10, ge=1, le=100)
    warmup_runs: int = Field(default=3, ge=0, le=20)
    batch_sizes: List[int] = Field(default_factory=lambda: [1])
    device: str = Field(default="cuda:0")


class BenchmarkResult(BaseModel):
    """Result of a benchmark run."""
    model_path: str
    tokens_per_second: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    peak_vram_mb: float
    avg_tokens_per_second: float
    total_tokens_generated: int
    num_runs: int
    prompt_tokens: int
    perplexity_estimate: Optional[float] = None


class GPUInfoModel(BaseModel):
    """GPU device information."""
    index: int
    name: str
    total_memory_mb: float
    used_memory_mb: float
    free_memory_mb: float
    temperature_c: float
    power_draw_w: float
    power_limit_w: float
    utilization_gpu_pct: float
    utilization_memory_pct: float
    fan_speed_pct: Optional[float] = None
    driver_version: str
    cuda_version: str
