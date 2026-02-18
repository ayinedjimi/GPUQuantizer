"""
GPUQuantizer - LLM Quantization and Benchmarking on GPU
========================================================

Quantize, benchmark, and convert large language models across
multiple formats (GGUF, GPTQ, AWQ, bitsandbytes) on NVIDIA GPUs.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Ayi NEDJIMI"
__email__ = "contact@ayinedjimi-consultants.fr"
__url__ = "https://github.com/ayinedjimi/GPUQuantizer"

from gpu_quantizer.quantizer import QuantizationEngine
from gpu_quantizer.benchmark import BenchmarkRunner
from gpu_quantizer.converter import ModelConverter
from gpu_quantizer.gpu_monitor import GPUMonitor

__all__ = [
    "QuantizationEngine",
    "BenchmarkRunner",
    "ModelConverter",
    "GPUMonitor",
]
