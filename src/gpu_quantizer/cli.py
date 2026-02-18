"""
Command-line interface for GPUQuantizer.

Sub-commands: quantize, benchmark, convert, gpu-info

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Optional


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ------------------------------------------------------------------
# Sub-commands
# ------------------------------------------------------------------

def cmd_quantize(args: argparse.Namespace) -> None:
    """Run model quantization."""
    from gpu_quantizer.quantizer import QuantizationEngine
    from gpu_quantizer.models import QuantConfig, QuantFormat

    fmt_map = {
        "Q4_K_M": QuantFormat.GGUF_Q4_K_M,
        "Q5_K_M": QuantFormat.GGUF_Q5_K_M,
        "Q8_0": QuantFormat.GGUF_Q8_0,
        "gptq-4bit": QuantFormat.GPTQ_4BIT,
        "gptq-8bit": QuantFormat.GPTQ_8BIT,
        "awq-4bit": QuantFormat.AWQ_4BIT,
        "bnb-nf4": QuantFormat.BNB_NF4,
        "bnb-int8": QuantFormat.BNB_INT8,
    }

    if args.format not in fmt_map:
        print(f"Error: Unknown format '{args.format}'. Options: {list(fmt_map.keys())}")
        sys.exit(1)

    config = QuantConfig(
        model_name_or_path=args.model,
        output_dir=args.output,
        quant_format=fmt_map[args.format],
        group_size=args.group_size,
        calibration_samples=args.calibration_samples,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )

    engine = QuantizationEngine(device=args.device)

    def on_progress(stage: str, pct: float) -> None:
        bar_len = 40
        filled = int(bar_len * pct)
        bar = "=" * filled + "-" * (bar_len - filled)
        print(f"\r  [{bar}] {pct*100:5.1f}% | {stage}", end="", flush=True)

    engine.set_progress_callback(on_progress)
    result = engine.quantize(config)

    print("\n")
    print("=" * 60)
    print("  GPUQuantizer - Quantization Result")
    print("=" * 60)
    print(f"  Model          : {result.model_name}")
    print(f"  Format         : {result.quant_format}")
    print(f"  Original size  : {result.original_size_mb:.1f} MB")
    print(f"  Quantized size : {result.quantized_size_mb:.1f} MB")
    print(f"  Compression    : {result.compression_ratio:.2f}x")
    print(f"  Peak VRAM      : {result.peak_vram_mb:.0f} MB")
    print(f"  Time           : {result.elapsed_seconds:.1f}s")
    print(f"  Output         : {result.output_path}")
    print(f"  Success        : {result.success}")
    if result.error:
        print(f"  Error          : {result.error}")
    print("=" * 60)

    if args.json_output:
        with open(args.json_output, "w") as f:
            json.dump(result.model_dump(), f, indent=2)
        print(f"  Result saved to {args.json_output}")

    engine.shutdown()


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run inference benchmark."""
    from gpu_quantizer.benchmark import BenchmarkRunner
    from gpu_quantizer.models import BenchmarkConfig

    config = BenchmarkConfig(
        model_path=args.model,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        num_runs=args.num_runs,
        warmup_runs=args.warmup,
        device=args.device,
    )

    runner = BenchmarkRunner(device=args.device)
    result = runner.run(config)

    print("\n" + "=" * 60)
    print("  GPUQuantizer - Benchmark Result")
    print("=" * 60)
    print(f"  Model           : {result.model_path}")
    print(f"  Tokens/sec      : {result.tokens_per_second:.1f}")
    print(f"  Latency P50     : {result.latency_p50_ms:.1f} ms")
    print(f"  Latency P95     : {result.latency_p95_ms:.1f} ms")
    print(f"  Latency P99     : {result.latency_p99_ms:.1f} ms")
    print(f"  Peak VRAM       : {result.peak_vram_mb:.0f} MB")
    print(f"  Perplexity      : {result.perplexity_estimate or 'N/A'}")
    print(f"  Total tokens    : {result.total_tokens_generated}")
    print("=" * 60)

    if args.report_dir:
        json_path, html_path = runner.generate_report(args.report_dir)
        print(f"\n  JSON report: {json_path}")
        print(f"  HTML report: {html_path}")

    runner.shutdown()


def cmd_convert(args: argparse.Namespace) -> None:
    """Convert model format."""
    from gpu_quantizer.converter import ModelConverter

    converter = ModelConverter()

    if args.direction == "hf-to-gguf":
        result = converter.convert_hf_to_gguf(
            args.input, args.output, output_type=args.dtype
        )
        print(f"Converted to GGUF: {result}")
    elif args.direction == "st-to-bin":
        result = converter.convert_safetensors_to_bin(args.input, args.output)
        print(f"Converted to bin: {result}")
    elif args.direction == "bin-to-st":
        result = converter.convert_bin_to_safetensors(args.input, args.output)
        print(f"Converted to safetensors: {result}")
    elif args.direction == "download":
        result = converter.download_model(
            args.input, output_dir=args.output, token=args.token
        )
        print(f"Downloaded to: {result}")
    else:
        print(f"Unknown direction: {args.direction}")
        sys.exit(1)


def cmd_gpu_info(args: argparse.Namespace) -> None:
    """Display GPU information."""
    from gpu_quantizer.gpu_monitor import GPUMonitor
    import torch

    print("\n" + "=" * 60)
    print("  GPUQuantizer - GPU Information")
    print("=" * 60)
    print(f"  PyTorch         : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  CUDA version    : {torch.version.cuda}")
        props = torch.cuda.get_device_properties(0)
        print(f"  Device          : {props.name}")
        print(f"  Compute cap.    : {props.major}.{props.minor}")
        print(f"  Total VRAM      : {props.total_mem / (1024**2):.0f} MB")

    monitor = GPUMonitor()
    info = monitor.get_info_dict()
    if info.get("available"):
        print(f"  Used VRAM       : {info['used_memory_mb']:.0f} MB")
        print(f"  Free VRAM       : {info['free_memory_mb']:.0f} MB")
        print(f"  Temperature     : {info['temperature_c']} C")
        print(f"  Power draw      : {info['power_draw_w']:.1f} W")
        print(f"  GPU utilization : {info['utilization_gpu_pct']}%")
        print(f"  Driver          : {info['driver_version']}")
    monitor.shutdown()
    print("=" * 60 + "\n")


# ------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-quantizer",
        description="GPUQuantizer - LLM Quantization & Benchmarking on GPU",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")

    # quantize
    p_q = sub.add_parser("quantize", help="Quantize a model")
    p_q.add_argument("model", help="Model name or path")
    p_q.add_argument("-o", "--output", required=True, help="Output directory")
    p_q.add_argument("-f", "--format", required=True,
                     help="Format: Q4_K_M, Q5_K_M, Q8_0, gptq-4bit, gptq-8bit, awq-4bit, bnb-nf4, bnb-int8")
    p_q.add_argument("--group-size", type=int, default=128)
    p_q.add_argument("--calibration-samples", type=int, default=128)
    p_q.add_argument("--device", default="cuda:0")
    p_q.add_argument("--trust-remote-code", action="store_true")
    p_q.add_argument("--json-output", default=None)

    # benchmark
    p_b = sub.add_parser("benchmark", help="Benchmark a model")
    p_b.add_argument("model", help="Model path")
    p_b.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog")
    p_b.add_argument("--max-tokens", type=int, default=128)
    p_b.add_argument("--num-runs", type=int, default=10)
    p_b.add_argument("--warmup", type=int, default=3)
    p_b.add_argument("--device", default="cuda:0")
    p_b.add_argument("--report-dir", default=None)

    # convert
    p_c = sub.add_parser("convert", help="Convert model format")
    p_c.add_argument("direction",
                     choices=["hf-to-gguf", "st-to-bin", "bin-to-st", "download"])
    p_c.add_argument("input", help="Input path or model ID")
    p_c.add_argument("-o", "--output", required=True, help="Output path")
    p_c.add_argument("--dtype", default="f16")
    p_c.add_argument("--token", default=None, help="HF token")

    # gpu-info
    sub.add_parser("gpu-info", help="Display GPU information")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _setup_logging(getattr(args, "verbose", False))

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    cmds = {
        "quantize": cmd_quantize,
        "benchmark": cmd_benchmark,
        "convert": cmd_convert,
        "gpu-info": cmd_gpu_info,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
