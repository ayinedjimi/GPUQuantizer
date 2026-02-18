"""
Automated benchmark suite for quantized LLMs.

Measures tokens/sec, perplexity estimation, peak VRAM, latency
percentiles, and generates JSON + HTML reports.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

from gpu_quantizer.gpu_monitor import GPUMonitor
from gpu_quantizer.models import BenchmarkConfig, BenchmarkResult


@dataclass
class LatencyStats:
    """Latency percentile statistics."""
    mean_ms: float = 0.0
    std_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0


def _percentile(data: List[float], pct: float) -> float:
    """Compute a percentile from sorted data."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (pct / 100.0) * (len(sorted_data) - 1)
    lower = int(math.floor(idx))
    upper = int(math.ceil(idx))
    if lower == upper:
        return sorted_data[lower]
    frac = idx - lower
    return sorted_data[lower] * (1 - frac) + sorted_data[upper] * frac


class BenchmarkRunner:
    """
    Benchmark runner for quantized language models.

    Supports HuggingFace transformers models (including GPTQ, AWQ, bnb)
    and can estimate perplexity on a reference dataset.

    Parameters
    ----------
    device : str
        CUDA device string.
    monitor : GPUMonitor or None
        Optional GPU monitor for VRAM tracking.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        monitor: Optional[GPUMonitor] = None,
    ) -> None:
        self.device = device
        self.monitor = monitor or GPUMonitor()
        self._results: List[BenchmarkResult] = []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, config: BenchmarkConfig) -> BenchmarkResult:
        """
        Execute a benchmark run on a quantized model.

        Steps:
        1. Load model + tokenizer
        2. Warmup runs
        3. Timed inference runs
        4. Compute latency percentiles
        5. Estimate perplexity (optional)
        6. Record peak VRAM
        """
        logger.info("Starting benchmark: model=%s", config.model_path)
        self.monitor.reset_peak()
        self.monitor.start_monitoring()

        try:
            model, tokenizer = self._load_model(config)
            prompt_ids = self._tokenize_prompt(tokenizer, config.prompt)
            prompt_len = prompt_ids.shape[-1]

            # Warmup
            logger.info("Running %d warmup iterations ...", config.warmup_runs)
            for _ in range(config.warmup_runs):
                self._generate(model, prompt_ids, config.max_new_tokens)

            # Timed runs
            latencies: List[float] = []
            total_tokens = 0
            logger.info("Running %d timed iterations ...", config.num_runs)

            for run_idx in range(config.num_runs):
                t0 = time.perf_counter()
                output_ids = self._generate(model, prompt_ids, config.max_new_tokens)
                elapsed = time.perf_counter() - t0

                n_new = output_ids.shape[-1] - prompt_len
                total_tokens += n_new
                latencies.append(elapsed * 1000.0)  # ms
                logger.debug(
                    "Run %d/%d: %d tokens in %.1fms (%.1f tok/s)",
                    run_idx + 1, config.num_runs, n_new, elapsed * 1000, n_new / elapsed,
                )

            # Compute stats
            lstats = self._compute_latency_stats(latencies)
            total_time_s = sum(latencies) / 1000.0
            avg_tps = total_tokens / total_time_s if total_time_s > 0 else 0.0
            per_run_tps = [
                (config.max_new_tokens / (lat / 1000.0)) if lat > 0 else 0.0
                for lat in latencies
            ]

            # Perplexity estimation
            ppl = self._estimate_perplexity(model, tokenizer, config)

            result = BenchmarkResult(
                model_path=config.model_path,
                tokens_per_second=round(avg_tps, 2),
                latency_p50_ms=round(lstats.p50_ms, 2),
                latency_p95_ms=round(lstats.p95_ms, 2),
                latency_p99_ms=round(lstats.p99_ms, 2),
                peak_vram_mb=round(self.monitor.peak_vram_mb, 1),
                avg_tokens_per_second=round(statistics.mean(per_run_tps), 2),
                total_tokens_generated=total_tokens,
                num_runs=config.num_runs,
                prompt_tokens=prompt_len,
                perplexity_estimate=ppl,
            )

            self._results.append(result)

            # Cleanup
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        finally:
            self.monitor.stop_monitoring()

        return result

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, config: BenchmarkConfig) -> Tuple[Any, Any]:
        """Load model and tokenizer from the given path."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading model from %s ...", config.model_path)
        t0 = time.time()

        tokenizer = AutoTokenizer.from_pretrained(config.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Try loading with various backends
        model = None
        errors = []

        # Attempt 1: AutoGPTQ
        try:
            from auto_gptq import AutoGPTQForCausalLM
            model = AutoGPTQForCausalLM.from_quantized(
                config.model_path, device=config.device, use_triton=False
            )
            logger.info("Loaded as GPTQ model")
        except Exception as e:
            errors.append(f"GPTQ: {e}")

        # Attempt 2: AWQ
        if model is None:
            try:
                from awq import AutoAWQForCausalLM
                model = AutoAWQForCausalLM.from_quantized(
                    config.model_path, fuse_layers=True
                )
                logger.info("Loaded as AWQ model")
            except Exception as e:
                errors.append(f"AWQ: {e}")

        # Attempt 3: Standard HF (covers bnb, fp16, etc.)
        if model is None:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    config.model_path,
                    device_map="auto",
                    torch_dtype=torch.float16,
                )
                logger.info("Loaded as standard HF model")
            except Exception as e:
                errors.append(f"HF: {e}")
                raise RuntimeError(
                    f"Failed to load model from {config.model_path}. Errors: {errors}"
                )

        elapsed = time.time() - t0
        logger.info("Model loaded in %.1fs", elapsed)
        return model, tokenizer

    def _tokenize_prompt(self, tokenizer: Any, prompt: str) -> torch.Tensor:
        """Tokenize the benchmark prompt."""
        inputs = tokenizer(prompt, return_tensors="pt")
        return inputs["input_ids"].to(self.device)

    @torch.no_grad()
    def _generate(
        self, model: Any, input_ids: torch.Tensor, max_new_tokens: int
    ) -> torch.Tensor:
        """Run generation and return output token IDs."""
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return output

    # ------------------------------------------------------------------
    # Latency computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_latency_stats(latencies: List[float]) -> LatencyStats:
        if not latencies:
            return LatencyStats()
        return LatencyStats(
            mean_ms=statistics.mean(latencies),
            std_ms=statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
            min_ms=min(latencies),
            max_ms=max(latencies),
            p50_ms=_percentile(latencies, 50),
            p95_ms=_percentile(latencies, 95),
            p99_ms=_percentile(latencies, 99),
        )

    # ------------------------------------------------------------------
    # Perplexity estimation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _estimate_perplexity(
        self, model: Any, tokenizer: Any, config: BenchmarkConfig
    ) -> Optional[float]:
        """Estimate perplexity on a small reference text."""
        try:
            reference_text = (
                "The quick brown fox jumps over the lazy dog. "
                "Natural language processing is a subfield of artificial intelligence. "
                "Transformer architectures have revolutionized machine learning. "
                "Large language models can generate coherent text passages. "
                "GPU acceleration dramatically speeds up neural network training. "
            ) * 5

            encodings = tokenizer(
                reference_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            input_ids = encodings["input_ids"].to(self.device)

            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss.item()
            ppl = math.exp(loss)
            logger.info("Estimated perplexity: %.2f", ppl)
            return round(ppl, 2)
        except Exception as exc:
            logger.warning("Perplexity estimation failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_report(self, output_dir: str) -> Tuple[str, str]:
        """
        Generate JSON and HTML benchmark reports.

        Returns (json_path, html_path).
        """
        os.makedirs(output_dir, exist_ok=True)

        # JSON report
        json_path = os.path.join(output_dir, "benchmark_report.json")
        report_data = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu_info": self.monitor.get_info_dict(),
            "results": [r.model_dump() for r in self._results],
        }
        with open(json_path, "w") as f:
            json.dump(report_data, f, indent=2)
        logger.info("JSON report saved to %s", json_path)

        # HTML report
        html_path = os.path.join(output_dir, "benchmark_report.html")
        html = self._render_html_report(report_data)
        with open(html_path, "w") as f:
            f.write(html)
        logger.info("HTML report saved to %s", html_path)

        return json_path, html_path

    def _render_html_report(self, data: Dict[str, Any]) -> str:
        """Render a self-contained HTML benchmark report."""
        rows = ""
        for r in data["results"]:
            rows += f"""
            <tr>
                <td>{r['model_path']}</td>
                <td>{r['tokens_per_second']:.1f}</td>
                <td>{r['latency_p50_ms']:.1f}</td>
                <td>{r['latency_p95_ms']:.1f}</td>
                <td>{r['latency_p99_ms']:.1f}</td>
                <td>{r['peak_vram_mb']:.0f}</td>
                <td>{r.get('perplexity_estimate', 'N/A')}</td>
                <td>{r['total_tokens_generated']}</td>
            </tr>
            """

        gpu_info = data.get("gpu_info", {})
        gpu_name = gpu_info.get("name", "N/A")
        gpu_vram = gpu_info.get("total_memory_mb", 0)

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>GPUQuantizer Benchmark Report</title>
    <style>
        body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; background: #f5f5f5; }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #76B900; padding-bottom: 10px; }}
        h2 {{ color: #34495e; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; background: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        th {{ background: #76B900; color: white; padding: 12px; text-align: left; }}
        td {{ padding: 10px 12px; border-bottom: 1px solid #eee; }}
        tr:hover {{ background: #f0f8e8; }}
        .info {{ background: white; padding: 20px; border-radius: 8px; margin: 20px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .footer {{ text-align: center; color: #888; margin-top: 40px; }}
        a {{ color: #76B900; }}
    </style>
</head>
<body>
    <h1>GPUQuantizer Benchmark Report</h1>
    <div class="info">
        <h2>GPU Information</h2>
        <p><strong>Device:</strong> {gpu_name}</p>
        <p><strong>VRAM:</strong> {gpu_vram:.0f} MB</p>
        <p><strong>Generated:</strong> {data['generated_at']}</p>
    </div>

    <h2>Benchmark Results</h2>
    <table>
        <thead>
            <tr>
                <th>Model</th>
                <th>Tokens/s</th>
                <th>P50 (ms)</th>
                <th>P95 (ms)</th>
                <th>P99 (ms)</th>
                <th>Peak VRAM (MB)</th>
                <th>Perplexity</th>
                <th>Total Tokens</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>

    <div class="footer">
        <p>Generated by <strong>GPUQuantizer</strong> by <a href="https://ayinedjimi-consultants.fr">Ayi NEDJIMI</a></p>
        <p><a href="https://github.com/ayinedjimi/GPUQuantizer">GitHub</a> |
           <a href="https://huggingface.co/AYI-NEDJIMI">HuggingFace</a></p>
    </div>
</body>
</html>"""

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def compare_formats(self) -> Dict[str, Any]:
        """Compare all benchmark results collected so far."""
        if not self._results:
            return {"error": "No benchmark results to compare"}

        comparison = {
            "models": [],
            "fastest": None,
            "most_efficient_vram": None,
            "lowest_perplexity": None,
        }

        best_tps = 0.0
        best_vram = float("inf")
        best_ppl = float("inf")

        for r in self._results:
            entry = {
                "model": r.model_path,
                "tokens_per_second": r.tokens_per_second,
                "peak_vram_mb": r.peak_vram_mb,
                "latency_p50_ms": r.latency_p50_ms,
                "perplexity": r.perplexity_estimate,
            }
            comparison["models"].append(entry)

            if r.tokens_per_second > best_tps:
                best_tps = r.tokens_per_second
                comparison["fastest"] = r.model_path

            if r.peak_vram_mb < best_vram:
                best_vram = r.peak_vram_mb
                comparison["most_efficient_vram"] = r.model_path

            if r.perplexity_estimate and r.perplexity_estimate < best_ppl:
                best_ppl = r.perplexity_estimate
                comparison["lowest_perplexity"] = r.model_path

        return comparison

    def shutdown(self) -> None:
        """Release resources."""
        self.monitor.shutdown()
        logger.info("BenchmarkRunner shutdown complete")
