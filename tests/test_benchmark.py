"""
Tests for the BenchmarkRunner.

Author: Ayi NEDJIMI
"""

from __future__ import annotations

import math
import tempfile
import os
from unittest.mock import MagicMock, patch

import pytest

from gpu_quantizer.benchmark import BenchmarkRunner, LatencyStats, _percentile
from gpu_quantizer.models import BenchmarkConfig, BenchmarkResult
from gpu_quantizer.gpu_monitor import GPUMonitor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_monitor():
    monitor = MagicMock(spec=GPUMonitor)
    monitor.peak_vram_mb = 2048.0
    monitor.start_monitoring = MagicMock()
    monitor.stop_monitoring = MagicMock(return_value=[])
    monitor.reset_peak = MagicMock()
    monitor.shutdown = MagicMock()
    monitor.get_info_dict = MagicMock(return_value={
        "available": True,
        "name": "RTX 3090",
        "total_memory_mb": 24576.0,
    })
    return monitor


@pytest.fixture
def runner(mock_monitor):
    return BenchmarkRunner(device="cpu", monitor=mock_monitor)


# ---------------------------------------------------------------------------
# Percentile function
# ---------------------------------------------------------------------------

class TestPercentile:
    def test_single_value(self):
        assert _percentile([5.0], 50) == 5.0

    def test_median_odd(self):
        assert _percentile([1, 2, 3, 4, 5], 50) == 3.0

    def test_median_even(self):
        result = _percentile([1, 2, 3, 4], 50)
        assert abs(result - 2.5) < 0.01

    def test_p95(self):
        data = list(range(1, 101))
        result = _percentile(data, 95)
        assert 94 < result < 96

    def test_p99(self):
        data = list(range(1, 101))
        result = _percentile(data, 99)
        assert 98 < result < 100

    def test_empty(self):
        assert _percentile([], 50) == 0.0

    def test_p0(self):
        assert _percentile([10, 20, 30], 0) == 10.0

    def test_p100(self):
        assert _percentile([10, 20, 30], 100) == 30.0


# ---------------------------------------------------------------------------
# LatencyStats
# ---------------------------------------------------------------------------

class TestLatencyStats:
    def test_defaults(self):
        stats = LatencyStats()
        assert stats.mean_ms == 0.0
        assert stats.p99_ms == 0.0

    def test_compute_latency_stats(self, runner):
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0]
        stats = runner._compute_latency_stats(latencies)
        assert abs(stats.mean_ms - 30.0) < 0.1
        assert stats.min_ms == 10.0
        assert stats.max_ms == 50.0
        assert stats.p50_ms == 30.0
        assert stats.std_ms > 0

    def test_compute_single(self, runner):
        stats = runner._compute_latency_stats([42.0])
        assert stats.mean_ms == 42.0
        assert stats.std_ms == 0.0

    def test_compute_empty(self, runner):
        stats = runner._compute_latency_stats([])
        assert stats.mean_ms == 0.0


# ---------------------------------------------------------------------------
# BenchmarkConfig
# ---------------------------------------------------------------------------

class TestBenchmarkConfig:
    def test_defaults(self):
        config = BenchmarkConfig(model_path="/tmp/model")
        assert config.max_new_tokens == 128
        assert config.num_runs == 10
        assert config.warmup_runs == 3

    def test_custom(self):
        config = BenchmarkConfig(
            model_path="/m",
            prompt="Hello",
            max_new_tokens=64,
            num_runs=5,
            warmup_runs=1,
        )
        assert config.max_new_tokens == 64
        assert config.num_runs == 5


# ---------------------------------------------------------------------------
# BenchmarkResult
# ---------------------------------------------------------------------------

class TestBenchmarkResult:
    def test_result_creation(self):
        r = BenchmarkResult(
            model_path="/tmp/model",
            tokens_per_second=45.0,
            latency_p50_ms=22.0,
            latency_p95_ms=28.0,
            latency_p99_ms=35.0,
            peak_vram_mb=12000.0,
            avg_tokens_per_second=44.5,
            total_tokens_generated=450,
            num_runs=10,
            prompt_tokens=8,
        )
        assert r.tokens_per_second == 45.0
        assert r.perplexity_estimate is None

    def test_result_with_perplexity(self):
        r = BenchmarkResult(
            model_path="/tmp/model",
            tokens_per_second=45.0,
            latency_p50_ms=22.0,
            latency_p95_ms=28.0,
            latency_p99_ms=35.0,
            peak_vram_mb=12000.0,
            avg_tokens_per_second=44.5,
            total_tokens_generated=450,
            num_runs=10,
            prompt_tokens=8,
            perplexity_estimate=6.5,
        )
        assert r.perplexity_estimate == 6.5


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

class TestReportGeneration:
    def test_generate_report_empty(self, runner):
        with tempfile.TemporaryDirectory() as d:
            json_path, html_path = runner.generate_report(d)
            assert os.path.exists(json_path)
            assert os.path.exists(html_path)

    def test_generate_report_with_data(self, runner):
        runner._results.append(BenchmarkResult(
            model_path="/tmp/test",
            tokens_per_second=50.0,
            latency_p50_ms=20.0,
            latency_p95_ms=25.0,
            latency_p99_ms=30.0,
            peak_vram_mb=10000.0,
            avg_tokens_per_second=49.0,
            total_tokens_generated=500,
            num_runs=10,
            prompt_tokens=8,
        ))
        with tempfile.TemporaryDirectory() as d:
            json_path, html_path = runner.generate_report(d)
            assert os.path.getsize(json_path) > 0
            assert os.path.getsize(html_path) > 100

    def test_html_contains_structure(self, runner):
        runner._results.append(BenchmarkResult(
            model_path="test-model",
            tokens_per_second=50.0,
            latency_p50_ms=20.0,
            latency_p95_ms=25.0,
            latency_p99_ms=30.0,
            peak_vram_mb=10000.0,
            avg_tokens_per_second=49.0,
            total_tokens_generated=500,
            num_runs=10,
            prompt_tokens=8,
        ))
        html = runner._render_html_report({
            "generated_at": "2026-01-01",
            "gpu_info": {"name": "RTX 3090", "total_memory_mb": 24576},
            "results": [r.model_dump() for r in runner._results],
        })
        assert "<html" in html
        assert "test-model" in html
        assert "ayinedjimi-consultants.fr" in html


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

class TestComparison:
    def test_compare_empty(self, runner):
        result = runner.compare_formats()
        assert "error" in result

    def test_compare_multiple(self, runner):
        runner._results = [
            BenchmarkResult(
                model_path="model-a",
                tokens_per_second=50.0,
                latency_p50_ms=20.0,
                latency_p95_ms=25.0,
                latency_p99_ms=30.0,
                peak_vram_mb=10000.0,
                avg_tokens_per_second=49.0,
                total_tokens_generated=500,
                num_runs=10,
                prompt_tokens=8,
                perplexity_estimate=8.0,
            ),
            BenchmarkResult(
                model_path="model-b",
                tokens_per_second=80.0,
                latency_p50_ms=12.0,
                latency_p95_ms=15.0,
                latency_p99_ms=18.0,
                peak_vram_mb=5000.0,
                avg_tokens_per_second=78.0,
                total_tokens_generated=800,
                num_runs=10,
                prompt_tokens=8,
                perplexity_estimate=6.0,
            ),
        ]
        comp = runner.compare_formats()
        assert comp["fastest"] == "model-b"
        assert comp["most_efficient_vram"] == "model-b"
        assert comp["lowest_perplexity"] == "model-b"
        assert len(comp["models"]) == 2
