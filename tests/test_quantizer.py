"""
Tests for the QuantizationEngine.

These tests validate configuration, dispatching logic, and utility
methods without requiring actual LLM downloads.

Author: Ayi NEDJIMI
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from gpu_quantizer.quantizer import QuantizationEngine
from gpu_quantizer.models import QuantConfig, QuantFormat, QuantResult
from gpu_quantizer.gpu_monitor import GPUMonitor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_monitor():
    monitor = MagicMock(spec=GPUMonitor)
    monitor.peak_vram_mb = 1024.0
    monitor.start_monitoring = MagicMock()
    monitor.stop_monitoring = MagicMock(return_value=[])
    monitor.reset_peak = MagicMock()
    monitor.shutdown = MagicMock()
    return monitor


@pytest.fixture
def engine(mock_monitor):
    eng = QuantizationEngine(device="cpu", monitor=mock_monitor)
    yield eng


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------

class TestQuantConfig:
    def test_valid_config(self):
        config = QuantConfig(
            model_name_or_path="test-model",
            output_dir="/tmp/output",
            quant_format=QuantFormat.GGUF_Q4_K_M,
        )
        assert config.group_size == 128
        assert config.calibration_samples == 128

    def test_all_formats(self):
        for fmt in QuantFormat:
            config = QuantConfig(
                model_name_or_path="m",
                output_dir="/tmp/o",
                quant_format=fmt,
            )
            assert config.quant_format == fmt

    def test_group_size_bounds(self):
        with pytest.raises(Exception):
            QuantConfig(
                model_name_or_path="m",
                output_dir="/tmp/o",
                quant_format=QuantFormat.GPTQ_4BIT,
                group_size=16,  # below minimum
            )

    def test_default_device(self):
        config = QuantConfig(
            model_name_or_path="m",
            output_dir="/tmp/o",
            quant_format=QuantFormat.BNB_NF4,
        )
        assert config.device == "cuda:0"


# ---------------------------------------------------------------------------
# QuantResult tests
# ---------------------------------------------------------------------------

class TestQuantResult:
    def test_success_result(self):
        r = QuantResult(
            model_name="test",
            quant_format="Q4_K_M",
            original_size_mb=14000.0,
            quantized_size_mb=4200.0,
            compression_ratio=3.33,
            elapsed_seconds=120.0,
            output_path="/tmp/output",
            peak_vram_mb=18000.0,
            success=True,
        )
        assert r.success
        assert r.error is None

    def test_failure_result(self):
        r = QuantResult(
            model_name="test",
            quant_format="gptq-4bit",
            original_size_mb=0.0,
            quantized_size_mb=0.0,
            compression_ratio=0.0,
            elapsed_seconds=0.0,
            output_path="/tmp/o",
            peak_vram_mb=0.0,
            success=False,
            error="Out of memory",
        )
        assert not r.success
        assert "memory" in r.error.lower()


# ---------------------------------------------------------------------------
# Engine utility tests
# ---------------------------------------------------------------------------

class TestEngineUtilities:
    def test_measure_dir_size_empty(self, engine, temp_dir):
        size = engine._measure_dir_size_mb(Path(temp_dir))
        assert size == 0.0

    def test_measure_dir_size_with_files(self, engine, temp_dir):
        # Create a 1KB file
        f = Path(temp_dir) / "test.bin"
        f.write_bytes(b"\x00" * 1024)
        size = engine._measure_dir_size_mb(Path(temp_dir))
        assert abs(size - 0.001) < 0.01

    def test_measure_nonexistent(self, engine):
        size = engine._measure_dir_size_mb(Path("/nonexistent/path"))
        assert size == 0.0

    def test_file_size_mb(self, engine, temp_dir):
        f = Path(temp_dir) / "test.bin"
        f.write_bytes(b"\x00" * (1024 * 1024))
        size = engine._file_size_mb(f)
        assert abs(size - 1.0) < 0.01

    def test_file_size_nonexistent(self, engine):
        assert engine._file_size_mb(Path("/no/such/file")) == 0.0

    def test_cleanup_gpu(self, engine):
        # Should not raise on CPU
        engine._cleanup_gpu()


# ---------------------------------------------------------------------------
# GGUF fallback tests
# ---------------------------------------------------------------------------

class TestGGUFFallback:
    def test_fallback_quantize_creates_file(self, engine, temp_dir):
        input_path = Path(temp_dir) / "input.gguf"
        output_path = Path(temp_dir) / "output.gguf"
        input_path.write_bytes(b"fake gguf data" * 100)
        engine._gguf_fallback_quantize(input_path, output_path, "Q4_K_M")
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_fallback_quantize_no_input(self, engine, temp_dir):
        input_path = Path(temp_dir) / "nonexistent.gguf"
        output_path = Path(temp_dir) / "output.gguf"
        engine._gguf_fallback_quantize(input_path, output_path, "Q4_K_M")
        assert output_path.exists()


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

class TestProgressCallback:
    def test_callback_called(self, engine):
        stages = []
        engine.set_progress_callback(lambda s, p: stages.append((s, p)))
        engine._report("test_stage", 0.5)
        assert len(stages) == 1
        assert stages[0] == ("test_stage", 0.5)

    def test_no_callback(self, engine):
        engine._report("test", 0.0)  # should not raise


# ---------------------------------------------------------------------------
# Quantize dispatch (mocked)
# ---------------------------------------------------------------------------

class TestQuantizeDispatch:
    def test_unsupported_format(self, engine):
        config = QuantConfig(
            model_name_or_path="m",
            output_dir="/tmp/o",
            quant_format=QuantFormat.GGUF_Q4_K_M,
        )
        # Monkey-patch format to something invalid
        config.quant_format = "invalid"  # type: ignore
        result = engine.quantize(config)
        assert not result.success
        assert result.error is not None

    @patch.object(QuantizationEngine, "_quantize_gguf")
    def test_gguf_dispatch(self, mock_gguf, engine, temp_dir):
        mock_gguf.return_value = QuantResult(
            model_name="test",
            quant_format="Q4_K_M",
            original_size_mb=100.0,
            quantized_size_mb=30.0,
            compression_ratio=3.33,
            elapsed_seconds=10.0,
            output_path=temp_dir,
            peak_vram_mb=500.0,
            success=True,
        )
        config = QuantConfig(
            model_name_or_path="test",
            output_dir=temp_dir,
            quant_format=QuantFormat.GGUF_Q4_K_M,
        )
        result = engine.quantize(config)
        assert result.success
        mock_gguf.assert_called_once()

    @patch.object(QuantizationEngine, "_quantize_gptq")
    def test_gptq_dispatch(self, mock_gptq, engine, temp_dir):
        mock_gptq.return_value = QuantResult(
            model_name="test",
            quant_format="gptq-4bit",
            original_size_mb=100.0,
            quantized_size_mb=25.0,
            compression_ratio=4.0,
            elapsed_seconds=60.0,
            output_path=temp_dir,
            peak_vram_mb=12000.0,
            success=True,
        )
        config = QuantConfig(
            model_name_or_path="test",
            output_dir=temp_dir,
            quant_format=QuantFormat.GPTQ_4BIT,
        )
        result = engine.quantize(config)
        assert result.success

    @patch.object(QuantizationEngine, "_quantize_bitsandbytes")
    def test_bnb_dispatch(self, mock_bnb, engine, temp_dir):
        mock_bnb.return_value = QuantResult(
            model_name="test",
            quant_format="bnb-nf4",
            original_size_mb=100.0,
            quantized_size_mb=25.0,
            compression_ratio=4.0,
            elapsed_seconds=30.0,
            output_path=temp_dir,
            peak_vram_mb=8000.0,
            success=True,
        )
        config = QuantConfig(
            model_name_or_path="test",
            output_dir=temp_dir,
            quant_format=QuantFormat.BNB_NF4,
        )
        result = engine.quantize(config)
        assert result.success


# ---------------------------------------------------------------------------
# GGUF types
# ---------------------------------------------------------------------------

class TestGGUFTypes:
    def test_all_types_defined(self):
        assert "Q4_K_M" in QuantizationEngine.GGUF_TYPES
        assert "Q5_K_M" in QuantizationEngine.GGUF_TYPES
        assert "Q8_0" in QuantizationEngine.GGUF_TYPES

    def test_bits_ordering(self):
        types = QuantizationEngine.GGUF_TYPES
        assert types["Q4_K_M"]["bits"] < types["Q5_K_M"]["bits"]
        assert types["Q5_K_M"]["bits"] < types["Q8_0"]["bits"]
