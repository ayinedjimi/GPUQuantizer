"""
Real-time GPU monitoring via pynvml.

Tracks VRAM usage, temperature, utilization, power draw, and fan speed
for all detected NVIDIA GPUs.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class GPUSnapshot:
    """A point-in-time snapshot of GPU state."""
    timestamp: float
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
    fan_speed_pct: float
    driver_version: str
    cuda_version: str


class GPUMonitor:
    """
    Real-time GPU monitoring using NVIDIA Management Library (pynvml).

    Can collect periodic snapshots in a background thread and track
    peak VRAM usage during model quantization or inference.

    Parameters
    ----------
    poll_interval : float
        Seconds between automatic polling (when background monitoring is active).
    device_index : int
        GPU device index to monitor.
    """

    def __init__(self, poll_interval: float = 1.0, device_index: int = 0) -> None:
        self._poll_interval = poll_interval
        self._device_index = device_index
        self._initialized = False
        self._handle = None

        # Monitoring state
        self._snapshots: List[GPUSnapshot] = []
        self._peak_vram_mb: float = 0.0
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._init_nvml()

    def _init_nvml(self) -> None:
        """Initialize the NVIDIA Management Library."""
        if not PYNVML_AVAILABLE:
            logger.warning("pynvml not available. GPU monitoring disabled.")
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            self._initialized = True
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            logger.info("GPUMonitor initialized for device %d: %s", self._device_index, name)
        except Exception as exc:
            logger.warning("Failed to initialize pynvml: %s", exc)

    def snapshot(self) -> Optional[GPUSnapshot]:
        """Take a single snapshot of GPU state."""
        if not self._initialized or self._handle is None:
            return None
        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            temp = pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU)
            power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(self._handle) / 1000.0
            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode("utf-8")

            try:
                fan = pynvml.nvmlDeviceGetFanSpeed(self._handle)
            except pynvml.NVMLError:
                fan = 0.0

            cuda_ver = "N/A"
            if TORCH_AVAILABLE and torch.version.cuda:
                cuda_ver = torch.version.cuda

            snap = GPUSnapshot(
                timestamp=time.time(),
                index=self._device_index,
                name=name,
                total_memory_mb=mem_info.total / (1024 ** 2),
                used_memory_mb=mem_info.used / (1024 ** 2),
                free_memory_mb=mem_info.free / (1024 ** 2),
                temperature_c=float(temp),
                power_draw_w=power,
                power_limit_w=power_limit,
                utilization_gpu_pct=float(util.gpu),
                utilization_memory_pct=float(util.memory),
                fan_speed_pct=float(fan),
                driver_version=driver,
                cuda_version=cuda_ver,
            )

            with self._lock:
                self._peak_vram_mb = max(self._peak_vram_mb, snap.used_memory_mb)

            return snap
        except Exception as exc:
            logger.error("Failed to take GPU snapshot: %s", exc)
            return None

    @property
    def peak_vram_mb(self) -> float:
        with self._lock:
            return self._peak_vram_mb

    def reset_peak(self) -> None:
        with self._lock:
            self._peak_vram_mb = 0.0

    def start_monitoring(self) -> None:
        """Start background monitoring thread."""
        if self._monitoring:
            return
        self._stop_event.clear()
        self._snapshots.clear()
        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="gpu-monitor"
        )
        self._monitor_thread.start()
        logger.info("Background GPU monitoring started (interval=%.1fs)", self._poll_interval)

    def stop_monitoring(self) -> List[GPUSnapshot]:
        """Stop background monitoring and return collected snapshots."""
        if not self._monitoring:
            return []
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        self._monitoring = False
        logger.info("Background GPU monitoring stopped (%d snapshots)", len(self._snapshots))
        return list(self._snapshots)

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._poll_interval):
            snap = self.snapshot()
            if snap:
                self._snapshots.append(snap)

    def get_info_dict(self) -> Dict[str, Any]:
        """Return GPU info as a plain dictionary."""
        snap = self.snapshot()
        if snap is None:
            return {"available": False}
        return {
            "available": True,
            "name": snap.name,
            "total_memory_mb": round(snap.total_memory_mb, 1),
            "used_memory_mb": round(snap.used_memory_mb, 1),
            "free_memory_mb": round(snap.free_memory_mb, 1),
            "temperature_c": snap.temperature_c,
            "power_draw_w": round(snap.power_draw_w, 1),
            "power_limit_w": round(snap.power_limit_w, 1),
            "utilization_gpu_pct": snap.utilization_gpu_pct,
            "utilization_memory_pct": snap.utilization_memory_pct,
            "fan_speed_pct": snap.fan_speed_pct,
            "driver_version": snap.driver_version,
            "cuda_version": snap.cuda_version,
            "peak_vram_mb": round(self.peak_vram_mb, 1),
        }

    def shutdown(self) -> None:
        """Clean up resources."""
        self.stop_monitoring()
        if self._initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        logger.info("GPUMonitor shutdown complete")

    def __repr__(self) -> str:
        snap = self.snapshot()
        if snap:
            return f"GPUMonitor({snap.name}, {snap.used_memory_mb:.0f}/{snap.total_memory_mb:.0f} MB)"
        return "GPUMonitor(unavailable)"
