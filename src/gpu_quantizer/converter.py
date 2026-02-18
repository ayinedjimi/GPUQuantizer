"""
Model format converter.

Handles conversion between formats (safetensors, GGUF, HF, GPTQ),
download from HuggingFace Hub, and upload of quantized results.

Author: Ayi NEDJIMI
Website: https://ayinedjimi-consultants.fr
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class ModelConverter:
    """
    Multi-format model converter for LLMs.

    Capabilities:
    - Download models from HuggingFace Hub
    - Convert HuggingFace checkpoints to GGUF
    - Convert between safetensors and PyTorch bin
    - Upload quantized models to HuggingFace Hub
    - Verify model integrity via checksums

    Parameters
    ----------
    cache_dir : str or None
        Local directory for caching downloaded models.
    device : str
        CUDA device for conversions that require GPU.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        device: str = "cuda:0",
    ) -> None:
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/gpu_quantizer")
        self.device = device
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info("ModelConverter initialized, cache=%s", self.cache_dir)

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    def download_model(
        self,
        model_id: str,
        revision: str = "main",
        output_dir: Optional[str] = None,
        token: Optional[str] = None,
    ) -> str:
        """
        Download a model from HuggingFace Hub.

        Parameters
        ----------
        model_id : str
            HuggingFace model identifier (e.g. ``"meta-llama/Llama-2-7b-hf"``).
        revision : str
            Git revision (branch, tag, or commit hash).
        output_dir : str or None
            Where to save. Defaults to ``cache_dir / model_id``.
        token : str or None
            HuggingFace API token for gated models.

        Returns
        -------
        str
            Path to the downloaded model directory.
        """
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ImportError("huggingface_hub is required. pip install huggingface-hub")

        if output_dir is None:
            safe_name = model_id.replace("/", "__")
            output_dir = os.path.join(self.cache_dir, safe_name)

        logger.info("Downloading %s (revision=%s) to %s ...", model_id, revision, output_dir)
        t0 = time.time()

        path = snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_dir=output_dir,
            token=token,
            ignore_patterns=["*.md", "*.txt", ".gitattributes"],
        )

        elapsed = time.time() - t0
        size_mb = self._dir_size_mb(Path(path))
        logger.info("Downloaded %s (%.0f MB) in %.1fs", model_id, size_mb, elapsed)
        return path

    # ------------------------------------------------------------------
    # Safetensors <-> PyTorch bin conversion
    # ------------------------------------------------------------------

    def convert_safetensors_to_bin(
        self, input_dir: str, output_dir: str
    ) -> str:
        """Convert safetensors checkpoint to PyTorch .bin format."""
        from safetensors.torch import load_file

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Converting safetensors -> bin: %s -> %s", input_dir, output_dir)
        t0 = time.time()

        st_files = sorted(input_path.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files in {input_dir}")

        weight_map: Dict[str, str] = {}
        all_keys: List[str] = []

        for idx, st_file in enumerate(st_files):
            logger.info("Processing %s (%d/%d)", st_file.name, idx + 1, len(st_files))
            state_dict = load_file(str(st_file))
            bin_name = st_file.stem + ".bin"
            out_file = output_path / bin_name
            torch.save(state_dict, str(out_file))

            for key in state_dict:
                weight_map[key] = bin_name
                all_keys.append(key)
            del state_dict
            gc.collect()

        # Copy non-weight files
        for f in input_path.iterdir():
            if f.suffix not in (".safetensors", ".bin"):
                dest = output_path / f.name
                if not dest.exists():
                    shutil.copy2(f, dest)

        # Write index
        index = {
            "metadata": {"total_size": sum(f.stat().st_size for f in output_path.glob("*.bin"))},
            "weight_map": weight_map,
        }
        with open(output_path / "pytorch_model.bin.index.json", "w") as f:
            json.dump(index, f, indent=2)

        elapsed = time.time() - t0
        logger.info("Conversion complete in %.1fs (%d tensors)", elapsed, len(all_keys))
        return str(output_path)

    def convert_bin_to_safetensors(
        self, input_dir: str, output_dir: str
    ) -> str:
        """Convert PyTorch .bin checkpoint to safetensors format."""
        from safetensors.torch import save_file

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Converting bin -> safetensors: %s -> %s", input_dir, output_dir)
        t0 = time.time()

        bin_files = sorted(input_path.glob("*.bin"))
        if not bin_files:
            raise FileNotFoundError(f"No .bin files in {input_dir}")

        for idx, bin_file in enumerate(bin_files):
            logger.info("Processing %s (%d/%d)", bin_file.name, idx + 1, len(bin_files))
            state_dict = torch.load(str(bin_file), map_location="cpu", weights_only=True)
            st_name = bin_file.stem + ".safetensors"
            save_file(state_dict, str(output_path / st_name))
            del state_dict
            gc.collect()

        # Copy config files
        for f in input_path.iterdir():
            if f.suffix not in (".bin", ".safetensors"):
                dest = output_path / f.name
                if not dest.exists():
                    shutil.copy2(f, dest)

        elapsed = time.time() - t0
        logger.info("Conversion complete in %.1fs", elapsed)
        return str(output_path)

    # ------------------------------------------------------------------
    # HF -> GGUF
    # ------------------------------------------------------------------

    def convert_hf_to_gguf(
        self,
        model_dir: str,
        output_path: str,
        output_type: str = "f16",
    ) -> str:
        """
        Convert a HuggingFace model to GGUF format.

        Requires llama.cpp's ``convert-hf-to-gguf.py`` to be available.
        """
        logger.info("Converting HF -> GGUF: %s -> %s (type=%s)", model_dir, output_path, output_type)

        convert_script = self._find_convert_script()
        if convert_script is None:
            raise FileNotFoundError(
                "Cannot find convert-hf-to-gguf.py. "
                "Install llama.cpp: git clone https://github.com/ggerganov/llama.cpp"
            )

        cmd = [
            sys.executable,
            convert_script,
            model_dir,
            "--outfile", output_path,
            "--outtype", output_type,
        ]

        logger.info("Running: %s", " ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

        if proc.returncode != 0:
            raise RuntimeError(f"GGUF conversion failed:\n{proc.stderr[:1000]}")

        elapsed = time.time() - t0
        size = os.path.getsize(output_path) / (1024 ** 2)
        logger.info("GGUF conversion complete in %.1fs (%.0f MB)", elapsed, size)
        return output_path

    # ------------------------------------------------------------------
    # Upload to HuggingFace Hub
    # ------------------------------------------------------------------

    def upload_model(
        self,
        local_dir: str,
        repo_id: str,
        token: Optional[str] = None,
        commit_message: str = "Upload quantized model",
        private: bool = False,
    ) -> str:
        """
        Upload a model directory to HuggingFace Hub.

        Returns the URL of the uploaded repository.
        """
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise ImportError("huggingface_hub is required. pip install huggingface-hub")

        api = HfApi(token=token)

        logger.info("Uploading %s to %s ...", local_dir, repo_id)
        t0 = time.time()

        api.create_repo(repo_id, exist_ok=True, private=private, repo_type="model")
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            commit_message=commit_message,
        )

        elapsed = time.time() - t0
        url = f"https://huggingface.co/{repo_id}"
        logger.info("Upload complete in %.1fs: %s", elapsed, url)
        return url

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_checksum(self, file_path: str, expected_sha256: Optional[str] = None) -> Dict[str, Any]:
        """Compute SHA256 checksum for a file and optionally verify it."""
        logger.info("Computing SHA256 for %s ...", file_path)
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)

        computed = sha256.hexdigest()
        result = {
            "file": file_path,
            "sha256": computed,
            "size_mb": os.path.getsize(file_path) / (1024 ** 2),
        }

        if expected_sha256:
            result["match"] = computed == expected_sha256
            result["expected"] = expected_sha256
            if not result["match"]:
                logger.warning("Checksum mismatch for %s!", file_path)
        return result

    def list_model_files(self, model_dir: str) -> List[Dict[str, Any]]:
        """List all files in a model directory with sizes."""
        path = Path(model_dir)
        files = []
        for f in sorted(path.rglob("*")):
            if f.is_file():
                files.append({
                    "name": str(f.relative_to(path)),
                    "size_mb": round(f.stat().st_size / (1024 ** 2), 2),
                    "extension": f.suffix,
                })
        return files

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _find_convert_script() -> Optional[str]:
        """Locate the llama.cpp conversion script."""
        paths = [
            shutil.which("convert-hf-to-gguf.py"),
            os.path.expanduser("~/llama.cpp/convert-hf-to-gguf.py"),
            "/opt/llama.cpp/convert-hf-to-gguf.py",
        ]
        for p in paths:
            if p and os.path.isfile(p):
                return p
        return None

    @staticmethod
    def _dir_size_mb(path: Path) -> float:
        if not path.exists():
            return 0.0
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 ** 2)
