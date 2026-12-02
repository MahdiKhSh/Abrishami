"""Deterministic seeding, multi-worker RNG isolation, and environment metadata capture."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch


def seed_everything(seed: int, deterministic_cudnn: bool = False) -> None:
    """Seed Python, NumPy, CPU/CUDA PyTorch, and configure cuDNN deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.enabled = True
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def build_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """
    Build a DataLoader worker_init_fn that gives each worker + epoch an independent
    Python, NumPy, and Torch RNG stream (fixes AUDIT-MED-01 fork RNG duplication).
    """
    def _worker_init_fn(worker_id: int) -> None:
        # torch.initial_seed() already incorporates DataLoader's per-epoch generator offset + worker_id
        worker_seed = (int(torch.initial_seed()) + base_seed * 1009 + worker_id * 9176) % (2**32 - 1)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _worker_init_fn


def capture_rng_states() -> Dict[str, Any]:
    """Capture full RNG state dictionary for exact checkpoint resumption."""
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
        except Exception:
            states["torch_cuda_all"] = None
    return states


def restore_rng_states(states: Optional[Dict[str, Any]]) -> None:
    """Restore RNG states captured by capture_rng_states()."""
    if not states:
        return
    if "python" in states and states["python"] is not None:
        random.setstate(states["python"])
    if "numpy" in states and states["numpy"] is not None:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states and states["torch_cpu"] is not None:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and states.get("torch_cuda_all"):
        cuda_states = states["torch_cuda_all"]
        n_dev = min(len(cuda_states), torch.cuda.device_count())
        for dev_idx in range(n_dev):
            st = cuda_states[dev_idx]
            if isinstance(st, torch.Tensor):
                st = st.detach().to(device="cpu", dtype=torch.uint8)
            torch.cuda.set_rng_state(st, device=dev_idx)


def _safe_cmd_output(cmd: list[str], cwd: Optional[str] = None) -> str:
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def collect_environment_metadata(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Collect full hardware, driver, CUDA, PyTorch, package, and Git provenance."""
    cwd = repo_root or os.getcwd()
    git_commit = _safe_cmd_output(["git", "rev-parse", "HEAD"], cwd=cwd)
    git_status = _safe_cmd_output(["git", "status", "--porcelain"], cwd=cwd)
    nvidia_driver = _safe_cmd_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )

    gpus = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )

    pkg_versions: Dict[str, str] = {}
    for mod_name in ("torch", "torchvision", "numpy", "PIL", "yaml", "scipy", "cv2", "xformers"):
        try:
            mod = __import__(mod_name)
            pkg_versions[mod_name] = getattr(mod, "__version__", "installed")
        except ImportError:
            pkg_versions[mod_name] = "not_installed"

    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda or "none",
        "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "none",
        "nvidia_driver": nvidia_driver.splitlines()[0] if nvidia_driver else "unavailable",
        "gpus": gpus,
        "git_commit": git_commit,
        "git_is_dirty": bool(git_status and git_status != "unavailable"),
        "packages": pkg_versions,
    }
