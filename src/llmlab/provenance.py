"""Provenance block attached to every results file."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata


def _pkg(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance() -> dict:
    torch_info: dict = {}
    try:
        import torch

        torch_info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
        if torch.cuda.is_available():
            torch_info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    smi = _run(["nvidia-smi"])
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "command": " ".join(sys.argv),
        "use_hub_kernels_env": os.environ.get("USE_HUB_KERNELS"),
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            **torch_info,
            "transformers": _pkg("transformers"),
            "peft": _pkg("peft"),
            "vllm": _pkg("vllm"),
            "datasets": _pkg("datasets"),
            "driver": smi.splitlines()[2].strip() if smi else None,
        },
    }
