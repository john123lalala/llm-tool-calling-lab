"""Check that PyTorch can use the Blackwell (sm_120) GPU, and record library versions.

Usage: python scripts/check_env.py [--out results/env_check.json]
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata


def pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def driver_info() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.splitlines()
        return {"nvidia_smi_query": out, "nvidia_smi_header": header[2].strip() if header else ""}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"error": str(e)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/env_check.json")
    args = parser.parse_args()

    import torch

    checks: dict = {}
    checks["cuda_available"] = torch.cuda.is_available()
    if checks["cuda_available"]:
        checks["device_name"] = torch.cuda.get_device_name(0)
        checks["capability"] = list(torch.cuda.get_device_capability(0))
        checks["arch_list"] = torch.cuda.get_arch_list()
        checks["sm_120_in_build"] = "sm_120" in checks["arch_list"]

        # bf16 matmul on GPU, compared against an fp32 reference.
        torch.manual_seed(0)
        n = 4096
        a = torch.randn(n, n, device="cuda", dtype=torch.float32)
        b = torch.randn(n, n, device="cuda", dtype=torch.float32)
        ref = a @ b
        a16, b16 = a.bfloat16(), b.bfloat16()
        out = a16 @ b16
        torch.cuda.synchronize()
        rel_err = ((out.float() - ref).norm() / ref.norm()).item()
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            a16 @ b16
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        checks["bf16_matmul_ok"] = bool(torch.isfinite(out).all().item()) and rel_err < 1e-2
        checks["bf16_matmul_rel_err_vs_fp32"] = rel_err
        checks["bf16_matmul_tflops_4096"] = 2 * n**3 * iters / dt / 1e12

    passed = bool(
        checks.get("cuda_available")
        and checks.get("capability") == [12, 0]
        and checks.get("sm_120_in_build")
        and checks.get("bf16_matmul_ok")
    )
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    result = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "passed": passed,
        "checks": checks,
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "transformers": pkg_version("transformers"),
            "peft": pkg_version("peft"),
            "vllm": pkg_version("vllm"),
            "driver": driver_info(),
        },
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"passed": passed, **checks}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
