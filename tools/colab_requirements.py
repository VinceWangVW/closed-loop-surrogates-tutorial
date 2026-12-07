"""Select the pinned CPU or CUDA environment for a Colab runtime."""

import argparse
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
TORCH_CUDA = (
    "torch @ https://download-r2.pytorch.org/whl/cu128/"
    "torch-2.11.0%2Bcu128-cp313-cp313-manylinux_2_28_x86_64.whl"
    "#sha256=db964b33c55035a72ab3e2162287af8f1cc276039c65d015740cc88c26dcedf7"
)
CUDA_PINS = """cuda-bindings==12.9.4
cuda-pathfinder==1.1.0
cuda-toolkit==12.8.1
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.19.0.56
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
triton==3.6.0"""


def visible_nvidia_gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"], check=True, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(result.stdout.strip())


def select_device(requested):
    if requested == "auto":
        requested = "cuda" if visible_nvidia_gpu() else "cpu"
    if requested == "cuda":
        supported = (
            sys.platform == "linux"
            and platform.machine() == "x86_64"
            and platform.python_implementation() == "CPython"
            and sys.version_info[:2] == (3, 13)
            and not sysconfig.get_config_var("Py_GIL_DISABLED")
        )
        if not supported:
            raise ValueError("The CUDA lock uses standard Linux x86-64 CPython 3.13.")
    return requested


def write_lock(output, selected):
    cpu_lock = (ROOT / "requirements.txt").read_bytes()
    if selected == "cpu":
        output.write_bytes(cpu_lock)
        return
    entries = cpu_lock.decode("utf-8").splitlines()
    torch_entry = re.compile(r"^torch(?:\s*@|\s*==)")
    retained = [line for line in entries if not torch_entry.match(line)]
    if len(retained) == len(entries):
        raise ValueError("The tutorial CPU lock has no PyTorch entry.")
    common_pins = [line for line in retained if line and not line.startswith("#")]
    contents = [
        "# Colab Linux x86-64 CPython 3.13 CUDA 12.8 lock.",
        "# Common package pins copied from requirements.txt.",
        *common_pins,
        TORCH_CUDA,
        CUDA_PINS,
    ]
    output.write_text("\n".join(contents) + "\n", encoding="utf-8")


def check_backend(expected):
    """Exercise the configured backend with double-precision FFT and Adam."""
    sys.path.insert(0, str(ROOT / "src"))
    from cls_tutorial.device import configure
    import torch

    backend = configure()
    if backend.type != expected:
        raise RuntimeError(
            f"Expected {expected}, detected {backend.type} with torch {torch.__version__}. "
            "Check the Colab runtime hardware and installed Torch wheel."
        )
    torch.manual_seed(0)
    params = torch.nn.Parameter(torch.randn(2, 16, device=backend, dtype=torch.float64))
    optimizer = torch.optim.Adam([params], lr=1e-3)
    spectrum = torch.fft.rfft(params)
    loss = (params @ params.T).square().mean() + spectrum.abs().square().mean()
    loss.backward()
    optimizer.step()
    if not torch.isfinite(params).all().item():
        raise RuntimeError(f"Nonfinite FP64 optimizer result on {backend}.")
    hardware = torch.cuda.get_device_name(backend) if backend.type == "cuda" else "CPU"
    print(f"{hardware} | torch {torch.__version__} | float64 FFT/Adam passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        selected = select_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    if args.check:
        check_backend(selected)
    else:
        write_lock(args.output, selected)
        print(selected)


if __name__ == "__main__":
    main()
