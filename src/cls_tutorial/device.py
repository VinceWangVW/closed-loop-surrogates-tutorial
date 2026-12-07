"""One deterministic double-precision compute backend per run."""

import os
import torch


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return device()
