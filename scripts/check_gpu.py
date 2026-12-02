# Copyright (c) 2026 JAMS Authors.
"""Verify CUDA GPU availability and kernel execution inside the container."""

from __future__ import annotations

import sys

import torch


def main() -> int:
    """Verify CUDA availability, print device details, and run a matmul check."""
    if not torch.cuda.is_available():
        sys.stderr.write("ERROR: torch.cuda.is_available() is False.\n")
        return 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    vram_gb = props.total_memory / (1024**3)

    sys.stdout.write(f"PyTorch version: {torch.__version__}\n")
    sys.stdout.write(f"CUDA version: {torch.version.cuda}\n")
    sys.stdout.write(f"GPU name: {torch.cuda.get_device_name(device)}\n")
    sys.stdout.write(f"Compute capability: sm_{capability[0]}{capability[1]} ({capability})\n")
    sys.stdout.write(f"Total VRAM: {vram_gb:.2f} GB\n")

    lhs = torch.randn((1024, 1024), dtype=torch.float32, device=device)
    rhs = torch.randn((1024, 1024), dtype=torch.float32, device=device)
    product = torch.matmul(lhs, rhs)
    torch.cuda.synchronize(device)

    if not bool(torch.isfinite(product).all().item()):
        sys.stderr.write("ERROR: CUDA matmul produced non-finite output.\n")
        return 1

    sys.stdout.write(f"CUDA matmul check passed (mean={product.mean().item():.6f}).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
