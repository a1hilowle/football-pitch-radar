"""Check that PyTorch sees a GPU and run a quick speed test.

Works on Colab (CUDA). Also reports ROCm builds, if you ever try the local AMD card.
Usage: python scripts/check_gpu.py
"""
import sys
import time

import torch


def main() -> int:
    print(f"torch {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}   HIP/ROCm build: {getattr(torch.version, 'hip', None)}")
    if not torch.cuda.is_available():
        print("No GPU visible to PyTorch.")
        print("Colab: Runtime > Change runtime type > pick a GPU, then re-run.")
        return 1
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM: {props.total_memory / 1e9:.1f} GB")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        y = x @ x
    torch.cuda.synchronize()
    dt = time.time() - t0
    tflops = 20 * 2 * 4096**3 / dt / 1e12
    print(f"fp16 matmul: {tflops:.1f} TFLOPS  (checksum {float(y.float().mean()):.3f})")
    print("GPU OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
