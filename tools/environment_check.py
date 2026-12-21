#!/usr/bin/env python3
"""Report locally detectable C/CUDA development capabilities."""

import platform
import re
import shutil
import subprocess


def command_output(command):
    executable = shutil.which(command[0])
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, *command[1:]], check=False,
                                capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (result.stdout + result.stderr).strip()


def first_line(output):
    return output.splitlines()[0].strip() if output else "not found"


def main():
    print(f"Operating system: {platform.platform()}")
    for compiler in ("gcc", "clang"):
        version = command_output([compiler, "--version"])
        if version:
            print(f"{compiler}: {first_line(version)}")
    print(f"CMake: {first_line(command_output(['cmake', '--version']))}")

    nvcc_output = command_output(["nvcc", "--version"])
    print(f"NVCC: {first_line(nvcc_output)}")
    print(f"CUDA compiler available: {'yes' if nvcc_output else 'no'}")

    smi = command_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    if smi:
        devices = [line.strip() for line in smi.splitlines() if line.strip()]
        print(f"CUDA availability (nvidia-smi): {'yes' if devices else 'no'}")
        print(f"CUDA device count: {len(devices)}")
        for index, device in enumerate(devices):
            print(f"GPU {index}: {device}")
    else:
        print("CUDA availability (nvidia-smi): no")
        print("CUDA device count: 0 (not detectable via nvidia-smi)")
        print("GPU model: unavailable")
        print("GPU memory: unavailable")


if __name__ == "__main__":
    main()
