"""Run inside the DeepInfer container on a host with assigned Ascend devices."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if smi := shutil.which("npu-smi"):
        subprocess.run([smi, "info"], check=True)

    # The script lives two directories under the container's source root.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from deepinfer import PLATFORM

    if not PLATFORM.is_npu:
        raise SystemExit("No Ascend device detected. Check the host driver and container device mapping.")

    import torch
    from deepinfer._C.engine import Scheduler  # noqa: F401

    count = torch.npu.device_count()
    expected = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if count == 0 or (expected and count != len(expected.split(","))):
        raise SystemExit(f"PyTorch sees {count} NPUs for ASCEND_RT_VISIBLE_DEVICES={expected!r}.")
    for index in range(count):
        values = torch.arange(4, dtype=torch.float32, device=f"npu:{index}")
        if (values + 1).cpu().tolist() != [1.0, 2.0, 3.0, 4.0]:
            raise SystemExit(f"Unexpected device computation result on logical NPU {index}.")
    print(f"PASS: {count} visible NPUs, small tensor operation on each, and DeepInfer C++ Scheduler import.")


if __name__ == "__main__":
    main()
