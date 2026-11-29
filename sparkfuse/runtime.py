import ctypes as C
import fcntl
import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def toolchain():
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return nvcc, subprocess.check_output([nvcc, "--version"], text=True)


def build(source, device):
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}"
    nvcc, version = toolchain()
    flags = [
        "-O3",
        "--fmad=false",
        "-std=c++17",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler=-fPIC",
        "--cudart=shared",
    ]
    key = hashlib.sha256(repr((source, version, flags)).encode()).hexdigest()
    root = Path(os.environ.get("SPARKFUSE_CACHE", Path.home() / ".cache/sparkfuse"))
    dest = root / key
    dest.mkdir(parents=True, exist_ok=True)
    cu = dest / "kernel.cu"
    so = dest / "kernel.so"
    with (dest / "build.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not so.exists():
            cu.write_text(source)
            tmp = dest / "building.so"
            run = subprocess.run(
                [
                    nvcc,
                    *flags,
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    str(Path(nvcc).resolve().parents[1] / "lib64"),
                    str(cu),
                    "-o",
                    str(tmp),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if run.returncode:
                raise RuntimeError(f"{cu}: {run.stderr}")
            tmp.replace(so)
    lib = C.CDLL(str(so))
    lib.launch.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_void_p]
    lib.launch.restype = C.c_int
    return lib
