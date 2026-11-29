"""Bind a generated CUDA kernel to a stream-aware ATen host launcher."""

import ctypes
import fcntl
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _extension():
    from torch.utils.cpp_extension import include_paths, library_paths

    src = Path(__file__).with_name("csrc") / "host.cpp"
    cxx = shutil.which(os.environ.get("CXX", "c++"))
    if cxx is None:
        raise RuntimeError("native dispatch requires a C++ compiler")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    include = include_paths("cuda") + [sysconfig.get_paths()["include"]]
    libs = library_paths("cuda")
    flags = [
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
    ] + ["-I" + x for x in include]
    links = (
        ["-L" + x for x in libs]
        + ["-Wl,-rpath," + x for x in libs]
        + ["-ltorch_python", "-ltorch_cpu", "-lc10_cuda", "-lc10", "-lcudart"]
    )
    key = hashlib.sha256(
        src.read_bytes()
        + repr(
            (
                str(torch.__version__),
                torch.version.git_version,
                sysconfig.get_config_var("SOABI"),
                cxx,
                subprocess.check_output([cxx, "--version"]),
                flags,
                links,
            )
        ).encode()
    ).hexdigest()
    base = Path(os.environ.get("SPARKFUSE_CACHE", Path.home() / ".cache/sparkfuse"))
    folder = base / "host" / key
    folder.mkdir(parents=True, exist_ok=True)
    so = folder / ("_sparkfuse_host" + sysconfig.get_config_var("EXT_SUFFIX"))
    with (folder / "build.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not so.is_file():
            tmp = folder / "building.so"
            p = subprocess.run(
                [
                    cxx,
                    *flags,
                    str(src),
                    *links,
                    "-o",
                    str(tmp),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if p.returncode:
                raise RuntimeError(p.stderr)
            tmp.replace(so)
    spec = importlib.util.spec_from_file_location("_sparkfuse_host", so)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class IndexRegion(torch.nn.Module):
    def __init__(self, inputs, outputs, input_types, output_types, device, source):
        super().__init__()
        from .runtime import build

        lib = build(source, device)
        tags = {"f32": 0, "f16": 1, "bf16": 2, "i8": 3, "i32": 4}
        self.dispatch = (
            _extension()
            ._Plan(
                lib,
                ctypes.cast(lib.launch, ctypes.c_void_p).value,
                device.index,
                len(inputs),
                [*inputs, *outputs],
                [tags[t] for t in (*input_types, *output_types)],
            )
            .run
        )

    def forward(self, *args):
        return self.dispatch(*args)
