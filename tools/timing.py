"""Profile one ordinary forward separately from device and synchronized host timings."""

import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch


def kernel_census(fn):
    """Count GPU kernel intervals in ONE regular call, outside either timing loop."""
    fn()
    torch.cuda.synchronize()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "kineto.json"
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fn()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    counts = Counter(e["name"] for e in events if e.get("ph") == "X" and e.get("cat") == "kernel")
    if not counts:
        raise RuntimeError("No Kineto GPU kernel intervals; check CUPTI availability")
    return {"count": counts.total(), "kernel_names": dict(sorted(counts.items())), "calls": 1}


def device_time(fn):
    groups, unroll, replay = 7, 3, 4
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(unroll):
            fn()
    for _ in range(3):
        g.replay()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(groups)
    ]
    for a, b in events:
        a.record()
        for _ in range(replay):
            g.replay()
        b.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) * 1000 / (replay * unroll) for a, b in events]


def host_time(fn):
    times = []
    torch.cuda.synchronize()
    for _ in range(15):
        t = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - t) / 1000)
    return times


def measure(paths, seed):
    rng = random.Random(seed)
    windows = []
    for _ in range(7):
        order = list(paths)
        rng.shuffle(order)
        device, host = {}, {}
        for name in order:
            device[name] = median(device_time(paths[name]))
            host[name] = median(host_time(paths[name]))
        windows.append({"device": device, "host": host})
    return windows, {name: kernel_census(fn) for name, fn in paths.items()}
