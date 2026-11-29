"""Four frozen BertLayers. Only the Q, K and V linears are signed W8A8."""

import argparse
import json
import platform
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from examples.bert_quant import EncoderBlock, ObservableStack, quantize, replace_qkv
from sparkfuse.partition import partition_export
from tools.timing import measure

SEEDS = (1981121, 1993243)
DEFAULT_OUTPUT = Path("build/stacked-bert-gb10.json")


def make_layer(seed):
    from transformers import BertConfig
    from transformers.models.bert.modeling_bert import BertLayer

    torch.manual_seed(seed)
    cfg = BertConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    cfg._attn_implementation = "eager"
    layer = BertLayer(cfg).eval().to(device="cuda", dtype=torch.bfloat16)
    return EncoderBlock(replace_qkv(layer)).eval()


def check_bytes(x, ref):
    if (x.dtype, x.device, x.shape, x.stride(), x.storage_offset()) != (
        ref.dtype,
        ref.device,
        ref.shape,
        ref.stride(),
        ref.storage_offset(),
    ) or not torch.equal(x.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)):
        raise AssertionError("tensor geometry or output bytes differ from reference")


def check_outputs(got, ref):
    if type(got) is not tuple or len(ref) != 8:
        raise AssertionError("expected four (hidden state, attention probability) pairs")
    for output, expected in zip(got, ref, strict=True):
        check_bytes(output, expected)


def cpu_oracle(layers, held, refs):
    checked = 0
    for level, layer in enumerate(layers):
        attn = layer.block.attention.self
        for i in (0, 7):
            x = held[i][0] + held[i][1] if level == 0 else refs[i][2 * (level - 1)]
            q, scale = quantize(x)
            signed = q.reshape(-1, x.shape[-1]).cpu().int()
            for linear in (attn.query, attn.key, attn.value):
                acc = signed @ linear.rhs.cpu().int()
                device_acc = acc.cuda()
                check_bytes(torch._int_mm(q.reshape_as(signed), linear.rhs), device_acc)
                y = ((device_acc.float() * scale.reshape(-1, 1)) * linear.channel + linear.bias).to(
                    x.dtype
                )
                check_bytes(linear(x), y.reshape_as(x))
                checked += 1
    return checked


def case(seed):
    layers = [make_layer(seed + 131 * i) for i in range(4)]
    model = ObservableStack(layers).eval()
    rng = torch.Generator(device="cuda").manual_seed(seed + 33 * 4 + 23)
    requests = [
        tuple(
            torch.randn(1, 33, 768, device="cuda", dtype=torch.bfloat16, generator=rng)
            for _ in range(2)
        )
        for _ in range(10)
    ]
    example, audit, *held = requests
    ep = torch.export.export(model, example)
    refs = [model(*args) for args in held]
    checked = cpu_oracle(layers, held, refs)
    paths = {"eager": model}
    regions = {}
    for name, share, pack in [
        ("independent", False, False),
        ("shared", True, False),
        ("packed", True, True),
    ]:
        fn, rec = partition_export(ep, share_inputs=share, pack_weights=pack)
        kinds = Counter(rec)
        # Verify which kernels were selected, never impose a target profiler count.
        if kinds["activation_token_quant"] + kinds["residual_token_quant"] != (
            4 if share else 12
        ) or kinds["packed_int32_affine" if pack else "grouped_int32_affine"] != (
            4 if share else 12
        ):
            raise AssertionError(f"{name}: expected Q/K/V rewrites did not match: {kinds}")
        check_outputs(fn(*audit), model(*audit))
        paths[name] = fn
        regions[name] = dict(kinds)

    def storage(t):
        return t.untyped_storage().data_ptr()

    correctness = {}
    for name, fn in paths.items():
        static = tuple(t.clone() for t in example)
        fn(*static)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(*static)
        # Keep ordinary outputs alive: an aliased/reused result is not a fresh eager result.
        results = [fn(*args) for args in held]
        ptrs = [storage(t) for result in results for t in result]
        forbidden = {storage(t) for args in held for t in args} | {
            storage(t) for t in model.state_dict().values()
        }
        if len(set(ptrs)) != len(ptrs) or not forbidden.isdisjoint(ptrs):
            raise AssertionError("ordinary outputs must own distinct storage")
        for args, result, ref in zip(held, results, refs, strict=True):
            check_outputs(result, ref)
            for dst, src in zip(static, args, strict=True):
                dst.copy_(src)
            graph.replay()
            check_outputs(out, ref)
        correctness[name] = {
            "ordinary_outputs": 8 * len(held),
            "replay_outputs": 8 * len(held),
            "different_bytes": 0,
        }
        del graph, out, results
    windows, profiles = measure(
        {name: (lambda fn=fn: fn(*held[-1])) for name, fn in paths.items()}, seed + 33 + 4 * 17
    )
    return {
        "seed": seed,
        "cpu_int32_checks": checked,
        "correctness": correctness,
        "rewrites": regions,
        "windows_us": windows,
        "profiles": profiles,
    }


def print_table(report):
    print("| 权重种子 | 方案 | GPU 启动数 | Graph 热回放 (μs) | 普通前向同步 (μs) |")
    print("|---:|:---|---:|---:|---:|")
    for case in report["cases"]:
        for name, profile in case["profiles"].items():
            if sum(profile["by_symbol"].values()) != profile["count"]:
                raise ValueError("GPU kernel census total disagrees with symbol counts")
            d, h = [median(w[k][name] for w in case["windows_us"]) for k in ("device", "host")]
            print(f"| {case['seed']} | {name} | {profile['count']} | {d:.2f} | {h:.2f} |")


def source_id():
    root = Path(__file__).resolve().parents[1]
    code = sorted(
        p
        for path in ("sparkfuse", "examples", "tools")
        for p in (root / path).rglob("*")
        if p.suffix in (".py", ".cpp")
    )
    digest = sha256()
    for p in code:
        digest.update(
            p.relative_to(root).as_posix().encode()
            + b"\0"
            + p.read_bytes().replace(b"\r\n", b"\n")
            + b"\0"
        )
    return digest.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table", type=Path, help="print the table from saved measurements without using CUDA"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.table:
        print_table(json.loads(args.table.read_text()))
        return
    import transformers

    from sparkfuse.runtime import toolchain

    gpu = torch.cuda.get_device_name()
    if "GB10" not in gpu:
        raise RuntimeError(f"this benchmark requires DGX Spark GB10; found {gpu}")
    report = {
        "command": "python -m tools.stacked_bert_panel",
        "source_sha256": source_id(),
        "env": {
            "gpu": gpu,
            "compute_capability": torch.cuda.get_device_capability(),
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).strip(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "nvcc": toolchain()[1].strip().splitlines()[-2:],
            "transformers": transformers.__version__,
        },
        "workload": {
            "layers": 4,
            "batch": 1,
            "tokens": 33,
            "hidden": 768,
            "held_out": 8,
            "outputs": 8,
        },
        "cases": [],
    }
    for seed in SEEDS:
        print(f"Validating and measuring seed {seed} ...", flush=True)
        report["cases"].append(case(seed))
    # One symbol table for both seeds; unabridged Kineto names, not whole traces.
    symbols = sorted(
        {k for c in report["cases"] for p in c["profiles"].values() for k in p["kernel_names"]}
    )
    report["kernel_symbols"] = symbols
    for c in report["cases"]:
        for p in c["profiles"].values():
            p["by_symbol"] = {symbols.index(k): v for k, v in p.pop("kernel_names").items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print_table(report)
    print(args.output)


if __name__ == "__main__":
    main()
