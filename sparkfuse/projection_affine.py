"""Ordered biased signed-projection tails with an explicit BF16/FP16 output boundary."""

import operator

import torch

from .native import IndexRegion
from .token_quant import _dense, _is

A = torch.ops.aten
TYPES = {torch.float16: "f16", torch.bfloat16: "bf16"}


def _placement(sites, pos):
    """One legal FX instruction position; do not introduce a cycle or move past a live reader."""
    members = {v for _, nodes, _, _, _ in sites for v in nodes}
    if len(members) != sum(len(s[1]) for s in sites):
        return None
    inputs = {v for args, *_ in sites for v in args}
    if members & inputs:
        return None
    readers = {u for t in members for u in t.users if u not in members}
    if not readers:
        return None
    anchor = min((*readers, max((s[1][-1] for s in sites), key=pos.get)), key=pos.get)
    return anchor if max(pos[n] for n in inputs) < pos[anchor] else None


def match(end, dev):
    if not _is(end, A.to.dtype, 2) or end.args[1] not in TYPES or not end.users:
        return None
    bias_add = end.args[0]
    if not _is(bias_add, A.add.Tensor, 2):
        return None
    full, bias = bias_add.args
    if not _is(full, A.mul.Tensor, 2):
        return None
    first, channel = full.args
    if not _is(first, A.mul.Tensor, 2):
        return None
    cast, row = first.args
    if not _is(cast, A.to.dtype, 2) or cast.args[1] is not torch.float32:
        return None
    acc = cast.args[0]
    val = getattr(acc, "meta", {}).get("val")
    if not isinstance(val, torch.Tensor) or val.ndim != 2:
        return None
    m, n = val.shape
    if not all(type(k) is int and k > 0 for k in (m, n)) or m * n > 2**28:
        return None
    shapes = []
    for arg in (channel, bias):
        v = getattr(arg, "meta", {}).get("val")
        if (
            not isinstance(v, torch.Tensor)
            or tuple(v.shape) not in ((n,), (1, n))
            or not _dense(arg, tuple(v.shape), torch.float32, dev)
        ):
            return None
        shapes.append(tuple(v.shape))
    if not (
        _dense(acc, (m, n), torch.int32, dev)
        and _dense(row, (m, 1), torch.float32, dev)
        and _dense(end, (m, n), end.args[1], dev)
        and all(_dense(t, (m, n), torch.float32, dev) for t in (cast, first, full, bias_add))
    ):
        return None
    nodes = (cast, first, full, bias_add, end)
    members = set(nodes)
    guards = []
    for t in nodes[:-1]:
        for u in t.users:
            if u.op == "call_function" and u.target == A._assert_tensor_metadata.default:
                if (
                    u.args != (t,)
                    or u.users
                    or u.kwargs != {"dtype": torch.float32, "device": dev, "layout": torch.strided}
                ):
                    return None
                guards.append(u)
    members.update(guards)
    role_names = ("cast", "row_scaled", "output", "biased", "narrow")
    visible = [
        (t, role)
        for t, role in zip(nodes, role_names, strict=True)
        if any(u not in members for u in t.users)
    ]
    if not visible or visible[-1][0] is not end:
        return None
    # Keep end last: placement uses each branch's final value and all external consumers.
    return (
        (acc, row, channel, bias),
        (*nodes[:-1], *guards, end),
        visible,
        (m, n),
        (*shapes, TYPES[end.args[1]]),
    )


def choose(gm, dev):
    pos = {n: j for j, n in enumerate(gm.graph.nodes)}
    groups = {}
    for node in gm.graph.nodes:
        s = match(node, dev)
        if s is not None:
            groups.setdefault(s[0][1], []).append(s)
    for sites in groups.values():
        for i, first in enumerate(sites):
            group = [first]
            anchor = _placement(group, pos)
            if anchor is None:
                continue
            for other in sites[i + 1 :]:
                if sum(x[3][0] * x[3][1] for x in (*group, other)) > 2**28:
                    continue
                at = _placement([*group, other], pos)
                if at is not None:
                    group.append(other)
                    anchor = at
                if len(group) == 4:
                    break
            return group, anchor
    return None


def emit(branches, *, packed=False):
    total = sum(n for _, n, _, _ in branches)
    m = branches[0][0]
    params = []
    casts = []
    out = []
    body = []
    start = offset = 0

    def arg(ty, name):
        casts.append(f"({ty}*)p[{len(params)}]")
        params.append(f"{ty}* {name}")

    arg("const float", "row")
    if packed:
        arg("const int", "packed")
    for j, (_, n, roles, dt) in enumerate(branches):
        if not packed:
            arg("const int", f"a{j}")
        arg("const float", f"c{j}")
        arg("const float", f"b{j}")
        blocks = (m * n + 127) // 128
        val = f"packed[(i/{n})*{total}+{offset}+i%{n}]" if packed else f"a{j}[i]"
        ty, cv = (
            ("__nv_bfloat16", "__float2bfloat16_rn")
            if dt == "bf16"
            else ("__half", "__float2half_rn")
        )
        body += [
            f"    if (blockIdx.x < {start + blocks}u) {{",
            f"        const int i=(int(blockIdx.x)-{start})*128+int(threadIdx.x);",
            f"        if (i >= {m * n}) return;",
            f"        const int v={val};",
            "        const float a=__int2float_rn(v);",
            f"        const float r=__fmul_rn(a,row[i/{n}]);",
            f"        const float o=__fmul_rn(r,c{j}[i%{n}]);",
            f"        const float b=__fadd_rn(o,b{j}[i%{n}]);",
        ]
        values = {
            "cast": ("float", "a"),
            "row_scaled": ("float", "r"),
            "output": ("float", "o"),
            "biased": ("float", "b"),
            "narrow": (ty, cv + "(b)"),
        }
        for role in roles:
            kind, expr = values[role]
            out.append((kind, f"{role}{j}"))
            body.append(f"        {role}{j}[i]={expr};")
        body += ["        return;", "    }"]
        start += blocks
        offset += n
    for a in out:
        arg(*a)
    kernel = "packed_affine_projection" if packed else "grouped_affine_projection"
    return (
        "#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"
        + f"__global__ void {kernel}("
        + ",".join(params)
        + ") {\n"
        + "\n".join(body)
        + "\n}\n"
        + f'extern "C" int launch(void** p,int,void* stream) {{\n    {kernel}<<<{start},128,0,(cudaStream_t)stream>>>('
        + ",".join(casts)
        + ");\n    return int(cudaGetLastError());\n}\n"
    )


def pack_group(gm, sites, members, dev, serial):
    accs = [site[0][0] for site in sites]
    if len(accs) < 2 or not all(_is(a, A._int_mm.default, 2) for a in accs):
        return None
    lhs = accs[0].args[0]
    if any(a.args[0] is not lhs for a in accs):
        return None
    graph = gm.graph
    pos = {n: i for i, n in enumerate(graph.nodes)}
    first = min(accs, key=pos.get)
    weights, guards = [], []
    for acc in accs:
        rhs = acc.args[1]
        if rhs.op != "get_attr" or pos[rhs] >= pos[first]:
            return None
        parent, _, attr = rhs.target.rpartition(".")
        w = gm.get_submodule(parent)._buffers.get(attr)
        if (
            not isinstance(w, torch.Tensor)
            or w.dtype != torch.int8
            or w.device != dev
            or w.ndim != 2
        ):
            return None
        lv = getattr(lhs, "meta", {}).get("val")
        if not isinstance(lv, torch.Tensor) or lv.ndim != 2:
            return None
        m, k = lv.shape
        n = w.shape[1]
        if (
            not _dense(lhs, (m, k), torch.int8, dev)
            or w.shape[0] != k
            or w.stride() not in ((1, k), (n, 1))
            or m <= 16
            or k % 64
            or n % 8
            or k * 128**2 >= 2**31
        ):
            return None
        for u in acc.users:
            if u in members:
                continue
            if not (
                u.op == "call_function"
                and u.target == A._assert_tensor_metadata.default
                and u.args == (acc,)
                and not u.users
                and u.kwargs == {"dtype": torch.int32, "device": dev, "layout": torch.strided}
            ):
                return None
            guards.append(u)
        weights.append(w)
    total = sum(w.shape[1] for w in weights)
    if max(m, k) * total > 2**28:
        return None
    name = f"_sparkfuse_packed_rhs_{serial}"
    # Transposed cat gives the frozen [K,sum(N)] operand physical stride (1,K).
    gm.register_buffer(name, torch.cat([w.t() for w in weights]).t())
    with graph.inserting_before(first):
        mm = graph.call_function(A._int_mm.default, (lhs, graph.get_attr(name)))
    members.update((*accs, *guards))
    return mm, total


def fuse_affine(gm, dev, *, pack):
    records = []
    graph = gm.graph
    while (choice := choose(gm, dev)) is not None:
        sites, anchor = choice
        row = sites[0][0][1]
        members = {node for _, nodes, *_ in sites for node in nodes}
        packed = pack_group(gm, sites, members, dev, len(records)) if pack else None
        rows = sites[0][3][0]
        inputs = [(row, (rows, 1), "f32")]
        if packed is not None:
            mm, total = packed
            inputs.append((mm, (rows, total), "i32"))
        outputs, branches = [], []
        for (acc, _, channel, bias), _, visible, shape, (ch, bs, dt) in sites:
            if packed is None:
                inputs.append((acc, shape, "i32"))
            inputs.extend(((channel, ch, "f32"), (bias, bs, "f32")))
            outputs.extend((v, shape, dt if role == "narrow" else "f32") for v, role in visible)
            branches.append((*shape, [role for _, role in visible], dt))
        ins, ish, idt = zip(*inputs)
        live, osh, odt = zip(*outputs)
        p = IndexRegion(ish, osh, idt, odt, dev, emit(branches, packed=packed is not None))
        label = f"_sparkfuse_affine_projection_{len(records)}"
        gm.add_module(label, p)
        with graph.inserting_before(anchor):
            call = graph.call_module(label, tuple(ins))
            for i, old in enumerate(live):
                y = graph.call_function(operator.getitem, (call, i))
                y.meta = dict(old.meta)
                for user in list(old.users):
                    if user not in members:
                        user.replace_input_with(old, y)
        ordered = [n for n in graph.nodes if n in members]
        for n in reversed(ordered):
            graph.erase_node(n)
        records.append("packed_int32_affine" if packed is not None else "grouped_int32_affine")
    if records:
        graph.lint()
        gm.recompile()
    return records
