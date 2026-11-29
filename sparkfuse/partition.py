"""Partition a static inference export; unmatched operations remain in the FX module."""

import torch

from .ir import Unsupported
from .projection_affine import fuse_affine
from .shared_quant import share
from .token_quant import fuse_token_quant


def partition_export(ep, *, share_inputs=True, pack_weights=True, device="cuda"):
    """Weights are frozen at compile time. All tensor arguments retain their export guards."""
    gm = ep.module()
    if ep.range_constraints or any(
        s.kind.name != "USER_OUTPUT" for s in ep.graph_signature.output_specs
    ):
        raise Unsupported("requires a static functional inference export")
    if any(
        getattr(getattr(n.target, "_schema", None), "is_mutable", False) for n in gm.graph.nodes
    ):
        raise Unsupported("requires a graph without mutations")
    dev = torch.device(device)
    if dev.type != "cuda":
        return gm, []
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    records = share(gm, dev) if share_inputs else []
    records.extend(fuse_token_quant(gm, dev))
    records.extend(fuse_affine(gm, dev, pack=pack_weights))
    return gm, records
