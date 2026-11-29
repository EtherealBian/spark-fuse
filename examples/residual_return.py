"""Change only the public return; inspect the actual FX outputs and CUDA stores on CPU."""

import re
from pathlib import Path

import torch

from examples.graphs import ResidualNorm
from sparkfuse import Schedule, generate, lower


def main():
    args = torch.ones(2, 65), torch.ones(2, 65), torch.ones(65)
    model = ResidualNorm().eval()
    dest = Path("build/residual")
    dest.mkdir(parents=True, exist_ok=True)
    for expose in (False, True):
        model.expose = expose
        ep = torch.export.export(model, args)
        plan = lower(ep)
        cuda = generate(plan, Schedule(cache=True))
        # Regression: returning the sum must add a real write for the add node,
        # not just an unused pointer or a second copy of the normalized output.
        stores = re.findall(r"^out(\d+)\[pos\] = (.+);$", cuda, re.MULTILINE)
        assert [i for i, _ in stores] == (["0", "1"] if expose else ["0"])
        if expose:
            assert plan.vals[plan.outputs[1]].op == "add" and stores[0][1] != stores[1][1]
        path = dest / ("with_residual.cu" if expose else "normalized.cu")
        path.write_text(cuda)
        print(f"\n{next(n for n in ep.graph.nodes if n.op == 'output').args[0]} -> {path}")
        print(next(line for line in cuda.splitlines() if line.startswith("__global__")))
        print("\n".join(line for line in cuda.splitlines() if line.startswith("out")))


if __name__ == "__main__":
    main()
