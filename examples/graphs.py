from torch import nn
from torch.nn import functional as F


class ResidualNorm(nn.Module):
    def __init__(self, expose=False):
        super().__init__()
        self.expose = expose

    def forward(self, x, skip, w):
        r = x + skip
        y = F.rms_norm(r, (x.shape[-1],), w, 1e-6)
        return (y, r) if self.expose else y
