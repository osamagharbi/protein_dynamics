"""SIGReg, the sketched isotropic-Gaussian regulariser (LeJEPA, arXiv:2511.08544), in the form used by
PointTube-JEPA (arXiv:2608.24093; github.com/Leoxu3/PointTube-JEPA, MIT, itself adapted from LeWorldModel,
Copyright (c) 2026 Lucas Maes, MIT License). Re-implemented here."""
import torch
from torch import nn


class SIGReg(nn.Module):
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        t = torch.linspace(0, 3, knots); w = torch.full((knots,), 2 * 3 / (knots - 1)); w[[0, -1]] = 3 / (knots - 1)
        phi = torch.exp(-t ** 2 / 2)
        self.num_proj = num_proj
        self.register_buffer("t", t); self.register_buffer("phi", phi); self.register_buffer("w", w * phi)

    def forward(self, z):
        """z (S, B, D): for every token position, the B samples should look like N(0, I)."""
        z = z.float()
        A = torch.randn(z.shape[-1], self.num_proj, device=z.device); A = A / A.norm(dim=0).clamp_min(1e-12)
        x = (z @ A)[..., None] * self.t                                                # (S, B, J, knots)
        err = (x.cos().mean(1) - self.phi) ** 2 + x.sin().mean(1) ** 2
        return ((err @ self.w) * z.shape[1]).mean()
