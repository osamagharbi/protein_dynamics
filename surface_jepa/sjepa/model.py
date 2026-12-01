"""Surface-tube JEPA: tube tokenizer, transformer encoder, lightweight predictor, optional point decoder."""
import torch
import torch.nn.functional as F
from torch import nn

from .data import N_FEATURES

HAS_SDPA = hasattr(F, "scaled_dot_product_attention")


class Block(nn.Module):
    def __init__(self, d, heads, drop_path=0.0):
        super().__init__()
        self.h, self.n1, self.n2, self.dp = heads, nn.LayerNorm(d), nn.LayerNorm(d), drop_path
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def path(self, x):
        if not self.training or self.dp == 0:
            return x
        keep = 1 - self.dp
        return x * (torch.rand(len(x), 1, 1, device=x.device) < keep) / keep

    def forward(self, x, bias=None):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if HAS_SDPA:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        else:
            w = (q @ k.transpose(-1, -2)) * (D // self.h) ** -0.5
            a = torch.softmax(w if bias is None else w + bias, -1).to(v.dtype) @ v
        x = x + self.path(self.out(a.transpose(1, 2).reshape(B, L, D)))
        return x + self.path(self.mlp(self.n2(x)))


class Tokenizer(nn.Module):
    """One tube (its surface points: position, normal, element, frame) -> one token (PointNet, max pool)."""

    def __init__(self, d, f):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(f, 128), nn.GELU(), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, d))
        self.b = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def forward(self, x):
        return self.b(self.a(x).amax(-2))


def position(d):
    return nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))


class RelativeBias(nn.Module):
    """Attention bias from the pairwise distance (radial basis, A) and time difference: the encoder knows the
    geometry of the surface but no absolute position, so a token cannot simply encode where it is."""

    def __init__(self, heads, n_rbf=16, rmax=40.0):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0, rmax, n_rbf)); self.gamma = (n_rbf / rmax) ** 2 / 2
        self.net = nn.Sequential(nn.Linear(n_rbf + 2, 32), nn.GELU(), nn.Linear(32, heads))

    def forward(self, p):
        x, t = p[..., :3].float() * 20, p[..., 3].float()
        d = (x[:, :, None] - x[:, None]).pow(2).sum(-1).add(1e-6).sqrt()
        dt = (t[:, :, None] - t[:, None])[..., None]
        return self.net(torch.cat([torch.exp(-self.gamma * (d[..., None] - self.mu) ** 2), dt, dt.abs()], -1)).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    """geom/pos "inv"/"rel" (default): SE(3)-invariant; "xyz"/"abs": coordinates in the tokens and absolute
    positions added before every layer, as PointTube-JEPA."""

    def __init__(self, d=384, depth=8, heads=6, drop_path=0.1, geom="inv", pos="rel"):
        super().__init__()
        self.cfg = dict(d=d, depth=depth, heads=heads, drop_path=drop_path, geom=geom, pos=pos)
        self.tok, self.norm = Tokenizer(d, N_FEATURES[geom]), nn.LayerNorm(d)
        self.pos = position(d) if pos == "abs" else RelativeBias(heads)
        self.blocks = nn.ModuleList(Block(d, heads, drop_path * i / max(1, depth - 1)) for i in range(depth))

    def forward(self, tokens, xyzt):
        x, p = tokens, self.pos(xyzt)
        for b in self.blocks:
            x = b(x + p) if self.cfg["pos"] == "abs" else b(x, p)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, d=384, w=192, depth=6, heads=6):
        super().__init__()
        self.inp, self.pos, self.mask = nn.Linear(d, w), position(w), nn.Parameter(torch.zeros(1, 1, w))
        nn.init.normal_(self.mask, std=0.02)
        self.blocks = nn.ModuleList(Block(w, heads) for _ in range(depth))
        self.norm, self.out = nn.LayerNorm(w), nn.Linear(w, d)

    def forward(self, ctx, ctx_xyzt, tgt_xyzt, features=False):
        x = torch.cat([self.inp(ctx) + self.pos(ctx_xyzt), self.mask + self.pos(tgt_xyzt)], 1)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x[:, ctx.shape[1]:])
        return x if features else self.out(x)


class PointDecoder(nn.Module):
    """Reconstruction control (masked autoencoding): the points of a hidden tube, frame by frame."""

    def __init__(self, w=192, m=16, frames=3):
        super().__init__()
        self.m, self.frames, self.net = m, frames, nn.Sequential(nn.Linear(w, 384), nn.GELU(), nn.Linear(384, 3 * m * frames))

    def forward(self, x):
        return self.net(x).reshape(*x.shape[:-1], self.frames, self.m, 3)


def chamfer(a, b):
    d = torch.cdist(a.float(), b.float())
    return d.amin(-1).mean() + d.amin(-2).mean()


def xyzt(centres):
    """(B, S, K, 3) A -> (B, S*K, 4): positions in units of 20 A, time in [0, 1]."""
    B, S, K, _ = centres.shape
    t = torch.arange(S, device=centres.device, dtype=centres.dtype)[None, :, None, None].expand(B, S, K, 1) / max(S - 1, 1)
    return torch.cat([centres / 20, t], -1).reshape(B, S * K, 4)


def pick(x, idx):
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))
