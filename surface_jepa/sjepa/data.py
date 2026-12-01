"""Surface clips on the GPU: random clips of random proteins, anchors, surface tubes."""
import json

import numpy as np
import torch

from .common import DATA, directions
from .prep import CLIP, N_CLIPS

FRAMES_PER_SLOT = 3


class ClipBank:
    """Every protein of a set in host memory (about 15 MB each, int16)."""

    def __init__(self, names, device="cuda", min_anchors=64, limit=0):
        self.names, self.device, self.P, self.small = [], device, [], 0
        for n in names[:limit or None]:
            f = DATA / "proteins" / f"{n}.npz"
            if not f.is_file():
                continue
            z = np.load(f)
            p = {k: z[k] for k in ("pts", "dir", "elem", "res", "rsa")}
            p["anchor_res"] = np.where(p["rsa"] > 0.10)[0]
            if len(p["anchor_res"]) < min_anchors:        # too small: anchors would repeat and leak between context and target
                self.small += 1
                continue
            self.P.append(p); self.names.append(n)
        self.dirs = torch.from_numpy(directions()).to(device)
        if not self.P:
            raise SystemExit(f"no processed proteins found in {DATA / 'proteins'}")

    def __len__(self):
        return len(self.P)

    def sample(self, B, T, N, K, rng, mode="video"):
        """B clips of T consecutive frames (numpy, thread-safe). mode: video | static (first frame
        repeated) | shuffle (frames in random order)."""
        pts, dr, el, an = [], [], [], []
        for i in rng.integers(len(self.P), size=B):
            p = self.P[i]
            s = int(rng.integers(3 * N_CLIPS)) * CLIP + int(rng.integers(CLIP - T + 1))
            fr = np.arange(s, s + T)
            if mode == "static":
                fr = np.full(T, s)
            elif mode == "shuffle":
                fr = rng.permutation(fr)
            q = rng.choice(p["pts"].shape[1], N, replace=False)      # points are in random order in every frame
            pts.append(p["pts"][fr][:, q]); dr.append(p["dir"][fr][:, q]); el.append(p["elem"][fr][:, q])
            res = p["res"][np.ix_(fr, p["anchor_res"])].astype(np.float32) / 100
            an.append(res[:, fps(res.mean(0), K, rng)])
        return [np.stack(v) for v in (pts, dr, el, an)]

    def to_device(self, arrays):
        """-> pts (B,T,N,3) A, normals, elements, anchors (B,T,K,3) A."""
        p, d, e, a = (torch.from_numpy(v).to(self.device, non_blocking=True) for v in arrays)
        return p.float() / 100, self.dirs[d.long()], e.long(), a


def fps(x, k, rng):
    """Farthest-point sampling of k distinct rows (len(x) >= k)."""
    idx = np.empty(k, np.int64); idx[0] = rng.integers(len(x)); d = ((x - x[idx[0]]) ** 2).sum(1)
    for j in range(1, k):
        idx[j] = int(d.argmax())
        d = np.minimum(d, ((x - x[idx[j]]) ** 2).sum(1))
    return idx


def random_rotation(B, device):
    q = torch.randn(B, 4, device=device); q = q / q.norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                        2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(B, 3, 3)


def augment(pts, nrm, anchors):
    """One random rotation per clip (surfaces have no canonical orientation), centred on the clip."""
    B = len(pts); R = random_rotation(B, pts.device); c = anchors.mean((1, 2), keepdim=True)
    rot = lambda v: torch.einsum("btni,bij->btnj", v, R)
    return rot(pts - c), rot(nrm), rot(anchors - c)


def tubes(pts, nrm, elem, anchors, m=16, radius=8.0, geom="inv"):
    """Surface tubes. Slot s = frames 3s..3s+2; a tube = the m surface points nearest to the anchor's
    position in the slot's middle frame, in each of the slot's frames (a fixed ball, so motion through it
    is visible). -> features (B, S, K, 3m, F), centres (B, S, K, 3), relative points (B, S, K, 3m, 3).
    geom "inv": rotation-invariant description relative to the tube's mean normal (height, lateral distance,
    distance, two normal angles); "xyz": raw offsets and normals (as PointTube-JEPA)."""
    B, T, N, _ = pts.shape; S, K = T // FRAMES_PER_SLOT, anchors.shape[2]
    c = anchors[:, 1::FRAMES_PER_SLOT][:, :S]                                          # (B, S, K, 3)
    cf = c.repeat_interleave(FRAMES_PER_SLOT, 1)                                       # (B, T, K, 3)
    P, Q, E = pts.reshape(B * T, N, 3), nrm.reshape(B * T, N, 3), elem.reshape(B * T, N)
    C = cf.reshape(B * T, K, 3)
    idx = torch.cdist(C, P).topk(m, dim=-1, largest=False).indices                     # (BT, K, m)
    take = lambda v: torch.gather(v[:, None].expand(-1, K, -1, -1), 2, idx[..., None].expand(-1, -1, -1, v.shape[-1]))
    rel = (take(P) - C[:, :, None]) / radius
    rel = rel * (rel.norm(dim=-1, keepdim=True).clamp(min=1.5) / 1.5).reciprocal()     # sparse region: far points are pulled in
    q = take(Q)
    e = torch.nn.functional.one_hot(torch.gather(E[:, None].expand(-1, K, -1), 2, idx), 4).float()
    off = torch.eye(3, device=pts.device).repeat(B * S, 1)[:, None, None].expand(-1, K, m, -1)
    merge = lambda v: v.reshape(B, S, FRAMES_PER_SLOT, K, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, S, K, FRAMES_PER_SLOT * m, -1)
    if geom == "inv":                                                                  # axis: mean normal of the slot's middle frame
        axis = torch.nn.functional.normalize(q.reshape(B, S, FRAMES_PER_SLOT, K, m, 3)[:, :, 1].mean(-2), dim=-1, eps=1e-6)
        axis = axis.repeat_interleave(FRAMES_PER_SLOT, 1).reshape(B * T, K, 1, 3)
        h = (rel * axis).sum(-1, keepdim=True); r = rel.norm(dim=-1, keepdim=True)
        g = torch.cat([h, (r ** 2 - h ** 2).clamp_min(1e-8).sqrt(), r, (q * axis).sum(-1, keepdim=True), (q * rel).sum(-1, keepdim=True) / r.clamp_min(1e-3)], -1)
    else:
        g = torch.cat([rel, q], -1)
    return merge(torch.cat([g, e, off], -1)), c, merge(rel)


N_FEATURES = {"inv": 12, "xyz": 13}


def load_splits():
    return json.loads((DATA / "splits.json").read_text())
