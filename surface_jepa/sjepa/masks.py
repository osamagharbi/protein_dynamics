"""Which tokens are context and which are targets. Tokens are indexed s * K + k (slot s, anchor k).

random  PointTube-JEPA: a random 75 % of all space-time tubes
tube    V-JEPA's "random-tube" ablation: 75 % of the anchors, hidden in every slot
block   V-JEPA's multi-block: the union of large surface patches, hidden in every slot; alternately
        short-range (8 blocks of 15 %, 75 % hidden) and long-range (2 blocks of 70 %, 87.5 % hidden)
s2d     static to dynamic: context = all anchors of slot 0 built from ONE frame, targets = 75 % of the
        tokens of all later slots. The encoder that remains needs a single structure.
"""
import torch


def make(kind, centres, step, rng_gen=None):
    """centres (B, S, K, 3) -> context (B, n_c), target (B, n_t) token indices (equal counts per sample)."""
    B, S, K, _ = centres.shape
    dev = centres.device
    tok = lambda anchors, slots: (slots[None, :, None] * K + anchors[:, None, :]).reshape(B, -1)
    all_s = torch.arange(S, device=dev)
    if kind == "random":
        p = torch.rand(B, S * K, device=dev, generator=rng_gen).argsort(1); n = int(0.75 * S * K)
        return p[:, n:], p[:, :n]
    if kind == "tube":
        p = torch.rand(B, K, device=dev, generator=rng_gen).argsort(1); n = int(0.75 * K)
        return tok(p[:, n:], all_s), tok(p[:, :n], all_s)
    if kind == "block":
        n_blocks, size, hide = ((8, 0.15, 0.75), (2, 0.70, 0.875))[step % 2]
        x = centres.mean(1)                                                            # (B, K, 3)
        b = torch.rand(B, K, device=dev, generator=rng_gen).argsort(1)[:, :n_blocks]
        d = torch.cdist(torch.gather(x, 1, b[..., None].expand(-1, -1, 3)), x)         # (B, n_blocks, K)
        rank = d.argsort(-1).argsort(-1).float() / K                                   # 0 = centre of the block
        score = (rank / size).min(1).values                                            # <= 1 inside a block
        p = score.argsort(1); n = int(hide * K)
        return tok(p[:, n:], all_s), tok(p[:, :n], all_s)
    if kind == "s2d":
        ctx = torch.arange(K, device=dev)[None].expand(B, -1)
        p = torch.rand(B, (S - 1) * K, device=dev, generator=rng_gen).argsort(1); n = int(0.75 * (S - 1) * K)
        return ctx, K + p[:, :n]
    raise ValueError(kind)
