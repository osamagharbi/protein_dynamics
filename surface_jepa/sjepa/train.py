"""Pre-training.   python -m sjepa.train --arm ptj --seed 0 [--smoke] [--stop-after-minutes 1100]

Arms (ARMS): what is hidden (mask), what is predicted (target), what prevents collapse (reg), what the
clip contains (clip). Everything else is identical: network, data, number of steps, augmentation.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from . import masks
from .common import RUNS, atomic_save, seed_all, write_json
from .data import ClipBank, augment, load_splits, tubes
from .model import Encoder, PointDecoder, Predictor, chamfer, pick, xyzt
from .sigreg import SIGReg

ARMS = {  # name: (mask, reg, target, clip)
    "ptj": ("random", "vicreg", "latent", "video"),            # PointTube-JEPA's task
    "vjepa": ("block", "ema+vicreg", "latent", "video"),       # V-JEPA's task: large blocks, EMA teacher
    "block": ("block", "vicreg", "latent", "video"),           # V-JEPA's masks without a teacher
    "s2d": ("s2d", "vicreg", "latent", "video"),               # one static frame -> features of the moving clip
    "ptj_static": ("random", "vicreg", "latent", "static"),    # controls: no motion in the clip ...
    "block_static": ("block", "vicreg", "latent", "static"),
    "ptj_shuffle": ("random", "vicreg", "latent", "shuffle"),  # ... no time order ...
    "mae": ("random", "none", "points", "video"),              # ... reconstruction instead of latent prediction
    "ptj_pub": ("random", "sigreg", "latent", "video"),        # anti-collapse terms exactly as published (health check only)
    "vjepa_pub": ("block", "ema", "latent", "video"),
}
CFG = dict(T=24, N=1024, K=64, m=16, B=32, steps=60000, warmup=2000, lr=3e-4, min_lr=1e-6, wd=0.05, clip=1.0, drop_path=0.1,
           d=384, depth=8, heads=6, pw=192, pdepth=6, sig_weight=0.01, sig_tokens=128, sig_mode="batch", w_pred=0.5, geom="inv", pos="rel", beta=2.0, ema=(0.998, 1.0), log=200, save_minutes=20)
SMOKE = dict(B=4, steps=60, warmup=10, log=20, d=96, depth=2, heads=4, pw=96, pdepth=2, sig_tokens=64)


def health(z):
    """z (B, L, D): effective rank of all tokens, of the tokens after removing each clip's mean, and the
    share of variance that is BETWEEN clips (1 = every token of a clip is the same: token collapse)."""
    z = z.detach().float(); w = z - z.mean(1, keepdim=True); tot = z.reshape(-1, z.shape[-1]).var(0).sum()
    take = lambda v: v.reshape(-1, v.shape[-1])[torch.randperm(v.shape[0] * v.shape[1], device=v.device)[:2048]]
    return {"std": float(take(z).std(0).mean()), "rank": effective_rank(take(z)), "rank_within": effective_rank(take(w)),
            "between": float(1 - w.pow(2).mean((0, 1)).sum() / tot.clamp_min(1e-9))}


def vicreg(z, w_var=1.0, w_cov=0.04):
    """Variance hinge + off-diagonal covariance (VICReg, arXiv:2105.04906) over tokens."""
    z = z - z.mean(0); std = (z.var(0) + 1e-4).sqrt(); c = (z.T @ z) / (len(z) - 1)
    return w_var * torch.relu(1 - std).mean() + w_cov * (c.pow(2).sum() - c.diagonal().pow(2).sum()) / z.shape[1]


def effective_rank(z):
    s = torch.linalg.svdvals((z - z.mean(0)).float()); p = s ** 2 / (s ** 2).sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


class Pretrain(torch.nn.Module):
    def __init__(self, c, arm):
        super().__init__()
        self.c, (self.mask, self.reg, self.target, self.clip_mode) = c, arm
        self.enc = Encoder(c["d"], c["depth"], c["heads"], c["drop_path"], c["geom"], c["pos"])
        self.pred = Predictor(c["d"], c["pw"], c["pdepth"], c["heads"])
        self.dec = PointDecoder(c["pw"], c["m"]) if self.target == "points" else None
        self.ema, self.vic = self.reg.startswith("ema"), "vicreg" in self.reg
        if self.ema:
            self.teacher = Encoder(c["d"], c["depth"], c["heads"], 0.0, c["geom"], c["pos"])
            self.teacher.load_state_dict(self.enc.state_dict()); self.teacher.requires_grad_(False)
        self.sig = SIGReg()

    def forward(self, f, c, rel, step, f_static=None):
        """f (B,S,K,P,13) tube points, c centres. -> loss, log values, full-clip latents."""
        B, S, K = f.shape[:3]
        ctx, tgt = masks.make(self.mask, c, step)
        pos, flat = xyzt(c), f.reshape(B, S * K, *f.shape[3:])
        tok = self.enc.tok(flat)
        ctok = tok
        if self.mask == "s2d":                                        # context tubes of slot 0 built from one frame
            ctok = self.enc.tok(f_static.reshape(B, K, *f.shape[3:]))
        h = self.enc(pick(ctok, ctx), pick(pos, ctx))
        out = self.pred(h, pick(pos, ctx), pick(pos, tgt), features=self.target == "points")
        log = {}
        if self.target == "points":
            p = self.dec(out); r = rel.reshape(B, S * K, 3, self.c["m"], 3)
            r = torch.gather(r, 1, tgt[..., None, None, None].expand(-1, -1, 3, self.c["m"], 3))
            loss = chamfer(p.reshape(-1, self.c["m"], 3), r.reshape(-1, self.c["m"], 3)); z = h
            return loss, {"loss_pred": loss.detach()}, z
        if self.ema:
            with torch.no_grad():
                z = self.teacher(self.teacher.tok(flat), pos)
            y = F.layer_norm(pick(z, tgt).float(), (z.shape[-1],))
            loss = F.l1_loss(out.float(), y)
        else:
            z = self.enc(tok, pos)
            y = F.layer_norm(pick(z, tgt).float(), (z.shape[-1],))
            loss = F.mse_loss(out.float(), y) * self.c["w_pred"] if self.vic else F.smooth_l1_loss(out.float(), y, beta=self.c["beta"])
        log["loss_pred"] = loss.detach()
        with torch.no_grad():                         # share of the target's variance (over tokens) that is predicted; 0 = the mean
            log["r2"] = 1 - (out.float() - y).pow(2).mean() / (y - y.mean((0, 1))).pow(2).mean().clamp_min(1e-9)
        if self.vic:                                  # on all tokens of the batch; with a teacher: on the student's context tokens
            u = (h if self.ema else z).float().reshape(-1, z.shape[-1])
            with torch.autocast(f.device.type, enabled=False):
                v = vicreg(u[torch.randperm(len(u), device=f.device)[:4096]])
            log["loss_sig"] = v.detach(); loss = loss + v
        if self.reg == "sigreg":
            t = torch.randperm(S * K, device=f.device)[: self.c["sig_tokens"]]
            with torch.autocast(f.device.type, enabled=False):
                u = z[:, t].transpose(0, 1)                           # (tokens, B, D)
                s = self.sig(u)
                if self.c["sig_mode"] == "tokens":                    # + every clip's own tokens must spread too
                    s = 0.5 * (s + self.sig(u.transpose(0, 1)) * B / u.shape[0])
            log["loss_sig"] = s.detach(); loss = loss + self.c["sig_weight"] * s
        return loss, log, z

    @torch.no_grad()
    def update_teacher(self, m):
        for a, b in zip(self.teacher.parameters(), self.enc.parameters()):
            a.lerp_(b, 1 - m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=list(ARMS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--w-pred", type=float, default=0.0, help="weight of the prediction loss (0: the value chosen by sjepa.tune)"); ap.add_argument("--tag", default="")
    ap.add_argument("--stop-after-minutes", type=float, default=0); a = ap.parse_args()
    c = dict(CFG, **(SMOKE if a.smoke else {}))
    if a.steps:
        c["steps"] = a.steps
    tuned = RUNS / "tune.json"
    if a.w_pred:
        c["w_pred"] = a.w_pred
    elif tuned.is_file():
        c["w_pred"] = json.loads(tuned.read_text())["w_pred"]
    run = RUNS / f"{a.arm}_s{a.seed}{a.tag}{'_smoke' if a.smoke else ''}"; run.mkdir(parents=True, exist_ok=True)
    if (run / "encoder.pth").is_file():
        print(f"[{run.name}] already complete"); return 0
    dev = "cuda"; seed_all(a.seed); t_start = time.time()
    bank = ClipBank(load_splits()["pretrain"], dev, min_anchors=c["K"], limit=a.limit)
    model = Pretrain(c, ARMS[a.arm]).to(dev)
    mods = [model.enc, model.pred] + ([model.dec] if model.dec is not None else [])
    par = [p for m in mods for p in m.parameters()]
    opt = torch.optim.AdamW([{"params": [p for p in par if p.ndim > 1], "weight_decay": c["wd"]}, {"params": [p for p in par if p.ndim <= 1], "weight_decay": 0.0}], lr=c["lr"], betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler()
    step, log, ck = 0, [], run / "ckpt.pth"
    if ck.is_file():
        s = torch.load(ck, map_location="cpu")
        if s["arm"] != ARMS[a.arm] or s["cfg"] != c:
            raise SystemExit(f"{ck} was written with another configuration; remove {run} to restart")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        step, log = s["step"], s["log"]; print(f"[{run.name}] resumed at step {step}/{c['steps']}", flush=True)
    else:
        n = sum(p.numel() for p in model.enc.parameters())
        print(f"[{run.name}] {ARMS[a.arm]}; {len(bank)} proteins ({bank.small} too small), encoder {n / 1e6:.1f}M, {c['steps']} steps x {c['B']} clips "
              f"of {c['T']} frames, {c['T'] // 3 * c['K']} tokens", flush=True)

    def save():
        atomic_save({"arm": ARMS[a.arm], "cfg": c, "model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "log": log}, ck)

    pool = ThreadPoolExecutor(6); fetch = lambda s: pool.submit(bank.sample, c["B"], c["T"], c["N"], c["K"], np.random.default_rng([a.seed, s]), model.clip_mode)
    queue, ahead = [], 8
    t0 = t_save = time.time(); acc, n_acc, bad = {}, 0, 0
    while step < c["steps"]:
        while len(queue) < ahead:
            queue.append(fetch(step + len(queue)))
        arrays = queue.pop(0).result()
        lr = c["lr"] * step / c["warmup"] if step < c["warmup"] else c["min_lr"] + (c["lr"] - c["min_lr"]) * 0.5 * (1 + np.cos(np.pi * (step - c["warmup"]) / (c["steps"] - c["warmup"])))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        if model.ema:
            model.teacher.eval()
        torch.manual_seed(a.seed * 1_000_003 + step)
        with torch.no_grad():
            pts, nrm, el, an = bank.to_device(arrays)
            pts, nrm, an = augment(pts, nrm, an)
            f, ce, rel = tubes(pts, nrm, el, an, c["m"], geom=c["geom"])
            fs = tubes(pts[:, 1:2].repeat(1, 3, 1, 1), nrm[:, 1:2].repeat(1, 3, 1, 1), el[:, 1:2].repeat(1, 3, 1), an[:, 1:2].repeat(1, 3, 1, 1), c["m"], geom=c["geom"])[0] if model.mask == "s2d" else None
        with torch.autocast("cuda", dtype=torch.float16):
            loss, lg, z = model(f, ce, rel, step, fs)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(par, c["clip"]); scaler.step(opt); scaler.update()
        if not torch.isfinite(gn):
            bad += 1
        if model.ema:
            m0, m1 = c["ema"]; model.update_teacher(m0 + (m1 - m0) * step / c["steps"])
        step += 1
        for k, v in lg.items():
            acc[k] = acc.get(k, 0.0) + v
        n_acc += 1
        if step % c["log"] == 0 or step == c["steps"]:
            rec = {"step": step, "lr": lr, **health(z), "bad": bad, "s_per_step": (time.time() - t0) / n_acc}
            rec.update({k: float(v) / n_acc for k, v in acc.items()}); log.append(rec)
            print(f"[{run.name} {step}/{c['steps']}] " + " ".join(f"{k} {rec[k]:.4f}" for k in acc) + f" std {rec['std']:.3f} rank {rec['rank']:.0f} within {rec['rank_within']:.0f}/{z.shape[-1]} between-clip {rec['between']:.2f} "
                  f"{rec['s_per_step']:.3f} s/step ({rec['s_per_step'] * (c['steps'] - step) / 3600:.1f} h left) skipped {bad}", flush=True)
            if not np.isfinite(rec["loss_pred"]):
                raise SystemExit("loss is not finite")
            acc, n_acc, t0 = {}, 0, time.time()
        if time.time() - t_save > 60 * c["save_minutes"]:
            save(); t_save = time.time()
        if a.stop_after_minutes and time.time() - t_start > 60 * a.stop_after_minutes:
            save(); print(f"[{run.name}] time budget reached at step {step}", flush=True); return 3
    src = model.teacher if model.ema else model.enc                           # V-JEPA evaluates the EMA encoder
    atomic_save({"cfg": model.enc.cfg, "state": src.state_dict(), "train_cfg": c, "arm": a.arm, "seed": a.seed, "log": log}, run / "encoder.pth")
    write_json(run / "log.json", log); ck.unlink(missing_ok=True)
    print(f"[{run.name}] done", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
