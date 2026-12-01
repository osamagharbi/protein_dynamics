"""Evaluation on proteins never used for pre-training.

    python -m sjepa.probe features --run ptj_s0        frozen features of every protein -> runs/<run>/features.npz
    python -m sjepa.probe eval --run ptj_s0 [--base static esm]   probes -> results/<run>.json
    python -m sjepa.probe finetune --run ptj_s0        end-to-end fine-tuning  -> results/<run>_ft.json
    special runs: random_s0 (untrained encoder), static (descriptors of the structure only), esm (ESM-2)

Input of every residue task: ONE structure (the simulation's start frame); motion is only in the labels.
  regression      rmsf, neq, sasa_std, sasa_shift, sasa_kinetics_1ns     per-protein Pearson
  classification  chain / ligand / ion / nucleotide contact residues      per-protein ROC-AUC
  (experimental co-crystal contacts, not MD; proteins with >= 3 contact residues of that kind)
  fold            13 ECOD architectures, single-domain proteins           accuracy, macro-F1
Splits: heads are trained on `pretrain` proteins (100 / 10 / 2 % of them), chosen on `val`, reported on
`heldout` (200 proteins never seen in pre-training). `test` is not read by this program.
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from .common import DATA, RESULTS, RUNS, directions, seed_all, write_json
from .data import load_splits, tubes
from .model import Encoder, xyzt
from .prep import CLIP, CONTACTS, N_CLIPS, REG

FRACTIONS = [1.0, 0.1, 0.02]
SETS = ("pretrain", "val", "heldout")


def load_encoder(run, dev):
    if run.startswith("random"):
        seed_all(int(run.split("_s")[-1])); from .train import CFG
        e = Encoder(CFG["d"], CFG["depth"], CFG["heads"], 0.0, CFG["geom"], CFG["pos"])
    else:
        s = torch.load(RUNS / run / "encoder.pth", map_location="cpu"); e = Encoder(**dict(s["cfg"], drop_path=0.0)); e.load_state_dict(s["state"])
    return e.to(dev).eval()


def rotations(n=4):
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, 3, 3))); q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return torch.from_numpy(q).float()


@torch.no_grad()
def residue_features(enc, z, dirs, dev, m=16, max_tokens=512):
    """Every residue of the start structure is an anchor of one static tube -> (n, d)."""
    t = lambda k: torch.from_numpy(z[k]).to(dev)
    pts, nrm, el, an = t("p0_pts").float()[None] / 100, dirs[t("p0_dir").long()][None], t("p0_elem").long()[None], t("p0_res").float()[None] / 100
    rep = lambda v: v.repeat(1, 3, *([1] * (v.ndim - 2)))
    an = an - an.mean((1, 2), keepdim=True) * 0; c = an.mean((1, 2), keepdim=True)
    rots = rotations().to(dev) if enc.cfg["geom"] == "xyz" else torch.eye(3, device=dev)[None]
    out = 0
    for R in rots:
        f, ce, _ = tubes(rep((pts - c) @ R), rep(nrm @ R), rep(el), rep((an - c) @ R), m, geom=enc.cfg["geom"])
        with torch.autocast("cuda", dtype=torch.float16):
            out = out + enc(enc.tok(f[0].reshape(1, -1, *f.shape[3:])), xyzt(ce)).float()[0]
    return (out / len(rots)).cpu().numpy()


@torch.no_grad()
def clip_features(enc, z, dirs, dev, T=24, K=64, N=1024, n_clips=6, m=16):
    """Mean token of several moving clips (or of the static start structure when enc was trained on static clips)."""
    rng, F = np.random.default_rng(0), []
    a = np.where(z["rsa"] > 0.10)[0]
    for ci in np.linspace(0, 3 * N_CLIPS - 1, n_clips).round().astype(int):
        fr = np.arange(ci * CLIP, ci * CLIP + T); q = rng.choice(z["pts"].shape[1], N, replace=False)
        sel = rng.choice(a, K, replace=len(a) < K)
        pts = torch.from_numpy(z["pts"][fr][:, q]).to(dev).float()[None] / 100; nrm = dirs[torch.from_numpy(z["dir"][fr][:, q]).to(dev).long()][None]
        el = torch.from_numpy(z["elem"][fr][:, q]).to(dev).long()[None]; an = torch.from_numpy(z["res"][np.ix_(fr, sel)]).to(dev).float()[None] / 100
        c = an.mean((1, 2), keepdim=True); f, ce, _ = tubes(pts - c, nrm, el, an - c, m, geom=enc.cfg["geom"])
        with torch.autocast("cuda", dtype=torch.float16):
            F.append(enc(enc.tok(f.reshape(1, -1, *f.shape[3:])), xyzt(ce)).float()[0].mean(0))
    return torch.stack(F).mean(0).cpu().numpy()


def proteins():
    S = load_splits()
    return {k: [n for n in S[k] if (DATA / "proteins" / f"{n}.npz").is_file()] for k in SETS}, S


def features(args):
    dev = "cuda"; enc = load_encoder(args.run, dev); dirs = torch.from_numpy(directions()).to(dev); P, _ = proteins(); out = {}
    for k in SETS:
        for n in P[k]:
            z = np.load(DATA / "proteins" / f"{n}.npz"); z = {q: z[q] for q in z.files if q != "static"}
            out["r_" + n] = residue_features(enc, z, dirs, dev).astype(np.float16); out["c_" + n] = clip_features(enc, z, dirs, dev)
    d = RUNS / args.run; d.mkdir(parents=True, exist_ok=True); np.savez(d / "features.npz", **out)
    print(f"[features] {args.run}: {len(out) // 2} proteins")


class Head(nn.Module):
    def __init__(self, i, o, w=256, p=0.3):
        super().__init__()
        self.n = nn.Sequential(nn.Dropout(p), nn.Linear(i, w), nn.GELU(), nn.Dropout(p), nn.Linear(w, o))

    def forward(self, x):
        return self.n(x)


def pearson(a, b):
    k = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[k], b[k])[0, 1]) if k.sum() >= 10 and a[k].std() > 1e-6 and b[k].std() > 1e-6 else np.nan


def auc(y, s):
    k = np.isfinite(y); y, s = y[k] > 0, s[k]
    if y.sum() < 3 or (~y).sum() < 3:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def labels(names):
    L = {}
    for n in names:
        z = np.load(DATA / "proteins" / f"{n}.npz")
        reg = z["reg"].astype(np.float64); reg = (reg - np.nanmean(reg, 0)) / (np.nanstd(reg, 0) + 1e-9)   # within-protein z-score
        con = z["con"].astype(np.float64).copy(); con[:, np.nansum(con, 0) < 3] = np.nan                  # kinds without contacts: unknown
        L[n] = (reg, con, z["static"])
    return L


def score(L, names, pred):
    """pred {name: (n, R + C)} -> {task: per-protein list aligned with names}"""
    out = {}
    for j, t in enumerate(REG):
        out[t] = [pearson(pred[n][:, j], L[n][0][:, j]) for n in names]
    for j, t in enumerate(CONTACTS):
        out["contact_" + t] = [auc(L[n][1][:, j], pred[n][:, len(REG) + j]) for n in names]
    return out


def mean_task(s):
    return float(np.nanmean([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in (np.array(x, float) for x in s.values())]))


def loss_fn(p, y):
    r, c = p[..., :len(REG)], p[..., len(REG):]; yr, yc = y[..., :len(REG)], y[..., len(REG):]
    mr, mc = torch.isfinite(yr), torch.isfinite(yc)
    a = ((r - torch.nan_to_num(yr)) ** 2 * mr).sum() / mr.sum().clamp_min(1)
    b = (nn.functional.binary_cross_entropy_with_logits(c, torch.nan_to_num(yc), reduction="none") * mc).sum() / mc.sum().clamp_min(1)
    return a + 2 * b


def fit_head(X, L, tr, va, seed, dev, epochs=60):
    """One MLP for all residue tasks, trained on residues of `tr`, epoch chosen on `va`."""
    seed_all(seed)
    x = torch.from_numpy(np.concatenate([X[n] for n in tr])).float().to(dev); y = torch.from_numpy(np.concatenate([np.concatenate(L[n][:2], 1) for n in tr])).float().to(dev)
    mu, sd = x.mean(0), x.std(0) + 1e-4; x = ((x - mu) / sd).clamp(-8, 8)
    h = Head(x.shape[1], y.shape[1]).to(dev); opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=0.01)
    ap = lambda n: h(((torch.from_numpy(X[n]).float().to(dev) - mu) / sd).clamp(-8, 8)).detach().cpu().numpy()
    best, state, wait = -1e9, None, 0
    for ep in range(epochs):
        h.train()
        for b in torch.randperm(len(x), device=dev).split(2048):
            l = loss_fn(h(x[b]), y[b]); opt.zero_grad(); l.backward(); opt.step()
        h.eval(); s = mean_task(score(L, va, {n: ap(n) for n in va}))
        if s > best:
            best, state, wait = s, {k: v.clone() for k, v in h.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 8:
                break
    h.load_state_dict(state)
    return ap, best


def fold_probe(C, S, P, dev, seeds=3):
    n_cls = len(S["fold_classes"]); get = lambda k: [n for n in P[k] if n in S["fold"] and n in C]
    tr, va, te = get("pretrain"), get("val"), get("heldout")
    if len(tr) < 20 or len(te) < 10:
        return None
    X = lambda ns: torch.from_numpy(np.stack([C[n] for n in ns])).float().to(dev); Y = lambda ns: torch.tensor([S["fold"][n] for n in ns], device=dev)
    x, y = X(tr), Y(tr); mu, sd = x.mean(0), x.std(0) + 1e-4; nz = lambda q: ((q - mu) / sd).clamp(-8, 8); p = 0
    idx = torch.arange(len(tr), device=dev) % 5 == 0                                     # inner validation: 1/5 of the training proteins
    for s in range(seeds):
        seed_all(s); h = Head(x.shape[1], n_cls, 128, 0.5).to(dev); opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=0.05); best, st = -1, None
        for ep in range(150):
            h.train(); l = nn.functional.cross_entropy(h(nz(x[~idx])), y[~idx], label_smoothing=0.1); opt.zero_grad(); l.backward(); opt.step()
            h.eval()
            with torch.no_grad():
                a = float((h(nz(x[idx])).argmax(1) == y[idx]).float().mean())
            if a > best:
                best, st = a, {k: v.clone() for k, v in h.state_dict().items()}
        h.load_state_dict(st)
        with torch.no_grad():
            p = p + h(nz(X(te))).softmax(1)
    pr, yt = p.argmax(1).cpu().numpy(), Y(te).cpu().numpy()
    f1 = [2 * ((pr == c) & (yt == c)).sum() / max(1, (pr == c).sum() + (yt == c).sum()) for c in np.unique(yt)]
    return {"names": te, "correct": (pr == yt).astype(int).tolist(), "acc": float((pr == yt).mean()), "macro_f1": float(np.mean(f1)), "n_train": len(tr)}


def feature_sets(args, P, L):
    """{set name: {protein: (n, d)}}"""
    allp = [n for k in SETS for n in P[k]]; out = {}; jepa = esm = None
    static = {n: L[n][2] for n in allp}
    if args.run == "static":
        out["static"] = static
    elif args.run == "esm" or "esm" in args.base:
        esm = {n: np.load(DATA / "esm" / f"{n}.npy").astype(np.float32) for n in allp}
    if args.run == "esm":
        out["esm"] = esm; out["static+esm"] = {n: np.concatenate([static[n], esm[n]], 1) for n in allp}
    elif args.run != "static":
        z = np.load(RUNS / args.run / "features.npz"); jepa = {n: z["r_" + n].astype(np.float32) for n in allp}
        out["features"] = jepa
        out["static+features"] = {n: np.concatenate([static[n], jepa[n]], 1) for n in allp}
        if esm is not None:
            out["static+esm+features"] = {n: np.concatenate([static[n], esm[n], jepa[n]], 1) for n in allp}
    return out


def evaluate(args):
    dev = "cuda"; P, S = proteins(); L = labels([n for k in SETS for n in P[k]]); out = {"run": args.run, "heldout": P["heldout"], "n_pretrain": len(P["pretrain"]), "sets": {}}
    for nm, X in feature_sets(args, P, L).items():
        out["sets"][nm] = {}
        for fr in FRACTIONS:
            acc, val = None, []
            for draw in range(3):                                                        # head seed and subset of training proteins
                tr = P["pretrain"] if fr == 1 else list(np.random.default_rng(draw).choice(P["pretrain"], max(4, int(fr * len(P["pretrain"]))), replace=False))
                ap, v = fit_head(X, L, tr, P["val"], draw, dev); s = score(L, P["heldout"], {n: ap(n) for n in P["heldout"]}); val.append(v)
                a = np.array([s[t] for t in s], float); acc = a if acc is None else acc + a
            out["sets"][nm][str(fr)] = {"val": float(np.mean(val)), "tasks": {t: (acc[i] / 3).round(5).tolist() for i, t in enumerate(s)}}
            print(f"[eval] {args.run:16s} {nm:22s} labels {fr:5.0%}  val {np.mean(val):.4f}  heldout " + " ".join(f"{t} {np.nanmean(acc[i] / 3):.3f}" for i, t in enumerate(s)), flush=True)
    if args.run not in ("static", "esm"):
        z = np.load(RUNS / args.run / "features.npz"); out["fold"] = fold_probe({n: z["c_" + n] for k in SETS for n in P[k]}, S, P, dev)
    else:
        src = {n: (L[n][2] if args.run == "static" else np.load(DATA / "esm" / f"{n}.npy").astype(np.float32)).mean(0) for k in SETS for n in P[k]}
        out["fold"] = fold_probe(src, S, P, dev)
    if out["fold"]:
        print(f"[eval] {args.run} fold accuracy {out['fold']['acc']:.3f}  macro-F1 {out['fold']['macro_f1']:.3f}  ({len(out['fold']['names'])} proteins)")
    write_json(RESULTS / f"{args.run}.json", out)


def finetune(args):
    """End-to-end: the encoder itself is trained on the residue labels (run = random_s0: from scratch)."""
    dev = "cuda"; P, S = proteins(); L = labels([n for k in SETS for n in P[k]]); dirs = torch.from_numpy(directions()).to(dev); D = {}
    for k in SETS:
        for n in P[k]:
            z = np.load(DATA / "proteins" / f"{n}.npz"); D[n] = {q: z[q] for q in ("p0_pts", "p0_dir", "p0_elem", "p0_res")}
    K, B, out = 192, 8, {"run": args.run, "heldout": P["heldout"], "sets": {"finetune": {}}}
    for fr in FRACTIONS[:2]:
        acc, val = None, []
        for draw in range(args.draws):
            tr = P["pretrain"] if fr == 1 else list(np.random.default_rng(draw).choice(P["pretrain"], max(8, int(fr * len(P["pretrain"]))), replace=False))
            enc = load_encoder(args.run, dev); seed_all(draw); head = Head(enc.cfg["d"], len(REG) + len(CONTACTS)).to(dev)
            steps = args.steps; opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05); base = [g["lr"] for g in opt.param_groups]
            scaler, rng, best, state = torch.cuda.amp.GradScaler(), np.random.default_rng(draw), -1e9, None
            def predict(names):
                enc.eval(); head.eval(); r = {}
                with torch.no_grad():
                    for n in names:
                        r[n] = head(torch.from_numpy(residue_features(enc, D[n], dirs, dev)).to(dev)).cpu().numpy()
                return r
            for s in range(steps):
                for g, b in zip(opt.param_groups, base):
                    g["lr"] = b * min(1, s / 100) * 0.5 * (1 + np.cos(np.pi * s / steps))
                enc.train(); head.train(); ps, ns, es, cs, ys = [], [], [], [], []
                for n in rng.choice(tr, B):
                    d, r = D[n], rng.choice(len(D[n]["p0_res"][0]), K, replace=len(D[n]["p0_res"][0]) < K)
                    ps.append(d["p0_pts"]); ns.append(d["p0_dir"]); es.append(d["p0_elem"]); cs.append(d["p0_res"][:, r]); ys.append(np.concatenate(L[n][:2], 1)[r])
                t = lambda v: torch.from_numpy(np.stack(v)).to(dev); rep = lambda v: v.repeat(1, 3, *([1] * (v.ndim - 2)))
                an = t(cs).float() / 100; c = an.mean((1, 2), keepdim=True); f, ce, _ = tubes(rep(t(ps).float() / 100 - c), rep(dirs[t(ns).long()]), rep(t(es).long()), rep(an - c), 16, geom=enc.cfg["geom"])
                with torch.autocast("cuda", dtype=torch.float16):
                    h = enc(enc.tok(f.reshape(B, K, *f.shape[3:])), xyzt(ce))
                l = loss_fn(head(h.float()), t(ys).float()); opt.zero_grad(); scaler.scale(l).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(enc.parameters(), 1.0); scaler.step(opt); scaler.update()
                if (s + 1) % max(1, steps // 10) == 0:
                    v = mean_task(score(L, P["val"], predict(P["val"])))
                    if v > best:
                        best, state = v, [{k: q.clone() for k, q in m.state_dict().items()} for m in (enc, head)]
            enc.load_state_dict(state[0]); head.load_state_dict(state[1]); sc = score(L, P["heldout"], predict(P["heldout"])); val.append(best)
            a = np.array([sc[t] for t in sc], float); acc = a if acc is None else acc + a
        acc = acc / args.draws
        out["sets"]["finetune"][str(fr)] = {"val": float(np.mean(val)), "tasks": {t: acc[i].round(5).tolist() for i, t in enumerate(sc)}}
        print(f"[finetune] {args.run:16s} labels {fr:5.0%}  val {np.mean(val):.4f}  heldout " + " ".join(f"{t} {np.nanmean(acc[i]):.3f}" for i, t in enumerate(sc)), flush=True)
    write_json(RESULTS / f"{args.run}_ft.json", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["features", "eval", "finetune"])
    ap.add_argument("--run", required=True); ap.add_argument("--base", nargs="*", default=[]); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--steps", type=int, default=3000); a = ap.parse_args()
    {"features": features, "eval": evaluate, "finetune": finetune}[a.what](a)


if __name__ == "__main__":
    main()
