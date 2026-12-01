"""ATLAS -> surface videos.

    python -m sjepa.prep splits                        login node  (metadata, splits.json)
    python -m sjepa.prep download --index i --count n  prepost     (analysis archives -> raw/)
    python -m sjepa.prep process  --index i --count n  GPU job     (raw/<p>.zip -> proteins/<p>.npz, zip removed)
    python -m sjepa.prep finalize                      checks counts, writes data_summary.json

One protein (proteins/<name>.npz); coordinates in 0.01 A (int16), every frame rigidly aligned (CA) to the
simulation's start structure, so tumbling in the box is never part of the signal:
  pts (F, N, 3), dir (F, N) normal index, elem (F, N)   solvent-accessible surface points, F = 3 replicas x 8 clips x 32 frames
  res (F, n, 3) residue centroids, rsa (n) mean relative exposure over the frames
  p0_*                                                  the same for the start structure (one frame)
  reg (n, R) / con (n, 4)                               residue labels (REG, CONTACTS); NaN = not defined
  static (n, S)                                         descriptors of the start structure only (baseline)
Frames inside a clip are consecutive (0.1 ns apart): 3.2 ns per clip.
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from .common import AA, AA1, DATA, ELEMENTS, MAXSASA, N_DIRS, PROBE, RADIUS, directions, write_json

ATLAS = "https://www.dsimb.inserm.fr/ATLAS"
INFO = f"{ATLAS}/data/download/distributions/2024_11_18_ATLAS_info.tsv"
MDGEN = "https://raw.githubusercontent.com/bjing2016/mdgen/master/splits"
LEN = (80, 500)
N_CLIPS, CLIP, N_PTS = 8, 32, 2048
REG = ["rmsf", "neq", "sasa_std", "sasa_shift", "sasa_kinetics_1ns"]
CONTACTS = ["chain", "ligand", "ion", "nucleotide"]


def curl(url, out=None, timeout=1800):
    cmd = ["curl", "-sSfL", "--retry", "3", "--retry-delay", "20", "-m", str(timeout), "-A", "curl", url]
    r = subprocess.run(cmd + (["-o", str(out)] if out else []), capture_output=True)
    if r.returncode:
        raise RuntimeError(f"curl failed ({r.returncode}) for {url}: {r.stderr.decode()[-200:]}")
    return r.stdout


# ----------------------------------------------------------------------------------- splits
def splits(args):
    """pretrain / heldout = MDGen's train split (random 200 held out, never used for pre-training or
    for choosing anything); val = MDGen val; test = MDGen test (not processed unless asked)."""
    DATA.mkdir(parents=True, exist_ok=True)
    info = DATA / "atlas_info.tsv"
    if not info.is_file():
        curl(INFO, info)
    A = {r["PDB"]: r for r in csv.DictReader(info.open(), delimiter="\t")}
    S = {}
    for s in ("train", "val", "test"):
        f = DATA / f"mdgen_{s}.csv"
        if not f.is_file():
            curl(f"{MDGEN}/atlas_{s}.csv", f)
        S[s] = [r["name"] for r in csv.DictReader(f.open()) if r["name"] in A and LEN[0] <= int(A[r["name"]]["length"]) <= LEN[1]]
    tr = sorted(S["train"])
    random.Random(0).shuffle(tr)
    out = {"pretrain": sorted(tr[200:]), "heldout": sorted(tr[:200]), "val": sorted(S["val"]), "test": sorted(S["test"])}
    lab = lambda n: A[n]["ECOD_architecture"].strip().strip('"')
    single = {n: lab(n) for k in out for n in out[k] if lab(n) not in ("", "-") and '", "' not in A[n]["ECOD_architecture"]}
    cnt = {}
    for n in out["pretrain"]:
        if n in single:
            cnt[single[n]] = cnt.get(single[n], 0) + 1
    classes = sorted(c for c, v in cnt.items() if v >= 10)
    out["fold_classes"] = classes
    out["fold"] = {n: classes.index(c) for n, c in single.items() if c in classes}
    out["sequence"] = {n: A[n]["sequence"] for k in ("pretrain", "heldout", "val", "test") for n in out[k]}
    write_json(DATA / "splits.json", out)
    print({k: len(out[k]) for k in ("pretrain", "heldout", "val", "test")}, f"fold classes {len(classes)}, labelled {len(out['fold'])}")


def wanted(args):
    S = json.loads((DATA / "splits.json").read_text())
    names = [n for k in args.sets for n in S[k]]
    if args.limit:                                  # plumbing tests: a few proteins of each set
        names = [n for k in args.sets for n in S[k][:args.limit]]
    return names[args.index::args.count]


def download(args):
    raw = DATA / "raw"; raw.mkdir(parents=True, exist_ok=True)
    todo, failed = wanted(args), []
    for i, n in enumerate(todo):
        z = raw / f"{n}.zip"
        if z.is_file() or (DATA / "proteins" / f"{n}.npz").is_file():
            continue
        tmp = raw / f"{n}.part{args.index}"
        try:
            curl(f"{ATLAS}/api/ATLAS/analysis/{n}", tmp)
            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("not a zip archive")
            os.replace(tmp, z)
        except Exception as e:
            tmp.unlink(missing_ok=True); failed.append(n); print("FAILED", n, e, flush=True); time.sleep(10)
        if (i + 1) % 20 == 0:
            print(f"[download {args.index}/{args.count}] {i + 1}/{len(todo)}", flush=True)
    print(f"[download {args.index}] done, {len(failed)} failed {failed[:10]}", flush=True)
    sys.exit(1 if len(failed) > 0.02 * max(len(todo), 50) else 0)


# ----------------------------------------------------------------------------------- one protein
def exposed(xyz, rad, dirs, k=96):
    """Shrake-Rupley on the GPU: xyz (F, A, 3) -> bool (F, A, D) exposed surface points."""
    import torch
    F, A = xyz.shape[:2]
    k = min(k, A)
    d2, nb = torch.cdist(xyz, xyz).topk(k, dim=-1, largest=False)                      # (F, A, k), self first
    nx = torch.gather(xyz[:, None].expand(F, A, A, 3), 2, nb[..., None].expand(F, A, k, 3))
    nr = rad[nb] + PROBE
    p = xyz[:, :, None] + (rad[:, None, None] + PROBE) * dirs                          # (F, A, D, 3)
    d = torch.cdist(p.reshape(F * A, -1, 3), nx.reshape(F * A, k, 3)).reshape(F, A, -1, k)
    return (d[..., 1:] >= nr[:, :, None, 1:] - 1e-3).all(-1)


def kabsch(x, ca, ref):
    """Align every frame of x (F, A, 3) so that its CA atoms fit ref (n, 3)."""
    m, c = x[:, ca].mean(1, keepdims=True), ref.mean(0)
    u, _, vt = np.linalg.svd(np.einsum("fni,nj->fij", x[:, ca] - m, ref - c))
    s = np.ones((len(x), 3)); s[:, 2] = np.sign(np.linalg.det(u @ vt))
    return np.einsum("fni,fij->fnj", x - m, (u * s[:, None]) @ vt) + c


def table(path, n, cols):
    rows = [l.split("\t") for l in path.read_text().strip().splitlines()]
    num = lambda v: float(v) if v not in ("", "-", "nan", "NA") else np.nan
    out = np.array([[num(r[c]) for c in cols] for r in rows[1:]], np.float32)
    if len(out) != n:
        raise ValueError(f"{path.name}: {len(out)} rows for {n} residues")
    return out


def static_features(X, names, sasa0, heavy):
    n = len(X); D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    hc = [(np.linalg.norm(heavy[None] - X[:, None], axis=-1) < c).sum(1) for c in (6, 10, 14)]
    K = -(D < 7.3).astype(float); np.fill_diagonal(K, 0); np.fill_diagonal(K, -K.sum(1))
    gnm = np.diag(np.linalg.pinv(K, rcond=1e-6, hermitian=True))
    H = np.zeros((3 * n, 3 * n)); i, j = np.where((D < 15) & (D > 0)); u = (X[j] - X[i]) / D[i, j][:, None]
    b = -(u[:, :, None] * u[:, None, :]) / (D[i, j] ** 2)[:, None, None]
    T = np.zeros((n, n, 3, 3)); T[i, j] = b; T[np.arange(n), np.arange(n)] = -T.sum(1)
    H = T.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    anm = np.diag(np.linalg.pinv(H, rcond=1e-6, hermitian=True)).reshape(n, 3).sum(1)
    mx = np.array([MAXSASA[a] for a in names])
    base = np.stack([*(np.sum(D < c, 1) for c in (6, 8, 10, 12, 15)), *hc, sasa0, sasa0 / mx,
                     np.linalg.norm(X - X.mean(0), axis=1) / np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()),
                     np.log(np.maximum(gnm, 1e-6)), np.log(np.maximum(anm, 1e-9)), np.minimum(np.arange(n), np.arange(n)[::-1])], 1)
    f0 = np.concatenate([base, np.array([[a == r for r in AA] for a in names], float)], 1)
    win = np.stack([f0[max(0, k - 3):k + 4].mean(0) for k in range(n)])
    nb = np.stack([f0[D[k] < 10].mean(0) for k in range(n)])
    return np.concatenate([f0, win, nb], 1).astype(np.float32)


def process_one(name, dev):
    import MDAnalysis as mda
    import torch
    out = DATA / "proteins" / f"{name}.npz"
    z = DATA / "raw" / f"{name}.zip"
    with tempfile.TemporaryDirectory(dir=os.environ.get("JOBSCRATCH")) as tmp:
        with zipfile.ZipFile(z) as f:
            for i in f.infolist():
                if not i.filename.endswith(".tpr"):
                    (Path(tmp) / Path(i.filename).name).write_bytes(f.read(i))
        d = Path(tmp)
        u = mda.Universe(str(d / f"{name}.pdb"))
        std = {"HIE": "HIS", "HID": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS", "CYX": "CYS", "CYM": "CYS",
               "ASH": "ASP", "GLH": "GLU", "LYN": "LYS", "MSE": "MET"}
        prot = u.select_atoms("protein")
        el = np.array([a.name.lstrip("0123456789")[0] for a in prot])                  # C N O S H from the atom name
        heavy = prot[np.isin(el, ELEMENTS)]
        ele = np.array([ELEMENTS.index(e) for e in el[np.isin(el, ELEMENTS)]], np.uint8)
        names = [std.get(r.resname, r.resname) for r in heavy.residues]
        names = [a if a in MAXSASA else "ALA" for a in names]
        n = len(names)
        ridx = np.searchsorted(heavy.residues.ix, heavy.atoms.resindices)
        ca = np.where(heavy.names == "CA")[0]
        if len(ca) != n:
            raise ValueError(f"{len(ca)} CA atoms for {n} residues")
        rad = np.array([RADIUS[ELEMENTS[e]] for e in ele], np.float32)
        x0 = heavy.positions.astype(np.float64)
        ref = x0[ca]
        dirs = torch.from_numpy(directions()).to(dev); trad = torch.from_numpy(rad).to(dev)
        tri = torch.from_numpy(ridx).to(dev)
        area = (4 * np.pi * (trad + PROBE) ** 2 / N_DIRS)
        cnt = torch.zeros(n, device=dev).index_add_(0, tri, torch.ones(len(ridx), device=dev))
        g = torch.Generator(device=dev).manual_seed(0)

        def surface(x):
            """(F, A, 3) -> points, dir, elem, residue centroids, residue SASA."""
            o = {k: [] for k in ("pts", "dir", "elem", "res", "sasa")}
            step = max(1, int(3e6 // (x.shape[1] ** 2)))
            for a in range(0, len(x), step):
                t = torch.from_numpy(x[a:a + step]).float().to(dev)
                e = exposed(t, trad, dirs)                                             # (f, A, D)
                f = len(t)
                o["sasa"].append(torch.zeros(f, n, device=dev).index_add_(1, tri, e.sum(-1) * area).cpu().numpy())
                w = e.reshape(f, -1).float()
                p = torch.multinomial(w, N_PTS, replacement=bool(w.sum(1).min() < N_PTS), generator=g)
                atom, k = p // N_DIRS, p % N_DIRS
                q = torch.gather(t, 1, atom[..., None].expand(-1, -1, 3)) + (trad[atom] + PROBE)[..., None] * dirs[k]
                o["pts"].append((q * 100).round().clamp(-32767, 32767).short().cpu().numpy())
                o["dir"].append(k.byte().cpu().numpy()); o["elem"].append(ele[atom.cpu().numpy()])
                c = torch.zeros(f, n, 3, device=dev).index_add_(1, tri, t) / cnt[:, None]
                o["res"].append((c * 100).round().clamp(-32767, 32767).short().cpu().numpy())
            return {k: np.concatenate(v) for k, v in o.items()}

        x0c = x0 - ref.mean(0); ref = ref - ref.mean(0)                                # centre on the start structure
        s0 = surface(x0c[None])
        F, sel = [], heavy.ix
        for k in (1, 2, 3):
            v = mda.Universe(str(d / f"{name}.pdb"), str(d / f"{name}_R{k}.xtc"))
            h = v.atoms[sel]; T = len(v.trajectory)
            starts = np.linspace(0, T - CLIP, N_CLIPS).round().astype(int)
            fr = np.concatenate([np.arange(s, s + CLIP) for s in starts])
            x = np.empty((len(fr), len(sel), 3), np.float32)
            for i, t in enumerate(fr):
                v.trajectory[int(t)]; x[i] = h.positions
            F.append(kabsch(x.astype(np.float64), ca, ref).astype(np.float32))
        s = surface(np.concatenate(F))
        mx = np.array([MAXSASA[a] for a in names], np.float32)
        S = s["sasa"].reshape(3, N_CLIPS, CLIP, n); S0 = s0["sasa"][0]
        per = lambda fn: np.mean([fn(S[k]) for k in range(3)], 0)
        def kin(q, lag=10):
            dq = q - q.reshape(-1, n).mean(0)
            v = (dq * dq).mean((0, 1)); r = (dq[:, lag:] * dq[:, :-lag]).mean((0, 1)) / np.maximum(v, 1e-6)
            return np.where(v > 1.0, r, np.nan)                                        # rigid/buried residues: undefined
        reg = np.stack([table(d / f"{name}_RMSF.tsv", n, [1, 2, 3]).mean(1), table(d / f"{name}_Neq.tsv", n, [1, 2, 3]).mean(1),
                        per(lambda q: q.reshape(-1, n).std(0)), per(lambda q: q.reshape(-1, n).mean(0) - S0), per(kin)], 1)
        con = table(d / f"{name}_contacts.tsv", n, [1, 2, 3, 4])
        con = np.where(np.isnan(con), np.nan, (con > 0).astype(np.float32))
        stat = static_features(ref, names, S0, x0c)
        tmpf = out.with_suffix(f".part{os.getpid()}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmpf, pts=s["pts"], dir=s["dir"], elem=s["elem"], res=s["res"], rsa=(s["sasa"].mean(0) / mx).astype(np.float32),
                 p0_pts=s0["pts"], p0_dir=s0["dir"], p0_elem=s0["elem"], p0_res=s0["res"], rsa0=(S0 / mx).astype(np.float32),
                 reg=reg.astype(np.float32), con=con.astype(np.float32), static=stat, seq="".join(AA1[a] for a in names))
        os.replace(tmpf, out)
    return n


def process(args):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    todo, bad, t0 = wanted(args), [], time.time()
    for i, name in enumerate(todo):
        z = DATA / "raw" / f"{name}.zip"
        if (DATA / "proteins" / f"{name}.npz").is_file():
            if not args.keep:
                z.unlink(missing_ok=True)
            continue
        if args.stop_after_minutes and time.time() - t0 > 60 * args.stop_after_minutes:
            print("[process] time budget reached"); sys.exit(3)
        if not z.is_file():
            print("no archive for", name, flush=True); bad.append(name); continue
        try:
            t1 = time.time(); n = process_one(name, dev)
            if not args.keep:
                z.unlink()
            if i < 3 or i % 20 == 0:
                print(f"[process {args.index}] {i + 1}/{len(todo)} {name} {n} residues {time.time() - t1:.1f} s", flush=True)
        except Exception as e:
            bad.append(name); print("FAILED", name, type(e).__name__, e, flush=True)
    print(f"[process {args.index}] done, {len(bad)} without result: {bad[:20]}", flush=True)
    sys.exit(1 if len(bad) > 0.05 * max(len(todo), 20) else 0)


def finalize(args):
    S = json.loads((DATA / "splits.json").read_text()); out = {}
    for k in args.sets:
        have = [n for n in S[k] if (DATA / "proteins" / f"{n}.npz").is_file()]
        out[k] = {"wanted": len(S[k]), "have": len(have), "missing": [n for n in S[k] if n not in set(have)][:30]}
    have = sorted((DATA / "proteins").glob("*.npz"))
    if have:
        z = np.load(have[0]); out["example"] = {k: list(z[k].shape) for k in z.files}
        out["GB"] = round(sum(f.stat().st_size for f in have) / 1e9, 1)
    write_json(DATA / "data_summary.json", out); print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["splits", "download", "process", "finalize"])
    ap.add_argument("--index", type=int, default=0); ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--sets", nargs="+", default=["pretrain", "heldout", "val"])
    ap.add_argument("--limit", type=int, default=0, help="first N proteins of each set (tests)")
    ap.add_argument("--keep", action="store_true", help="keep the raw archives")
    ap.add_argument("--stop-after-minutes", type=float, default=0)
    a = ap.parse_args(); globals()[a.step](a)


if __name__ == "__main__":
    main()
