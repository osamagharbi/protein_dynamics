"""Anchored MAMBA-Flow: one fixed predictor instead of choosing [ref] or MAMBA-Flow per task.

Prediction (signed-distance field on DSR's grid):
    anchored_a = (1 - a) * [ref] + a * MAMBA-Flow
[ref] is the latent baseline (last context latent for the future, linear interpolation of the
neighbouring latents in between), MAMBA-Flow the mean of S Stage-2 samples, so a is the fraction
of Stage 2's correction that is kept. The grid of a is BLEND_ALPHAS (flow/evaluate.py).

Choice of a (fixed before looking at the results, 2026-12-09):
  * one a per evaluation window (interp, future_raw 1-10, future_raw 11-20, future_step 1-10,
    future_step 11-20): how far ahead a prediction reaches is known when it is made;
  * leave-one-dataset-out: the a used on dataset d maximizes the mean over the OTHER datasets of
    their mean IoU in that window; ties go to the smaller a (closer to the anchor). No dataset's
    own frames choose its a. The a chosen on all datasets is printed as the final setting.
Frames where any compared prediction has no mesh are left out of that comparison (counted).

Rule against matched DSR (held-out, same frames), fixed before the run:
  R1  anchored mean IoU > DSR mean IoU in every window that has >= 2 datasets, and
  R2  anchored > DSR on >= ceil(0.75 * n) of the n datasets of each such window.
PASS on both = "one fixed method beats DSR on held-out frames". Copy (copy-nearest / copy-last)
is reported as a control, without a rule.

    python eval_heldout.py --anchored-report --tag _vlocal      (after --method flow --blend runs)
"""
import json
import math

import numpy as np

from flow.evaluate import BLEND_ALPHAS, RECON

WINDOWS = [("interp", "mid"), ("future_raw", "1-10"), ("future_raw", "11-20"),
           ("future_step", "1-10"), ("future_step", "11-20")]


def _windows_of(case):
    from eval_heldout import frame_splits
    from flow.data import case_protocol
    _, available, train, _ = case_protocol(case)
    splits, _, _ = frame_splits(train, available)
    return {(split, f): w for split, rows in splits.items() for f, w, _ in rows}


def _load_blend(case, run_name):
    path = RECON / f"MAMBA-Flow_{case}_{run_name}_blend" / "metrics.json"
    if not path.is_file():
        return None
    out = {}
    for r in json.loads(path.read_text())["results"]:
        iou = r.get("iou_mean")
        out[(r["split"], int(r["frame_index"]), float(r["alpha"]))] = (
            float(iou) if iou is not None and math.isfinite(float(iou)) else None)
    return out


def _wilcoxon(d):
    d = np.asarray(d, float)
    if d.size < 5 or not np.any(d != 0):
        return math.nan
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue)
    except Exception:
        return math.nan


def anchored_report(tag, dsr_tag=""):
    from eval_heldout import per_frame_iou
    run_name = f"flow{tag}"
    cases = sorted(p.name[len("MAMBA-Flow_"):-len(f"_{run_name}_blend")]
                   for p in RECON.glob(f"MAMBA-Flow_*_{run_name}_blend") if (p / "metrics.json").is_file())
    if not cases:
        print(f"no anchored blends of {run_name} yet (run eval_heldout.py --method flow --blend --tag {tag})")
        return 1
    # per (window, case): {alpha: IoU list}, DSR list, copy list on the same frames
    table = {}
    for case in cases:
        blend = _load_blend(case, run_name)
        win = _windows_of(case)
        dsr = per_frame_iou(case, dsr_tag, "DSR")
        # copy-nearest (interp) / copy-last (future): one baseline cache file per frame
        copy = per_frame_iou(case, "", "copy-last")
        frames = sorted({(s, f) for s, f, _ in blend})
        for split, f in frames:
            w = win.get((split, f))
            if w is None:
                continue
            vals = [blend.get((split, f, a)) for a in BLEND_ALPHAS]
            d, c = dsr.get(f), copy.get(f)
            cell = table.setdefault((split, w), {}).setdefault(case, {"a": [], "dsr": [], "copy": [], "left_out": 0})
            ok = all(v is not None for v in vals) and d is not None and c is not None \
                and math.isfinite(d) and math.isfinite(c)
            if not ok:
                cell["left_out"] += 1
                continue
            cell["a"].append(vals)
            cell["dsr"].append(d)
            cell["copy"].append(c)

    print(f"Anchored MAMBA-Flow, run {run_name}, vs DSR held-out (tag '{dsr_tag}') and copy; "
          f"a grid {list(BLEND_ALPHAS)}; a per window by leave-one-dataset-out")
    verdict = []
    for split, w in WINDOWS:
        cells = {c: v for c, v in table.get((split, w), {}).items() if v["a"]}
        if not cells:
            continue
        no_dsr = [c for c, v in table.get((split, w), {}).items() if not v["a"] and v["left_out"]]
        means = {c: np.mean(np.asarray(v["a"]), axis=0) for c, v in cells.items()}   # (n_alpha,)

        def pick(excluded):
            rest = [means[c] for c in cells if c != excluded]
            if not rest:
                return None
            score = np.mean(rest, axis=0)
            return int(np.flatnonzero(score >= score.max() - 1e-12)[0])

        a_all = pick(None)
        print(f"\n== {split} {w}: {len(cells)} datasets; a chosen on all datasets = {BLEND_ALPHAS[a_all]:.2f}"
              + (f"; no DSR/copy result for {' '.join(no_dsr)}" if no_dsr else ""))
        print(f"  {'dataset':24s} {'n':>4s} {'a(LOO)':>6s} {'anchored':>8s} {'DSR':>7s} {'copy':>7s} "
              f"{'[ref]a=0':>8s} {'Flow a=1':>8s} {'-DSR':>7s} {'-copy':>7s}")
        rows = []
        for c in sorted(cells):
            v = cells[c]
            k = pick(c) if len(cells) > 1 else a_all
            anc = float(means[c][k])
            dm, cm = float(np.mean(v["dsr"])), float(np.mean(v["copy"]))
            rows.append((c, anc, dm, cm))
            print(f"  {c:24s} {len(v['dsr']):4d} {BLEND_ALPHAS[k]:6.2f} {anc:8.4f} {dm:7.4f} {cm:7.4f} "
                  f"{means[c][0]:8.4f} {means[c][-1]:8.4f} {anc - dm:+7.4f} {anc - cm:+7.4f}"
                  + (f"  ({v['left_out']} frames left out: no mesh / no DSR)" if v["left_out"] else ""))
        anc, dsr, cop = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
        n = len(rows)
        wins_d, wins_c = int((anc > dsr).sum()), int((anc > cop).sum())
        print(f"  {'mean':24s} {'':4s} {'':6s} {anc.mean():8.4f} {dsr.mean():7.4f} {cop.mean():7.4f} "
              f"{'':8s} {'':8s} {anc.mean() - dsr.mean():+7.4f} {anc.mean() - cop.mean():+7.4f}")
        p = _wilcoxon(anc - dsr)
        print(f"  beats DSR on {wins_d}/{n} datasets"
              + (f" (Wilcoxon over datasets p={p:.3f})" if math.isfinite(p) else "")
              + f"; beats copy on {wins_c}/{n}")
        if n >= 2:
            r1 = anc.mean() > dsr.mean()
            r2 = wins_d >= math.ceil(0.75 * n)
            verdict.append((f"{split} {w}", r1, r2, wins_d, n))
    print("\nRULE (fixed before the run): R1 mean > DSR and R2 wins >= ceil(0.75 n), every window with n >= 2")
    for name, r1, r2, wd, n in verdict:
        print(f"  {name:20s} R1 {'pass' if r1 else 'FAIL'}   R2 {'pass' if r2 else 'FAIL'} ({wd}/{n})")
    ok = bool(verdict) and all(r1 and r2 for _, r1, r2, _, _ in verdict)
    print(f"VERDICT: {'PASS -- one fixed anchored method beats DSR in every window' if ok else 'FAIL'}")
    return 0
