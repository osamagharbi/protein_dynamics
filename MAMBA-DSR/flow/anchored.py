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

Control without Stage 2 (added 2026-12-09 after the first PASS, rule fixed before its run):
  the same blend with [ctx-mean] (mean latent of the context frames) in place of MAMBA-Flow,
  its a chosen by the same leave-one-dataset-out procedure (eval_heldout.py --blend ctx).
  C   "the time model contributes" if anchored mean IoU > control mean IoU and anchored wins on
      >= ceil(0.75 * n) datasets, in every window with n >= 2 (same frames).
Chamfer (lower is better) and normal consistency (higher) of the anchored prediction at its
chosen a are printed next to DSR and copy, without a rule.

    python eval_heldout.py --anchored-report --tag _vlocal      (after --method flow --blend runs)
"""
import json
import math

import numpy as np

from flow.evaluate import BLEND_ALPHAS, BLEND_DIRS, RECON

WINDOWS = [("interp", "mid"), ("future_raw", "1-10"), ("future_raw", "11-20"),
           ("future_step", "1-10"), ("future_step", "11-20")]


def _windows_of(case):
    from eval_heldout import frame_splits
    from flow.data import case_protocol
    _, available, train, _ = case_protocol(case)
    splits, _, _ = frame_splits(train, available)
    return {(split, f): w for split, rows in splits.items() for f, w, _ in rows}


def _load_blend(case, run_name, kind="flow"):
    """{(split, frame, a): (IoU, Chamfer, NC) or None}, None if that evaluation does not exist."""
    path = RECON / f"MAMBA-Flow_{case}_{run_name}_{BLEND_DIRS[kind]}" / "metrics.json"
    if not path.is_file():
        return None
    out = {}
    for r in json.loads(path.read_text())["results"]:
        trip = tuple(float(r[k]) if r.get(k) is not None else math.nan
                     for k in ("iou_mean", "chamfer_mean", "normal_consistency_mean"))
        out[(r["split"], int(r["frame_index"]), float(r["alpha"]))] = trip if math.isfinite(trip[0]) else None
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


def _loo_pick(means, excluded):
    """Index of the a maximizing the mean over the datasets other than `excluded` (ties: smaller a)."""
    rest = [m for c, m in means.items() if c != excluded]
    if not rest:
        rest = list(means.values())
    score = np.mean(rest, axis=0)
    return int(np.flatnonzero(score >= score.max() - 1e-12)[0])


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else math.nan


def anchored_report(tag, dsr_tag=""):
    from eval_heldout import per_frame_metrics
    run_name = f"flow{tag}"
    suffix = f"_{run_name}_{BLEND_DIRS['flow']}"
    cases = sorted(p.name[len("MAMBA-Flow_"):-len(suffix)]
                   for p in RECON.glob(f"MAMBA-Flow_*{suffix}") if (p / "metrics.json").is_file())
    if not cases:
        print(f"no anchored blends of {run_name} yet (run eval_heldout.py --method flow --blend --tag {tag})")
        return 1
    table, have_ctl = {}, []
    for case in cases:
        blend, ctl = _load_blend(case, run_name), _load_blend(case, run_name, "ctx")
        if ctl is not None:
            have_ctl.append(case)
        win = _windows_of(case)
        dsr = per_frame_metrics(case, dsr_tag, "DSR")
        copy = per_frame_metrics(case, "", "copy-last")   # copy-nearest / copy-last: one cache file per frame
        for split, f in sorted({(s_, f_) for s_, f_, _ in blend}):
            w = win.get((split, f))
            if w is None:
                continue
            cell = table.setdefault((split, w), {}).setdefault(case, {"rec": [], "left_out": 0})
            vals = [blend.get((split, f, a)) for a in BLEND_ALPHAS]
            d, c = dsr.get(f), copy.get(f)
            if any(v is None for v in vals) or d is None or c is None or not (math.isfinite(d[0])
                                                                            and math.isfinite(c[0])):
                cell["left_out"] += 1
                continue
            cv = [ctl.get((split, f, a)) for a in BLEND_ALPHAS] if ctl is not None else None
            cell["rec"].append({"a": np.array(vals), "dsr": d, "copy": c,
                                "ctl": np.array([v[0] for v in cv]) if cv and all(v is not None for v in cv)
                                else None})

    print(f"Anchored MAMBA-Flow, run {run_name}, vs DSR held-out (tag '{dsr_tag}') and copy; a grid "
          f"{list(BLEND_ALPHAS)}; a per window by leave-one-dataset-out. Control without Stage 2: "
          + (f"{len(have_ctl)}/{len(cases)} datasets" if have_ctl else "not run yet (--blend ctx)"))
    verdict, verdict_c = [], []
    for split, w in WINDOWS:
        cells = {c: v for c, v in table.get((split, w), {}).items() if v["rec"]}
        if not cells:
            continue
        means = {c: np.mean([r["a"][:, 0] for r in v["rec"]], axis=0) for c, v in cells.items()}
        ctl_cells = {c: [r for r in v["rec"] if r["ctl"] is not None] for c, v in cells.items()}
        ctl_cells = {c: r for c, r in ctl_cells.items() if r}
        ctl_means = {c: np.mean([r["ctl"] for r in rs], axis=0) for c, rs in ctl_cells.items()}
        a_all = _loo_pick(means, None)
        print(f"\n== {split} {w}: {len(cells)} datasets; a chosen on all datasets = {BLEND_ALPHAS[a_all]:.2f}"
              + (f"; control a on all = {BLEND_ALPHAS[_loo_pick(ctl_means, None)]:.2f}" if ctl_means else ""))
        print(f"  {'dataset':20s} {'n':>4s} {'a':>5s} {'anchored':>8s} {'DSR':>7s} {'copy':>7s} {'[ref]':>7s} "
              f"{'Flow':>7s} {'control':>7s} {'-DSR':>7s} {'-copy':>7s} {'-ctl':>7s} | {'CD anc':>8s} {'CD DSR':>8s} "
              f"{'CD copy':>8s} | {'NC anc':>6s} {'NC DSR':>6s} {'NC copy':>7s}")
        rows = []
        for c in sorted(cells):
            recs = cells[c]["rec"]
            k = _loo_pick(means, c) if len(cells) > 1 else a_all
            anc = float(means[c][k])
            dm = float(np.mean([r["dsr"][0] for r in recs]))
            cm = float(np.mean([r["copy"][0] for r in recs]))
            cd_a = _nanmean([r["a"][k, 1] for r in recs]); nc_a = _nanmean([r["a"][k, 2] for r in recs])
            cd_d = _nanmean([r["dsr"][1] for r in recs]); nc_d = _nanmean([r["dsr"][2] for r in recs])
            cd_c = _nanmean([r["copy"][1] for r in recs]); nc_c = _nanmean([r["copy"][2] for r in recs])
            ctl_txt, dctl = f"{'-':>7s}", math.nan
            if c in ctl_cells:
                kc = _loo_pick(ctl_means, c) if len(ctl_means) > 1 else _loo_pick(ctl_means, None)
                rs = ctl_cells[c]
                ctl_v = float(np.mean([r["ctl"][kc] for r in rs]))
                anc_same = float(np.mean([r["a"][k, 0] for r in rs]))       # anchored on the same frames
                dctl = anc_same - ctl_v
                ctl_txt = f"{ctl_v:7.4f}"
            rows.append(dict(c=c, anc=anc, dsr=dm, copy=cm, dctl=dctl, cd=(cd_a, cd_d, cd_c), nc=(nc_a, nc_d, nc_c)))
            print(f"  {c:20s} {len(recs):4d} {BLEND_ALPHAS[k]:5.2f} {anc:8.4f} {dm:7.4f} {cm:7.4f} "
                  f"{means[c][0]:7.4f} {means[c][-1]:7.4f} {ctl_txt} {anc - dm:+7.4f} {anc - cm:+7.4f} "
                  + (f"{dctl:+7.4f}" if math.isfinite(dctl) else f"{'-':>7s}")
                  + f" | {cd_a:8.5f} {cd_d:8.5f} {cd_c:8.5f} | {nc_a:6.4f} {nc_d:6.4f} {nc_c:7.4f}"
                  + (f"  ({cells[c]['left_out']} frames left out)" if cells[c]["left_out"] else ""))
        anc, dsr, cop = (np.array([r[x] for r in rows]) for x in ("anc", "dsr", "copy"))
        n = len(rows)
        wins_d, wins_c = int((anc > dsr).sum()), int((anc > cop).sum())
        cda, cdd = np.array([r["cd"][0] for r in rows]), np.array([r["cd"][1] for r in rows])
        nca, ncd = np.array([r["nc"][0] for r in rows]), np.array([r["nc"][1] for r in rows])
        print(f"  {'mean':20s} {'':4s} {'':5s} {anc.mean():8.4f} {dsr.mean():7.4f} {cop.mean():7.4f} "
              f"{'':7s} {'':7s} {'':7s} {anc.mean() - dsr.mean():+7.4f} {anc.mean() - cop.mean():+7.4f}")
        p = _wilcoxon(anc - dsr)
        print(f"  IoU: beats DSR on {wins_d}/{n} datasets"
              + (f" (Wilcoxon over datasets p={p:.3f})" if math.isfinite(p) else "") + f"; beats copy on {wins_c}/{n}")
        print(f"  Chamfer: anchored lower than DSR on {int((cda < cdd).sum())}/{n} (means {_nanmean(cda):.5f} vs "
              f"{_nanmean(cdd):.5f});  NC: anchored higher on {int((nca > ncd).sum())}/{n} (means "
              f"{_nanmean(nca):.4f} vs {_nanmean(ncd):.4f})")
        dctl = np.array([r["dctl"] for r in rows if math.isfinite(r["dctl"])])
        if dctl.size:
            print(f"  vs control without Stage 2: anchored better on {int((dctl > 0).sum())}/{dctl.size} datasets, "
                  f"mean {dctl.mean():+.4f}")
        if n >= 2:
            verdict.append((f"{split} {w}", anc.mean() > dsr.mean(), wins_d >= math.ceil(0.75 * n), wins_d, n))
            if dctl.size >= 2:
                verdict_c.append((f"{split} {w}", dctl.mean() > 0 and int((dctl > 0).sum()) >= math.ceil(0.75 * dctl.size),
                                  int((dctl > 0).sum()), dctl.size))
    print("\nRULE vs DSR (fixed before the run): R1 mean > DSR and R2 wins >= ceil(0.75 n), every window with n >= 2")
    for name, r1, r2, wd, n in verdict:
        print(f"  {name:20s} R1 {'pass' if r1 else 'FAIL'}   R2 {'pass' if r2 else 'FAIL'} ({wd}/{n})")
    ok = bool(verdict) and all(r1 and r2 for _, r1, r2, _, _ in verdict)
    print(f"VERDICT vs DSR: {'PASS -- one fixed anchored method beats DSR in every window' if ok else 'FAIL'}")
    if verdict_c:
        print("\nRULE C (fixed before the control run): anchored > control without Stage 2, mean and "
              ">= ceil(0.75 n) datasets, every window with n >= 2")
        for name, okc, wc, n in verdict_c:
            print(f"  {name:20s} {'pass' if okc else 'FAIL'} ({wc}/{n})")
        okc = all(x[1] for x in verdict_c) and len(verdict_c) == len(verdict)
        print(f"VERDICT C: {'PASS -- the time model contributes in every window' if okc else 'FAIL -- in the FAIL windows the gain is averaging, not Stage 2'}")
    return 0
