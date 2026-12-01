"""All results as text, and the decision rules of README.md (fixed before any training).   python -m sjepa.report"""
import json
import re

import numpy as np

from .common import RESULTS, RUNS
from .prep import CONTACTS, REG

TASKS = REG + ["contact_" + c for c in CONTACTS]
LATENT = ["ptj", "vjepa", "block", "s2d"]
CONTROLS = ["random", "mae", "ptj_static", "block_static", "ptj_shuffle"]
R = {f.stem: json.loads(f.read_text()) for f in sorted(RESULTS.glob("*.json"))}
rng = np.random.default_rng(0)


def arm(run):
    return re.sub(r"_s\d+(_ft)?$", "", run)


def get(a, fs, fr, ft=False):
    """(task x protein) array averaged over the seeds of arm a; None if absent."""
    x = [np.array([r["sets"][fs][fr]["tasks"][t] for t in TASKS], float) for k, r in R.items()
         if arm(k) == a and k.endswith("_ft") == ft and fs in r.get("sets", {}) and fr in r["sets"][fs]]
    return (np.nanmean(x, 0), len(x)) if x else (None, 0)


def val(a, fs="features", fr="1.0"):
    v = [r["sets"][fs][fr]["val"] for k, r in R.items() if arm(k) == a and fs in r.get("sets", {}) and fr in r["sets"][fs]]
    return float(np.mean(v)) if v else np.nan


def ci(d):
    d = d[np.isfinite(d)]
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


np.seterr(all="ignore")
import warnings
warnings.filterwarnings("ignore")
print("PRE-TRAINING HEALTH (last log line)\n  run                 loss_pred     r2   std  rank  within  between-clip")
for f in sorted(RUNS.glob("*/log.json")):
    x = json.loads(f.read_text())[-1]
    print(f"  {f.parent.name:18s} {x['loss_pred']:10.4f} {x.get('r2', float('nan')):6.3f} {x['std']:5.2f} {x['rank']:5.0f} {x['rank_within']:7.0f} {x['between']:9.2f}"
          + ("   COLLAPSED (R1)" if not f.parent.name.startswith("mae") and (x["rank_within"] < 64 or x["between"] > 0.60 or x.get("r2", 1) < 0.05) else ""))
arms = [a for a in ["static", "esm"] + CONTROLS + LATENT if any(arm(k) == a for k in R)]
for fr in ("1.0", "0.1", "0.02"):
    print(f"\nFROZEN FEATURES, MLP head, {float(fr):.0%} of the training proteins labelled; mean over held-out proteins (Pearson | ROC-AUC)")
    print(f"  {'features':34s} seeds   mean " + " ".join(f"{t.replace('contact_', 'c_')[:9]:>9s}" for t in TASKS))
    for a in arms:
        for fs in ("static", "esm", "static+esm", "features", "static+features", "static+esm+features"):
            m, n = get(a, fs, fr)
            if m is not None:
                t = np.nanmean(m, 1); print(f"  {a + ' : ' + fs:34s} {n:5d}  {np.nanmean(t):.3f} " + " ".join(f"{v:9.3f}" for v in t))
print("\nEND-TO-END FINE-TUNING")
for a in arms:
    for fr in ("1.0", "0.1"):
        m, n = get(a, "finetune", fr, True)
        if m is not None:
            t = np.nanmean(m, 1); print(f"  {a:18s} labels {float(fr):4.0%} seeds {n}  mean {np.nanmean(t):.3f} " + " ".join(f"{v:9.3f}" for v in t))
print("\nFOLD (13 architectures)")
for a in arms:
    x = [r["fold"] for k, r in R.items() if arm(k) == a and r.get("fold")]
    if x:
        print(f"  {a:18s} seeds {len(x)}  accuracy {np.mean([q['acc'] for q in x]):.3f}  macro-F1 {np.mean([q['macro_f1'] for q in x]):.3f}")

print("\nRULES (README.md)")
lat = [a for a in LATENT if get(a, "features", "1.0")[1]]
if lat and get("random", "features", "1.0")[1]:
    for a in lat:
        d = np.nanmean(get(a, "features", "1.0")[0] - get("random", "features", "1.0")[0], 0); m, lo, hi = ci(d)
        print(f"  R2 {a:10s} - untrained encoder: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'pass' if lo > 0 else 'fail'}")
    best = max(lat, key=val); print(f"  chosen on val: {best}  (val " + ", ".join(f"{a} {val(a):.4f}" for a in lat) + ")")
    ok = []
    for c in CONTROLS:
        x = get(c, "features", "1.0")[0]
        if x is None:
            print(f"  R3 control {c}: missing"); ok.append(False); continue
        d = get(best, "features", "1.0")[0] - x; m, lo, hi = ci(np.nanmean(d, 0))
        win = [t for i, t in enumerate(TASKS) if ci(d[i])[1] > 0]; good = lo > 0 and len(win) >= 3 and any(t.startswith("contact") for t in win); ok.append(good)
        print(f"  R3 {best} - {c:13s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  tasks won: {win}  {'pass' if good else 'fail'}")
    seeds = get(best, "features", "1.0")[1]
    print(f"  R3 {'PASS' if all(ok) and seeds >= 3 else 'not passed'} ({sum(ok)}/{len(CONTROLS)} controls beaten; seeds {seeds}, needs 3)")
    e, f = get("esm", "static+esm", "1.0")[0], get(best, "static+esm+features", "1.0")[0]
    if e is not None and f is not None:
        for i, t in enumerate(TASKS):
            m, lo, hi = ci((f - e)[i]); print(f"  R4 {t:20s} {best} on top of static + ESM-2: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                                                + (("  PASS" if m >= 0.01 and lo > 0 else "  fail") if t.startswith("contact") else "  (MD label, not part of the rule)"))
else:
    print("  not enough results yet")
