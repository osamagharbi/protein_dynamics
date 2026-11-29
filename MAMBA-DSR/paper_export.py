#!/usr/bin/env python3
"""Export every held-out and training-frame result as flat tables (input of paper tables).

    python paper_export.py           # -> exp/paper_export/ and exp/paper_export.tar.gz (~1 MB)

per_frame.csv.gz  case, tag, split, window, frame, method, iou, chamfer, nc
                  one row per held-out prediction: every method of every run in
                  exp/heldout_summary/*.csv, on exactly the frames of that summary row
train.csv         method, case, tag, n, iou, chamfer, nc   (training-frame reconstruction means)
summary.csv       the held-out summary rows as eval_heldout.py --report reads them
manifest.json     git revision, date, row counts
Metrics: DSR's implementation, resolution 128, normalized coordinates (see eval_heldout.py).
"""
import csv
import gzip
import json
import math
import re
import subprocess
import tarfile
import sys
import time

from eval_heldout import RECON, ROOT, per_frame_metrics

OUT = ROOT / "exp" / "paper_export"


def held_out(summary_rows):
    out, seen = [], set()
    for r in summary_rows:
        frames = [int(f) for f in r["frames"].split()]
        got = per_frame_metrics(r["case"], r["tag"], r["method"], r["split"])
        for f in frames:
            key = (r["case"], r["tag"], r["split"], r["window"], f, r["method"])
            if key in seen:
                continue
            seen.add(key)
            iou, cd, nc = got.get(f, (math.nan,) * 3)
            out.append({"case": r["case"], "tag": r["tag"], "split": r["split"], "window": r["window"],
                        "frame": f, "method": r["method"], "iou": iou, "chamfer": cd, "nc": nc})
    return out


def training_frames():
    rows = []
    for f in sorted((ROOT / "exp" / "paper_summary").glob("*.csv")):
        m = re.fullmatch(r"(.+?)(_s\d+)?(_smoke)?", f.stem)
        r = next(csv.DictReader(f.open()), None)
        if m and r and not m.group(3):
            rows.append({"method": "MAMBA-DSR", "case": m.group(1), "tag": m.group(2) or "",
                         "n": r.get("evaluated_frames", ""), "iou": r["iou_mean"],
                         "chamfer": r.get("chamfer_mean", ""), "nc": r.get("normal_consistency_mean", "")})
    for f in sorted(RECON.glob("DSR_*_paper_train_eval*/metrics.json")):
        m = re.fullmatch(r"DSR_(.+)_\1_paper_train_eval(_s\d+)?", f.parent.name)
        if m:
            mean = json.loads(f.read_text())["mean"]
            rows.append({"method": "DSR", "case": m.group(1), "tag": m.group(2) or "", "n": "",
                         "iou": mean.get("iou"), "chamfer": mean.get("chamfer"),
                         "nc": mean.get("normal_consistency")})
    for f in sorted((ROOT / "exp" / "flow_summary").glob("*.csv")):
        r = next(csv.DictReader(f.open()), None)
        if r and (not r["tag"].endswith("_smoke") or "--include-smoke" in sys.argv):
            rows.append({"method": "MAMBA-Flow", "case": r["case"], "tag": r["tag"], "n": r.get("evaluated_frames", ""),
                         "iou": r["iou_mean"], "chamfer": r.get("chamfer_mean", ""),
                         "nc": r.get("normal_consistency_mean", "")})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for f in sorted((ROOT / "exp" / "heldout_summary").glob("*.csv")):
        if not f.stem.endswith("_smoke") or "--include-smoke" in sys.argv:     # (smoke: plumbing tests)
            summary += list(csv.DictReader(f.open()))
    per_frame = held_out(summary)
    train = training_frames()
    with gzip.open(OUT / "per_frame.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "tag", "split", "window", "frame", "method", "iou", "chamfer", "nc"])
        w.writeheader(); w.writerows(per_frame)
    for name, rows in (("train.csv", train), ("summary.csv", summary)):
        with open(OUT / name, "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in rows for k in r)) or ["case"]
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    missing = sum(1 for r in per_frame if not math.isfinite(r["iou"]))
    manifest = {"git": rev, "date": time.strftime("%F %T"), "per_frame_rows": len(per_frame),
                "per_frame_without_metrics": missing, "train_rows": len(train), "summary_rows": len(summary),
                "runs": sorted({r["case"] + r["tag"] for r in summary})}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with tarfile.open(OUT.parent / "paper_export.tar.gz", "w:gz") as tar:
        tar.add(OUT, arcname="paper_export")
    print(f"{len(per_frame)} per-frame rows ({missing} without metrics), {len(train)} training rows, "
          f"{len(summary)} summary rows -> {OUT.parent / 'paper_export.tar.gz'}")


if __name__ == "__main__":
    main()
