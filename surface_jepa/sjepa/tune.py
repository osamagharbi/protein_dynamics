"""Choose the weight of the prediction loss from the HEALTH of short runs only (no labels, no downstream task):
the largest weight for which every latent video arm is healthy (README, R1).   python -m sjepa.tune"""
import json

from .common import RUNS, write_json

ARMS, W = ["ptj", "vjepa", "block", "s2d"], [0.25, 0.5, 1.0]
healthy = lambda x: x["rank_within"] >= 64 and x["between"] <= 0.60


def last(run):
    f = RUNS / "tune" / run / "log.json"
    return json.loads(f.read_text())[-1] if f.is_file() else None


def main():
    print(f"{'run':18s} {'loss_pred':>9s} {'r2':>6s} {'std':>5s} {'within':>7s} {'between':>8s}")
    ok = {}
    for w in W:
        r = {a: last(f"{a}_s0_w{w}") for a in ARMS}
        for a, x in r.items():
            print(f"{a + '_w' + str(w):18s} " + ("missing" if x is None else f"{x['loss_pred']:9.4f} {x['r2']:6.3f} {x['std']:5.2f} {x['rank_within']:7.0f} {x['between']:8.2f}  {'healthy' if healthy(x) else 'COLLAPSED'}"))
        ok[w] = all(x is not None and healthy(x) for x in r.values())
    for a in ("ptj_pub", "vjepa_pub"):
        x = last(f"{a}_s0")
        print(f"{a:18s} " + ("missing" if x is None else f"{x['loss_pred']:9.4f} {x['r2']:6.3f} {x['std']:5.2f} {x['rank_within']:7.0f} {x['between']:8.2f}  {'healthy' if healthy(x) else 'COLLAPSED'}   (as published)"))
    good = [w for w in W if ok[w]]
    if not good:
        print("no weight is healthy for all four arms: nothing chosen, do not start the pre-training"); return
    write_json(RUNS / "tune.json", {"w_pred": max(good), "healthy_for_all_arms": good})
    print(f"chosen weight of the prediction loss: {max(good)}  (healthy for all arms: {good})  -> {RUNS / 'tune.json'}")


if __name__ == "__main__":
    main()
