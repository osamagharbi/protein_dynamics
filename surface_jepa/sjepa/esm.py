"""ESM-2 650M residue embeddings (sequence baseline) -> data/esm/<protein>.npy.   python -m sjepa.esm --weights DIR"""
import argparse

import numpy as np
import torch

from .common import DATA
from .data import load_splits

ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); a = ap.parse_args()
from transformers import AutoTokenizer, EsmModel
tok = AutoTokenizer.from_pretrained(a.weights); model = EsmModel.from_pretrained(a.weights, add_pooling_layer=False).cuda().eval()
(DATA / "esm").mkdir(exist_ok=True); S = load_splits(); n_done = 0
for k in ("pretrain", "val", "heldout"):
    for n in S[k]:
        f, p = DATA / "esm" / f"{n}.npy", DATA / "proteins" / f"{n}.npz"
        if f.is_file() or not p.is_file():
            continue
        seq = str(np.load(p)["seq"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            h = model(**tok(seq, return_tensors="pt").to("cuda")).last_hidden_state[0, 1:len(seq) + 1]
        assert len(h) == len(seq); np.save(f, h.float().cpu().numpy().astype(np.float16)); n_done += 1
print(f"[esm] {n_done} new proteins")
