"""Paths and small helpers shared by every step."""
import json
import os
import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SJEPA_DATA", REPO / "surface_jepa" / "data"))       # raw/, proteins/, splits.json
RUNS = Path(os.environ.get("SJEPA_RUNS", REPO / "surface_jepa" / "runs"))       # checkpoints
RESULTS = Path(os.environ.get("SJEPA_RESULTS", REPO / "surface_jepa" / "results"))  # small JSON files

AA = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
AA1 = dict(zip(AA, "ARNDCQEGHILKMFPSTWYV"))
MAXSASA = dict(zip(AA, [129., 274, 195, 193, 167, 225, 223, 104, 224, 197, 201, 236, 224, 240, 159, 155, 172, 285, 263, 174]))
ELEMENTS = ["C", "N", "O", "S"]
RADIUS = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
PROBE = 1.4
N_DIRS = 32


def directions(n=N_DIRS):
    """Fibonacci sphere, the fixed set of surface-point directions (also their normals)."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)


def seed_all(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def atomic_save(obj, path):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}"); torch.save(obj, tmp); os.replace(tmp, path)
