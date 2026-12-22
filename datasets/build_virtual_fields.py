"""Self-balanced stress fields (utils/virtual_fields.py) for every design of a compact set.
Reads the design's coords only; seeded by (seed, design index), so reproducible.

    python -m datasets.build_virtual_fields DATASET_DIR [n_fields=32] [seed=42] [--loop]
Writes DATASET_DIR/vf/<id>.npz: e0 (n,K,6), v (n,N,3) float32. Any number of workers can run
(each claims ids with an O_EXCL file); --loop keeps waiting for new designs until DATASET_DIR/vf/STOP.
"""
import os
import sys
import time

import numpy as np
import torch

from training.dsig_data import available_designs
from utils import virtual_fields as vf
from utils.fe_ops import FEOps

a = [x for x in sys.argv[1:] if not x.startswith("--")]
root, n, seed = a[0], int(a[1]) if len(a) > 1 else 32, int(a[2]) if len(a) > 2 else 42
torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 2))
m = np.load(f"{root}/mesh.npz")
ops, et = FEOps(m["elements"].astype(np.int64), m["anchored"].astype(bool)), torch.as_tensor(m["elem_tile"].astype(np.int64))
out = f"{root}/vf"
os.makedirs(f"{out}/claims", exist_ok=True)
while True:
    k = 0
    for i in available_designs(root):
        p = f"{out}/{i:05d}.npz"
        if os.path.exists(p):
            continue
        try:
            os.close(os.open(f"{out}/claims/{i:05d}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        with np.load(f"{root}/designs/{i:05d}.npz") as z:
            X = torch.as_tensor(z["coords"].astype(np.float64))
        e0, v = vf.make_fields(ops, X, et, n, np.random.default_rng([seed, i, 1]))
        np.savez(f"{p}.tmp.npz", e0=e0.numpy().astype(np.float32), v=v.numpy().astype(np.float32))
        os.replace(f"{p}.tmp.npz", p)
        k += 1
    print(f"{k} done", flush=True)
    if "--loop" not in sys.argv or os.path.exists(f"{out}/STOP"):
        break
    time.sleep(60)
