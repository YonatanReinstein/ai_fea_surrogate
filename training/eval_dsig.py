"""Evaluate --mixed checkpoints on every validation design of their split (random split of the
dataset), all 11 load rows: accuracy and both physical conditions.

    python -m training.eval_dsig RUN_DIR[:ckpt.pt] ... [--vf DIR] [--n 200] [--out eval.json]
"""
import argparse
import json
import os

import numpy as np
import torch

from training import train_dsig as T
from training.dsig_data import DesignDataset, DsigStatic
from utils.fe_ops import FEOps

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--vf", default="", help="default: the run's own --vf")
p.add_argument("--n", type=int, default=10 ** 6)
p.add_argument("--out", default="")
a = p.parse_args()
dev = torch.device("cuda")
res = {}
for r in a.runs:
    run, _, ck = r.partition(":")
    ck = torch.load(os.path.join(run, ck or "last.pt"), map_location=dev, weights_only=False)
    args = argparse.Namespace(**ck["args"])
    assert args.mixed
    s = DsigStatic(args.data)
    s.u_root, s.vf_root = args.u_data or None, a.vf or args.vf or None
    if getattr(args, "val_full", ""):               # compact training data: the whole dS/dt is in the full files
        s.root = args.val_full
    st = {k: v.to(dev) for k, v in ck["stats"].items()}
    bt = T.Batcher(s, st, dev)
    mp = json.load(open("data/cross4_11x11/CAD_model/material_properties.json"))
    bt.enable_mixed(FEOps(s.elements, s.anchored, mp["young_modulus"], mp["poisson_ratio"]).to(dev))
    model = T.build_model(ck["model_kwargs"]).to(dev)
    model.load_state_dict(ck["model"])
    ids = json.load(open(os.path.join(run, "split.json")))["val"][:a.n]
    args.val_max_designs = len(ids)
    dl = torch.utils.data.DataLoader(DesignDataset(s, ids, with_u=True), batch_size=1, num_workers=3, collate_fn=lambda x: x[0])
    v = T.validate(model, dl, bt, args, dev, ck["ctrl"])
    res[r] = {"epoch": ck["epoch"], "step": ck["step"], "designs": len(ids), **v}
    g = lambda k: v[f"single/{k}"]
    print(f"{r} epoch {ck['epoch']} step {ck['step']} on {len(ids)} designs: KS {g('ks_rel_median'):.4f} ({g('ks_rel_p90'):.4f}) "
          f"field {g('vm_rel_median'):.4f} ({g('vm_rel_p90'):.4f}) dS {g('dS_rel_median'):.4f} ({g('dS_rel_p90'):.4f}) dKS cos {g('cos_median'):.4f} "
          f"| equilibrium {g('eq_rel_median'):.4f} ({g('eq_rel_p90'):.4f}) compatibility {g('compat_rel_median'):.4f} ({g('compat_rel_p90'):.4f})", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
