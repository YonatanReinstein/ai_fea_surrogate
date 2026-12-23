"""Evaluate the old grid CNN (this worktree, branch gridcnn) on a compare-family
test set built by datasets/build_general_dataset.py (cross4 11x11, 11 end loads).
Same metrics as training/train_general.py's validate: per load case and per load
combination, cosine of dKS/dt and relative KS error against the exact values.

    PYTHONPATH=. python eval_old_on_general.py CKPT TEST_DIR OUT_JSON [max_designs]
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

from training.dsig_data import DsigStatic, von_mises
from training.train_dsig import Batcher, build_model


def main():
    ck_path, test, out = sys.argv[1:4]
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    dev = "cuda"
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    files = sorted(f for f in os.listdir(os.path.join(test, "designs")) if f.endswith(".npz"))[:nmax]
    z0 = np.load(os.path.join(test, "designs", files[0]))
    root = tempfile.mkdtemp()
    np.savez(os.path.join(root, "mesh.npz"), node_ids=np.arange(len(z0["q"])), elements=z0["elements"],
             elem_tile=z0["elem_tile"], anchored=z0["anchored"], pad=z0["pad"], load_rows=np.arange(11))
    json.dump({"load_N": 5e7, "load_dir": [0.0, -1.0, 0.0]}, open(os.path.join(root, "config.json"), "w"))
    np.save(os.path.join(root, "ref_coords.npy"), ck["ref_coords"])
    print("test coords vs the old model's reference coords: max diff",
          float(np.abs(z0["x"] - ck["ref_coords"]).max()), flush=True)
    static = DsigStatic(root)
    st = {k: v.to(dev) for k, v in ck["stats"].items()}
    bt = Batcher(static, st, dev)
    model = build_model(ck["model_kwargs"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    rho, C = 0.25, 11
    keep = torch.as_tensor(~static.pad, device=dev)
    res = {"single_cos": [], "single_ks": [], "combo_cos": [], "combo_ks": []}
    for f in files:
        z = np.load(os.path.join(test, "designs", f))
        t = torch.as_tensor(z["t"], device=dev)[None].expand(C, -1).clone().requires_grad_(True)
        lw = torch.as_tensor(-z["force"][:, :, 1] / 5e7, device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            S_p = bt.forward(model, t, lw, list(range(C)))
        W = torch.as_tensor(z["combo"], device=dev)
        Sc = torch.cat([S_p, torch.einsum("wc,cnk->wnk", W, S_p)])
        vm = von_mises(Sc)
        vk = torch.where(keep[None], vm, torch.full_like(vm, -float("inf")))
        m0 = vk.max(1, keepdim=True).values.detach()
        ks = m0[:, 0] + torch.logsumexp(rho * (vk - m0), 1) / rho
        g = torch.stack([torch.autograd.grad(ks[i], t, retain_graph=i < len(ks) - 1)[0].sum(0) for i in range(len(ks))])
        dks = torch.as_tensor(z["dks"], device=dev)
        cos = ((g * dks).sum(1) / (g.norm(dim=1) * dks.norm(dim=1))).cpu().numpy()
        ke = ((ks - torch.as_tensor(z["ks"], device=dev)).abs() / torch.as_tensor(z["ks"], device=dev)).detach().cpu().numpy()
        res["single_cos"] += cos[:C].tolist(); res["single_ks"] += ke[:C].tolist()
        res["combo_cos"] += cos[C:].tolist(); res["combo_ks"] += ke[C:].tolist()
    summ = {k: float(np.median(v)) for k, v in res.items()}
    summ.update({k + "_p90": float(np.percentile(v, 90 if "ks" in k else 10)) for k, v in res.items()})
    summ["designs"] = len(files)
    json.dump({"summary": summ, "per_case": res}, open(out, "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
