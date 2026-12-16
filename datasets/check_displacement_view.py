"""Gate for the physics-supervised surrogate: are the --save_u labels exactly
consistent with the physics on the dataset mesh? For each design, with
utils.fe_ops (torch, the solver's own C3D8I):
  1. stress from U         nodal_stress(coords, U) vs the stored S
  2. equilibrium           K(coords) U - F at free nodes, relative to the force
                           flowing through each node (should be ~float32 noise)
  3. stress sensitivity    d/dt_k nodal_stress(X(t), U(t)) =
                           nodal_stress(X, dU_k) + jvp_X(nodal_stress(., U), dX/dt_k)
                           vs the stored dS (float16), for a few tiles
  4. load balance          sum of F = (0, -F_total, 0); reactions = -(K U)[anchored]
    python -m datasets.check_displacement_view DATASET_DIR [--designs 0,9] [--tiles 8] [--device cuda]
"""
import argparse, glob, json, os
import numpy as np
import torch

from utils.fe_ops import FEOps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--designs", default="")
    p.add_argument("--max_designs", type=int, default=20)
    p.add_argument("--tiles", type=int, default=8, help="tiles per design for the dS check")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    mesh = np.load(f"{a.dataset}/mesh.npz")
    mp = json.load(open("data/cross4_11x11/CAD_model/material_properties.json"))
    ops = FEOps(mesh["elements"], mesh["anchored"], mp["young_modulus"], mp["poisson_ratio"]).to(dev)
    files = sorted(glob.glob(f"{a.dataset}/designs/*.npz"))
    if a.designs:
        want = {int(x) for x in a.designs.split(",")}
        files = [f for f in files if int(os.path.basename(f)[:5]) in want]
    files = files[:a.max_designs]
    rng = np.random.default_rng(0)
    worst = {"S": 0.0, "res_med": 0.0, "res_max": 0.0, "dS": 0.0, "load": 0.0}
    for f in files:
        d = np.load(f)
        if "U" not in d:
            print(f"{f}: no U (built without --save_u)"); continue
        X = torch.as_tensor(d["coords"], dtype=torch.float64, device=dev)
        U = torch.as_tensor(d["U"], dtype=torch.float64, device=dev) / 1e3             # mm -> m
        Fn = torch.as_tensor(d["F"], dtype=torch.float64, device=dev)
        S = torch.as_tensor(d["S"], dtype=torch.float64, device=dev)                    # MPa
        with torch.no_grad():
            Sp = ops.nodal_stress(X, U) / 1e6
            e_S = float((Sp - S).norm() / S.norm())
            r = ops.residual(X, U, Fn).norm(dim=-1)                                     # (C,N)
            flow = ops.node_flow(X, U)
            free = ~ops.anchored
            # global: |K U - F| over all free nodes relative to the force flow
            # (per-node ratios are meaningless at bare corner nodes that carry
            # ~0 N, where float32 round-off in U is the whole residual)
            res_med = float((r[:, free].norm(dim=1) / flow[:, free].norm(dim=1)).max())
            res_max = float(r[:, free].max())                                           # N, worst node
            kint = ops.internal_force(X, U)
            react = kint[:, ops.anchored].sum(1)                                        # (C,3)
            e_load = float((react + Fn.sum(1)).norm(dim=-1).max() / Fn.sum(1).norm(dim=-1).max())
        # dS check on a few tiles
        K = d["dS"].shape[1]
        tiles = rng.choice(K, size=min(a.tiles, K), replace=False)
        dU = d["dU"]
        nodes, ttile, v = d["Dt_node"], d["Dt_tile"], d["Dt_v"]
        errs = []
        for k in tiles:
            Vk = torch.zeros_like(X)
            sel = ttile == k
            Vk[torch.as_tensor(nodes[sel], device=dev).long()] = torch.as_tensor(v[sel], dtype=torch.float64, device=dev)
            dUk = torch.as_tensor(dU[:, k].astype(np.float32), dtype=torch.float64, device=dev) / 1e3
            _, geo_term = torch.func.jvp(lambda X_: ops.nodal_stress(X_, U), (X,), (Vk,))
            dSp = (ops.nodal_stress(X, dUk) + geo_term).detach() / 1e6
            dSl = torch.as_tensor(d["dS"][:, k].astype(np.float32), dtype=torch.float64, device=dev)
            errs.append(float((dSp - dSl).norm() / dSl.norm().clamp(min=1e-12)))
        if a.verbose:
            print("   per-tile dS err:", " ".join(f"{k}:{e:.1e}" for k, e in zip(tiles, errs)))
        e_dS = max(errs)
        print(f"{os.path.basename(f)}: S from U rel err {e_S:.2e} | equilibrium |KU-F|/|flow| {res_med:.1e}, worst node {res_max:.2g} N (load 5e7 N) "
              f"| dS rel err (max over {len(tiles)} tiles) {e_dS:.2e} | load balance {e_load:.1e}", flush=True)
        for k_, v_ in (("S", e_S), ("res_med", res_med), ("res_max", res_max), ("dS", e_dS), ("load", e_load)):
            worst[k_] = max(worst[k_], v_)
    print("WORST over designs:", {k: f"{v:.2e}" for k, v in worst.items()})


if __name__ == "__main__":
    main()
