"""Train the tile-aligned grid CNN (utils/grid_cnn.py) on cross4_seed42.

    python -m training.train_dsig training/runs/NAME

The constants below are the whole configuration: a commit is one configuration, and
changes to it are made on their own branch. Every checkpoint records its commit.
A run folder that already has a last.pt is continued.

Input per node (6): the design's own x, y, z, anchored, the force on the node (MN; its
direction is fixed), the thickness t of its tile. Output per node (51): stress at the 8
integration points around it (8 x 6) and displacement u (3). The nodal stress is the
solver's own recovery of the integration-point stress (fe_ops.nodal_from_gauss). One
(design, load row) per sample; stress is linear in the load, so the rows superpose.

dS/dt and dKS/dt are total derivatives: through the input t, plus through the node
coordinates X(t), which move along the stored mesh Jacobian dX/dt. The nodal force is
held fixed, as in the labels.

Loss per case, stress in units of its standard deviation:
    value    MSE of the nodal stress + MSE of the integration-point stress + MSE of u
    Sobolev  for SOB_DIRS random directions v over the tiles, the relative error r of
             the model's dS/dt . v against the label, saturated as r / (1 + r/2)
    physics  the two conditions that make a stress field the solution, both linear in the
             integration-point stress and 0 on the labels, saturated the same way and
             ramped in over PHYS_RAMP steps:
             equilibrium    |sum_e B^T sigma detJ - F| relative to the force flow
             compatibility  the work of sigma on self-balanced stress fields
                            (utils/virtual_fields.py), VF_PER_CASE random ones per case
Learning rate: linear warmup, x0.99 per epoch, x0.5 when the epoch's value + Sobolev loss
stops improving (without physics, whose weight changes during the ramp).

Validation every epoch on VAL_DESIGNS designs, single loads and load combinations: von
Mises and KS relative errors, both physics residuals, and dKS/dt against the exact label
next to a constant-direction control. training/eval_dsig.py runs it on every validation design.
"""
import copy
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

from training.dsig_data import (DsigStatic, DesignDataset, CompactDataset, available_designs, design_path, von_mises)
from utils import virtual_fields as vf
from utils.fe_ops import FEOps
from utils.grid_cnn import GridCNN
from utils.structured_grid import grid_index, tile_pitch
from core.fem_adjoint import _CORNER, _GP       # after fe_ops, which undoes core.fem_adjoint's float64 default

DATA = "data/cross4_11x11/cross4_seed42"        # compact/ (training copy, split.json) and val_full/ (whole dS/dt)
MATERIAL = "data/cross4_11x11/CAD_model/material_properties.json"
SEED = 0

DIMS = (96, 384, 384, 384, 384)                 # channels per level, finest first
STRIDES = (3, 3, 2, 2)                          # between the levels; the first ones multiply to a tile (9 cells)
BLOCKS = 2                                      # residual convs per level and side

EPOCHS, EPOCH_STEPS = 30, 3000
BATCH, POOL = 4, 16                             # cases per step, each from another design of a pool of POOL
LR, WEIGHT_DECAY, WARMUP_STEPS = 5e-4, 1e-4, 500
SOB_DIRS = 2
SOB_NODE_POWER = 0.6                            # see rel_err
EQ_WEIGHT, COMPAT_WEIGHT = 0.5, 0.5
PHYS_RAMP = 10000                               # steps until the physics weights are reached
VF_PER_CASE = 8                                 # of the 32 stored per design

KS_RHO = 0.25                                   # per MPa
VAL_DESIGNS, VAL_COMBOS = 60, 4
WORKERS = 6


def build_model(static):
    index, shape = grid_index(static.elements, static.ref_coords)
    pitch, lead = tile_pitch(index, static.elements, static.elem_tile)
    model = GridCNN(6, 51, static.N, shape, pitch, lead, DIMS, STRIDES, BLOCKS)
    model.set_grid(index)
    return model


class Batcher:
    """Physical quantities <-> model inputs and outputs, on one device."""

    def __init__(self, static, st, dev):
        self.s, self.st, self.dev = static, st, dev
        self.perm = torch.as_tensor(static.perm, device=dev)
        self.anch = torch.as_tensor(static.anchored, dtype=torch.float32, device=dev)[:, None]
        self.keep = torch.as_tensor(~static.pad, device=dev)
        self.load_mn = float(static.cfg["load_N"]) / 1e6
        # (N,K): mean over the tiles a node belongs to
        avg = np.zeros((static.N, static.K), dtype=np.float32)
        avg[static.elements.reshape(-1), np.repeat(static.elem_tile, 8)] = 1.0
        self.tile_mean = torch.as_tensor(avg / avg.sum(1, keepdims=True), device=dev)
        mp = json.load(open(MATERIAL))
        self.ops = FEOps(static.elements, static.anchored, mp["young_modulus"], mp["poisson_ratio"]).to(dev)
        # (M,8): where each element's integration points are among the N*8 output slots; a slot is
        # (node, octant around it), so it belongs to at most one element
        E = static.elements
        I = grid_index(E, static.ref_coords)[0][E]                               # (M,8,3)
        octv = (I.mean(1)[:, None, :] > I).astype(np.int64)
        slot = E * 8 + octv[..., 0] * 4 + octv[..., 1] * 2 + octv[..., 2]
        assert len(np.unique(slot)) == slot.size, "two elements share a node-octant slot"
        k_of_p = [int(np.argmin(((_CORNER - np.sign(g)) ** 2).sum(1))) for g in _GP]   # Gauss point -> nearest corner
        self.gidx = torch.as_tensor(slot[:, k_of_p], device=dev)
        self.elem_tile = torch.as_tensor(static.elem_tile, device=dev)

    def geom(self, X0, t0, t, Dt):
        """Node coordinates X(t) (B,N,3): X0 moved along the stored dX/dt, linear in t around
        the design's own t0, so X(t0) = X0 and autograd carries the mesh motion.
        Dt: per case (node (nnz,), tile (nnz,) dims order, v (nnz,3))."""
        out = []
        for b, (node, tile, v) in enumerate(Dt):
            assert len(node), "design without dX/dt (Dt_*): its d/dt would be incomplete"
            out.append(X0[b].float().index_add(0, node, (t[b] - t0[b]).float()[tile][:, None] * v.float()))
        return torch.stack(out)

    def forward(self, model, t, load_w, X):
        """t (B,K) dims order, load_w (B,N) share of the load, X (B,N,3) = geom(...) ->
        integration-point stress (B,M,8,6) MPa, u (B,N,3) mm."""
        st, B, N = self.st, t.size(0), self.s.N
        tn = (t[:, self.perm] - st["t_mean"]) / st["t_std"]                      # (B,K) IRIT order
        x = torch.cat([(X - st["ref_mean"]) / st["ref_std"], self.anch.expand(B, N, 1),
                       (load_w * self.load_mn)[..., None], (tn @ self.tile_mean.T.to(tn.dtype))[..., None]], dim=2)
        o = model(x) * st["y_std"] + st["y_mean"]                                # (B,N,51)
        sig = o[..., :48].reshape(B, N * 8, 6)[:, self.gidx.reshape(-1)].reshape(B, -1, 8, 6)
        return sig, o[..., 48:]

    def gauss_label(self, X, U):
        """(B,M,8,6) MPa integration-point stress of the stored displacement U (mm)."""
        with torch.no_grad():
            return self.ops.gauss_stress(X, U / 1e3)[0] / 1e6

    def eq_rel(self, X, sig, F):
        """(B,) equilibrium residual |sum_e B^T sig detJ - F| / (|force flow| + |F|); sig MPa, F N."""
        r, flow = self.ops.residual_flow_sig(X, sig * 1e6, F)
        return r.flatten(1).norm(dim=1) / (flow.detach().norm(dim=1) + F.flatten(1).norm(dim=1))

    def compat_rel(self, X, sig, ref, v, e0):
        """(B,) compatibility residual of sig (B,M,8,6): rms work on the self-balanced unit fields
        (v (B,n,N,3), e0 (B,n,K,6)) over the energy norm of the label ref, x sqrt(60): about 60
        tile-level modes share a typical error, so 0.1 is ~10% of the stress being incompatible."""
        out = []
        for b in range(len(sig)):
            with torch.no_grad():
                geo = self.ops._elements(X[b])
                T = vf.tau(self.ops, X[b], v[b], e0[b], self.elem_tile, geo)
            out.append(60 ** 0.5 * vf.compat_rel(self.ops, geo, sig[b] * 1e6, T, ref[b] * 1e6))
        return torch.stack(out)

    def ks(self, S, rho):
        """KS (rho per MPa) of von Mises over non-pad nodes; S (...,N,6) MPa."""
        vm = von_mises(S)
        vm = torch.where(self.keep, vm, torch.full_like(vm, -float("inf")))
        m = vm.max(-1, keepdim=True).values.detach()
        return m[..., 0] + torch.logsumexp(rho * (vm - m), -1) / rho


def directional(S, t, dirs):
    """J v of S(t) for each v in dirs (each (B,K)) by double backward:
    g(u) = J^T u is linear in u, and d<g(u), v>/du = J v."""
    u = torch.zeros_like(S, requires_grad=True)
    g = torch.autograd.grad(S, t, u, create_graph=True)[0]
    return [torch.autograd.grad(g, u, v, create_graph=True)[0] for v in dirs]


def saturate(r):
    """Mean of relative errors r, each levelling off at 2."""
    return (r / (1 + r / 2)).mean()


def rel_l2(p, q):
    """per case |p - q| / |q| over (N,6); p, q (B,N,6)."""
    return (p - q).flatten(1).norm(dim=1) / q.flatten(1).norm(dim=1).clamp_min(1e-12)


def rel_err(p, q, power):
    """rel_l2 with each node weighted by |q_n|^(2 power - 2) (|q_n| floored at 1% of the
    case's mean): a node's share of the loss grows like |q_n|^(2 power) instead of |q_n|^2,
    so the stress hot spots around thin tiles do not dominate it."""
    a = q.norm(dim=2)                                                           # (B,N)
    w = (a + 0.01 * a.mean(1, keepdim=True)).pow(2 * power - 2).detach()
    return ((w * (p - q).pow(2).sum(2)).sum(1) / (w * a.pow(2)).sum(1).clamp_min(1e-30)).sqrt()


def label_directions(dSv, V, n, dev):
    """n random directions v (B,K) and the labels' dS/dt . v (B,N,6). A training file holds
    dS/dt along m directions, the rows of V (m,K): v is a random unit-variance mix of them."""
    out = []
    dSv = [a.to(dev, non_blocking=True).float() for a in dSv]
    V = [a.to(dev) for a in V]
    for _ in range(n):
        ws = [torch.randn(len(a), device=dev) / len(a) ** 0.5 for a in dSv]
        out.append((torch.stack([w @ a for w, a in zip(ws, V)]),
                    torch.stack([torch.einsum("k,knc->nc", w, a) for w, a in zip(ws, dSv)])))
    return out


def training_batches(loader, C, rng):
    """Endless batches of BATCH (design, load row) cases. A pool of POOL designs is kept; each
    step takes an unused row of BATCH different ones, and a design leaves the pool once all
    its C rows are used, so a pass over the data sees every case once."""
    vf_rng = random.Random(SEED)                # apart from rng: the cases do not depend on VF_PER_CASE
    while True:
        it, pool = iter(loader), []                                             # pool: [design, unused rows]
        while True:
            while len(pool) < POOL and (d := next(it, None)) is not None:
                left = list(range(C))
                rng.shuffle(left)
                pool.append((d, left))
            if not pool:
                break
            cases = [(pool[k][0], pool[k][1].pop()) for k in rng.sample(range(len(pool)), min(BATCH, len(pool)))]
            pool = [e for e in pool if e[1]]
            fields = [vf_rng.sample(range(len(d["vf_v"])), VF_PER_CASE) for d, c in cases]
            yield {"t": torch.stack([d["t"] for d, c in cases]), "X0": torch.stack([d["coords"] for d, c in cases]),
                   **{k: torch.stack([d[k][c] for d, c in cases]) for k in ("load_w", "S", "U", "F")},
                   **{k: torch.stack([d[k][f] for (d, c), f in zip(cases, fields)]) for k in ("vf_v", "vf_e0")},
                   "dSv": [d["dSv"][c] for d, c in cases], "V": [d["V"] for d, c in cases],
                   "Dt": [(d["Dt_node"], d["Dt_tile"], d["Dt_v"]) for d, c in cases]}


def compute_stats(static, ids):
    """Input and output scaling, from 40 training designs."""
    ys, ts, us = [], [], []
    for i in random.Random(SEED).sample(ids, 40):
        z = np.load(design_path(static.root, i))
        ys.append(torch.as_tensor(z["S"][:, ::3]).reshape(-1, 6).double())
        us.append(torch.as_tensor(z["U"][:, ::3]).reshape(-1, 3).double())
        ts.append(torch.as_tensor(z["t"]).double())
    y, u, t, ref = torch.cat(ys), torch.cat(us), torch.cat(ts), torch.as_tensor(static.ref_coords)
    return {k: v.float() for k, v in {
        "y_mean": torch.cat([y.mean(0).repeat(8), u.mean(0)]), "y_std": torch.cat([y.std(0).repeat(8), u.std(0)]),
        "s_std": y.std(0), "u_std": u.std(0), "t_mean": t.mean(), "t_std": t.std(),
        "ref_mean": ref.mean(0), "ref_std": ref.std(0)}.items()}


def control_directions(static, ids):
    """(C,K) per-row mean of the unit-normalized dKS/dt over training designs:
    the input-independent constant-direction predictor."""
    acc = np.zeros((len(static.rows), static.K))
    for i in ids:
        d = np.load(design_path(static.root, i))["dks"].astype(np.float64)
        acc += d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-30)
    return torch.as_tensor(acc / len(ids), dtype=torch.float32)


def grad_metrics(p, t):
    """cosine, wrong-way mass, sign agreement of predicted vs true dKS/dt; (n,K)."""
    cos = (p * t).sum(1) / (p.norm(dim=1) * t.norm(dim=1)).clamp_min(1e-30)
    wrong = torch.sign(p) != torch.sign(t)
    mass = (t.abs() * wrong).sum(1) / t.abs().sum(1).clamp_min(1e-30)
    return cos, mass, (~wrong).float().mean(1)


def combo_weights(n, C, seed):
    """(n,C) load combinations: equal weights, then Dirichlet(1) draws."""
    W = np.random.default_rng(seed).dirichlet(np.ones(C), size=n - 1)
    return torch.as_tensor(np.concatenate([np.full((1, C), 1.0 / C), W]), dtype=torch.float32)


def val_loader(static, n):
    """The first n validation designs, with the whole dS/dt."""
    vs = copy.copy(static)
    vs.root = f"{DATA}/val_full"
    ids = json.load(open(f"{DATA}/compact/split.json"))["val"][:n]
    missing = set(ids) - set(available_designs(vs.root))
    assert not missing, f"validation designs without a full file: {sorted(missing)[:5]}"
    return torch.utils.data.DataLoader(DesignDataset(vs, ids), num_workers=3, collate_fn=lambda x: x[0], batch_size=1,
                                       persistent_workers=True, prefetch_factor=2)


def validate(model, loader, bt, ctrl):
    model.eval()
    dev, C = bt.dev, len(bt.s.rows)
    ctrl = ctrl.to(dev)
    agg = {"single": {}, "combo": {}}

    def add(part, **values):
        for k, v in values.items():
            agg[part].setdefault(k, []).extend(v.tolist())

    def compare(part, S_p, S_t, ks_p, ks_t, g_p, g_t, g_c):
        vp, vt = von_mises(S_p), von_mises(S_t)
        add(part, vm_rel=(vp - vt).norm(dim=1) / vt.norm(dim=1), ks_rel=(ks_p - ks_t).abs() / ks_t)
        add(part, **dict(zip(("cos", "mass", "sign"), grad_metrics(g_p, g_t))))
        add(part, **dict(zip(("ctrl_cos", "ctrl_mass", "ctrl_sign"), grad_metrics(g_c, g_t))))

    for d in loader:
        d = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in d.items()}
        S_t, dS = d["S"], d["dS"]                                                # dS (C,K,N,6) f16
        t0 = d["t"].expand(C, -1)
        t = t0.clone().requires_grad_(True)
        X = bt.geom(d["coords"].expand(C, -1, -1), t0, t, [(d["Dt_node"], d["Dt_tile"], d["Dt_v"])] * C)
        sig, u = bt.forward(model, t, d["load_w"], X)
        S_p = bt.ops.nodal_from_gauss(sig)
        # --- single loads ---
        ks_p = bt.ks(S_p, KS_RHO)
        g_p = torch.autograd.grad(ks_p.sum(), t, retain_graph=True)[0]           # (C,K)
        compare("single", S_p.detach(), S_t, ks_p.detach(), d["ks"], g_p, d["dks"], ctrl)
        X0, sig = d["coords"].expand(C, -1, -1), sig.detach()
        add("single", u_rel=rel_l2(u.detach(), d["U"]), eq_rel=bt.eq_rel(X0, sig, d["F"]),
            compat_rel=bt.compat_rel(X0, sig, bt.gauss_label(X0, d["U"]), *(d[k].expand(C, -1, -1, -1) for k in ("vf_v", "vf_e0"))))
        gen = torch.Generator(device=dev).manual_seed(int(d["id"]))
        dirs = [torch.randn(C, bt.s.K, device=dev, generator=gen) for _ in range(SOB_DIRS)]
        for v, Jv in zip(dirs, directional(S_p, t, dirs)):
            Jt = torch.stack([torch.einsum("k,knc->nc", v[c], dS[c].float()) for c in range(C)])
            add("single", dS_rel=rel_l2(Jv.detach(), Jt))
        # --- combinations ---
        W = combo_weights(VAL_COMBOS, C, int(d["id"])).to(dev)                   # (n,C)
        Sc_p = torch.einsum("wc,cnk->wnk", W, S_p)
        ksc_p = bt.ks(Sc_p, KS_RHO)
        gc_p = torch.stack([torch.autograd.grad(k, t, retain_graph=True)[0].sum(0) for k in ksc_p])
        Sc_t = torch.einsum("wc,cnk->wnk", W, S_t).requires_grad_(True)
        ksc_t = bt.ks(Sc_t, KS_RHO)
        gS = torch.autograd.grad(ksc_t.sum(), Sc_t)[0]                           # (n,N,6) dKS_w/dS_w
        gc_t = sum(W[:, c:c + 1] * torch.einsum("wnk,jnk->wj", gS, dS[c].float()) for c in range(C))
        compare("combo", Sc_p.detach(), Sc_t.detach(), ksc_p.detach(), ksc_t.detach(), gc_p, gc_t, W @ ctrl)
    model.train()
    out = {}
    for part, a in agg.items():
        for k, v in a.items():
            if k.endswith(("cos", "rel")):
                out[f"{part}/{k}_median"] = float(np.median(v))
                if k.endswith("rel"):
                    out[f"{part}/{k}_p90"] = float(np.percentile(v, 90))
            else:
                out[f"{part}/{k}"] = float(np.mean(v))
        out[f"{part}/n"] = len(a["cos"])
    return out


def fmt_val(v):
    lines = []
    for part in ("single", "combo"):
        g = lambda k: v[f"{part}/{k}"]
        lines.append(
            f"  {part:6s} n={g('n')}: control cos {g('ctrl_cos_median'):+.3f} wrong-mass {g('ctrl_mass'):.1%} "
            f"sign {g('ctrl_sign'):.1%} | model cos {g('cos_median'):+.3f} wrong-mass {g('mass'):.1%} sign {g('sign'):.1%} "
            f"| KS rel {g('ks_rel_median'):.4f} (p90 {g('ks_rel_p90'):.4f}) vm rel {g('vm_rel_median'):.4f}"
            + (f" dS-dir rel {g('dS_rel_median'):.4f} (p90 {g('dS_rel_p90'):.4f}) u rel {g('u_rel_median'):.4f} "
               f"equilibrium rel {g('eq_rel_median'):.4f} compatibility rel {g('compat_rel_median'):.4f}"
               if part == "single" else ""))
    return "\n".join(lines)


def git_commit():
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("+uncommitted" if git("status", "--porcelain", "-uno", "--", "*.py") else "")


def halve_lr(epoch, loss, best):
    """When the epoch loss stops improving."""
    return loss > best * 0.995


def main(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    commit = git_commit()
    print(f"[commit] {commit}", flush=True)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    dev = torch.device("cuda")

    static = DsigStatic(f"{DATA}/compact")
    split = json.load(open(f"{DATA}/compact/split.json"))
    assert not set(split["train"]) & set(split["val"])
    print(f"[data] {len(split['train'])} train / {len(split['val'])} val designs, validating on {VAL_DESIGNS}", flush=True)

    model = build_model(static).to(dev)
    torch.manual_seed(SEED)                     # the same batches whatever the model's size
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters; levels {model.shapes}, "
          f"one point per tile at level {model.tile_level}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    last = os.path.join(run_dir, "last.pt")
    start_epoch, step, best, prev_epoch_loss, lr_scale = 0, 0, -float("inf"), float("inf"), 1.0
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch, step, best = ck["epoch"], ck["step"], ck["best"]
        prev_epoch_loss, lr_scale = ck["prev_epoch_loss"], ck["lr_scale"]
        st, ctrl = {k: v.cpu() for k, v in ck["stats"].items()}, ck["ctrl"].cpu()
        print(f"[resume] epoch {start_epoch}, step {step}, best combo cos {best:.4f}, saved by commit {ck['commit']}", flush=True)
    else:
        st, ctrl = compute_stats(static, split["train"]), control_directions(static, split["train"])
    bt = Batcher(static, {k: v.to(dev) for k, v in st.items()}, dev)

    def save(name, epoch, val, with_opt=False):
        path = os.path.join(run_dir, name)
        torch.save({"model": model.state_dict(), **({"opt": opt.state_dict()} if with_opt else {}),
                    "epoch": epoch, "step": step, "best": best, "prev_epoch_loss": prev_epoch_loss, "lr_scale": lr_scale,
                    "stats": st, "ctrl": ctrl, "ref_coords": static.ref_coords, "commit": commit, "val": val}, path + ".tmp")
        os.replace(path + ".tmp", path)

    train_loader = torch.utils.data.DataLoader(
        CompactDataset(static, split["train"]), batch_size=1, shuffle=True, num_workers=WORKERS,
        collate_fn=lambda x: x[0], persistent_workers=True, prefetch_factor=2)
    vloader = val_loader(static, VAL_DESIGNS)
    batches = training_batches(train_loader, len(static.rows), rng)
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    s_std, u_std = bt.st["s_std"], bt.st["u_std"]
    model.train()
    for epoch in range(start_epoch, EPOCHS):
        t_ep, t_log, ep_loss, run = time.time(), time.time(), 0.0, []
        for _ in range(EPOCH_STEPS):
            b = next(batches)
            lr = LR * lr_scale * min(1.0, (step + 1) / WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr
            t0, X0, load_w, S_t, U, F, vf_v, vf_e0 = (b[k].to(dev, non_blocking=True) for k in
                                                      ("t", "X0", "load_w", "S", "U", "F", "vf_v", "vf_e0"))
            t = t0.clone().requires_grad_(True)
            X = bt.geom(X0, t0, t, [tuple(a.to(dev) for a in D) for D in b["Dt"]])
            sig, u = bt.forward(model, t, load_w, X)
            S = bt.ops.nodal_from_gauss(sig)
            # both stress terms: recovery to the nodes amplifies differences between integration
            # points ~2.5x, so integration-point supervision alone clips the peaks
            sig_t = bt.gauss_label(X0, U)
            value = ((((S - S_t) / s_std) ** 2).mean() + (((sig - sig_t) / s_std) ** 2).mean()
                     + (((u - U) / u_std) ** 2).mean())
            dirs, labels = zip(*label_directions(b["dSv"], b["V"], SOB_DIRS, dev))
            r = torch.stack([rel_err(Jv, Jt, SOB_NODE_POWER) for Jv, Jt in zip(directional(S, t, dirs), labels)])
            sob = saturate(r)
            r_eq, r_co = bt.eq_rel(X0, sig, F), bt.compat_rel(X0, sig, sig_t, vf_v, vf_e0)
            phys = min(1.0, (step + 1) / PHYS_RAMP) * (EQ_WEIGHT * saturate(r_eq) + COMPAT_WEIGHT * saturate(r_co))
            loss = value + sob + phys
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run.append([float(x) for x in (value + sob, value, sob, r.mean(), gnorm, phys, r_eq.mean(), r_co.mean())])
            ep_loss += run[-1][0] / EPOCH_STEPS
            if step % 100 == 0:
                m, gmax, rate = np.mean(run, axis=0), max(x[4] for x in run), len(run) / (time.time() - t_log)
                print(f"[train] epoch {epoch} step {step} loss {m[0]:.4f} (value {m[1]:.4f}, sob {m[2]:.4f}, dS-dir rel {m[3]:.3f}) "
                      f"+ physics {m[5]:.4f} (equilibrium {m[6]:.4f}, compatibility {m[7]:.4f}) "
                      f"lr {lr:.2e} grad {m[4]:.2f} (max {gmax:.1f}) {rate:.2f} steps/s "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                log.write(json.dumps({"step": step, "epoch": epoch, **dict(zip(("loss", "value", "sob", "r", "gnorm", "phys", "eq", "compat"), m.tolist())),
                                      "gmax": gmax, "lr": lr}) + "\n"); log.flush()
                t_log, run = time.time(), []
        if halve_lr(epoch, ep_loss, prev_epoch_loss):
            lr_scale *= 0.5
            print(f"[lr] epoch loss {ep_loss:.4f}, best before {prev_epoch_loss:.4f}: lr x0.5", flush=True)
        lr_scale *= 0.99
        prev_epoch_loss = min(prev_epoch_loss, ep_loss)
        print(f"[epoch] {epoch} done: loss {ep_loss:.4f}, {(time.time() - t_ep) / 60:.1f} min", flush=True)
        t_v = time.time()
        v = validate(model, vloader, bt, ctrl)
        print(f"[val] epoch {epoch} step {step} ({time.time() - t_v:.0f} s):\n" + fmt_val(v), flush=True)
        log.write(json.dumps({"step": step, "epoch": epoch, "val": v}) + "\n"); log.flush()
        if v["combo/cos_median"] > best:
            best = v["combo/cos_median"]
            save("best.pt", epoch + 1, v)
        save("last.pt", epoch + 1, v, with_opt=True)


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: python -m training.train_dsig RUN_DIR"
    main(sys.argv[1])
