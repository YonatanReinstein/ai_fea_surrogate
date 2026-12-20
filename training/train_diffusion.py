"""Conditional diffusion surrogate on the cross4 stress dataset.

Generates the nodal stress tensor S (N,6) of one (design, load row), conditioned
on the same per-node inputs as the grid CNN (training/train_dsig.py forward_grid:
reference coords, anchored, nodal force, thickness of the node's tile). The
denoiser is the grid CNN's U-Net with the noise level as a second input
(utils/diffusion_unet.py).

Diffusion: EDM (Karras et al. 2022). Target y = (S - s_mean) / s_std (the CNN
runs' statistics, so sigma_data = 1); training noise ln sigma ~ N(-1.2, 1.2^2);
preconditioned denoiser D(y + n; sigma) = c_skip (y + n) + c_out F(c_in (y + n), ln sigma / 4);
loss = (sigma^2 + 1) / sigma^2 x MSE(D, y). Sampling: deterministic Heun ODE
(--sample_steps, 2 x steps - 1 network evaluations) from noise fixed by a seed,
on the EMA weights. With the noise fixed, the sample is a smooth function of t,
so dKS/dt is one backward pass through the sampler (checkpointed per step).

No Sobolev term: the model is trained on stress values only.

Validation every epoch on the first --val_max_designs designs of the split's
validation set that are in --val_full (the CNN runs' set): single loads (KS rel,
von Mises rel L2, dKS/dt cosine / wrong-way mass / sign against the exact label
and the constant-direction control on the first --val_grad_designs designs),
load combinations (equal weights + Dirichlet draws, superposed from the
per-row samples), and the sample spread over --val_samples noise seeds.

LR: AdamW, linear warmup, then x0.99 per epoch and x0.5 when the epoch's
training loss stops improving. Resumes from <run_dir>/last.pt.

    python -m training.train_diffusion --run_dir training/runs/s42_diff
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from training.dsig_data import DsigStatic, DesignDataset, available_designs, design_path, von_mises
from training.train_dsig import Batcher, combo_weights, compute_stats, control_directions, grad_metrics
from utils.diffusion_unet import DiffusionUNet
from utils.structured_grid import grid_index

SIGMA_DATA, P_MEAN, P_STD = 1.0, -1.2, 1.2
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0


class StressDataset(torch.utils.data.Dataset):
    """Item = one design: t (K,), load_w (C,N), S (C,N,6) MPa (only these are read)."""

    def __init__(self, static, root, ids):
        self.static, self.root, self.ids = static, root, list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with np.load(design_path(self.root, self.ids[i])) as z:
            t, coords, S = z["t"], z["coords"].astype(np.float64), z["S"]
        lw = np.stack([self.static.load_weights(coords, r) for r in self.static.rows])
        return dict(t=torch.as_tensor(t, dtype=torch.float32), load_w=torch.as_tensor(lw, dtype=torch.float32),
                    S=torch.as_tensor(S, dtype=torch.float32))


def case_stream(loader, C, B, pool_size, rng):
    """Endless batches of B (design, row) cases from B different designs of a pool of
    pool_size; every case once per pass. Yields t (B,K), load_w (B,N), S (B,N,6)."""
    while True:
        it, pool = iter(loader), []

        def refill():
            while len(pool) < max(pool_size, B):
                d = next(it, None)
                if d is None:
                    return
                left = list(range(C))
                rng.shuffle(left)
                pool.append([d, left])
        refill()
        while len(pool) >= B:
            cases = [(pool[k][0], pool[k][1].pop()) for k in rng.sample(range(len(pool)), B)]
            pool[:] = [e for e in pool if e[1]]
            refill()
            yield (torch.stack([d["t"] for d, c in cases]), torch.stack([d["load_w"][c] for d, c in cases]),
                   torch.stack([d["S"][c] for d, c in cases]))


def cond_features(bt, t, load_w):
    """(B,N,6) per-node condition, as Batcher.forward_grid builds the grid CNN's input."""
    st, B, N = bt.st, t.size(0), bt.s.N
    tn = (t[:, bt.perm] - st["t_mean"]) / st["t_std"]
    force = load_w * (float(bt.s.cfg["load_N"]) / 1e6)
    t_node = tn @ bt.grid().T
    return torch.cat([bt.ref.expand(B, N, 3), bt.anch.expand(B, N, 1), force[..., None], t_node[..., None]], dim=2)


def denoise(model, y, sigma, cond):
    """EDM-preconditioned denoiser; y (B,N,6), sigma (B,)."""
    s = sigma[:, None, None]
    c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
    c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
    F_ = model(torch.cat([cond, c_in * y], dim=2), sigma.log() / 4)
    return c_skip * y + c_out * F_.float()


def sample(model, cond, noise, steps, grad=False):
    """Deterministic Heun sampler (EDM Algorithm 1). grad: keep the graph to cond,
    recomputing each denoiser call in the backward pass (memory ~ one call)."""
    i = torch.arange(steps, dtype=torch.float64)
    ts = (SIGMA_MAX ** (1 / RHO) + i / (steps - 1) * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    ts = torch.cat([ts, torch.zeros(1, dtype=torch.float64)]).tolist()
    B = cond.size(0)

    def D(x, s):
        sig = torch.full((B,), s, device=x.device)
        if grad:
            return checkpoint(denoise, model, x, sig, cond, use_reentrant=False)
        return denoise(model, x, sig, cond)
    x = noise * ts[0]
    for a, b in zip(ts[:-1], ts[1:]):
        d = (x - D(x, a)) / a
        xn = x + (b - a) * d
        if b > 0:
            xn = x + (b - a) * 0.5 * (d + (xn - D(xn, b)) / b)
        x = xn
    return x


def validate(ema, loader, bt, args, dev, ctrl):
    ema.eval()
    st, rho, C = bt.st, args.ks_rho_mpa, len(bt.s.rows)
    single = {k: [] for k in ("ks_rel", "vm_rel", "ks_spread", "ks_rel_mean")}
    grads = {k: [] for k in ("cos", "mass", "sign", "ctrl_cos", "ctrl_mass", "ctrl_sign")}
    combo = {"ks_rel": [], "vm_rel": []}
    for nd, d in enumerate(loader):
        t0, lw = d["t"].to(dev), d["load_w"].to(dev)
        S_t, ks_t = d["S"].to(dev), d["ks"].to(dev)
        ks_s = []
        for s in range(args.val_samples):
            gen = torch.Generator(device=dev).manual_seed(int(d["id"]) * 1000 + s)
            noise = torch.randn(C, bt.s.N, 6, device=dev, generator=gen)
            with_grad = s == 0 and nd < args.val_grad_designs
            t = t0.expand(C, -1).clone().requires_grad_(with_grad)
            with torch.set_grad_enabled(with_grad):
                y = sample(ema, cond_features(bt, t, lw), noise, args.sample_steps, grad=with_grad)
                S_p = y * st["s_std"] + st["s_mean"]
                ks_p = bt.ks(S_p, rho)
            if with_grad:
                g, = torch.autograd.grad(ks_p.sum(), t)
                for k, v in zip(("cos", "mass", "sign"), grad_metrics(g, d["dks"].to(dev))):
                    grads[k] += v.tolist()
                for k, v in zip(("ctrl_cos", "ctrl_mass", "ctrl_sign"), grad_metrics(ctrl.to(dev), d["dks"].to(dev))):
                    grads[k] += v.tolist()
            S_p, ks_p = S_p.detach(), ks_p.detach()
            ks_s.append(ks_p)
            if s == 0:
                vp, vt = von_mises(S_p), von_mises(S_t)
                single["ks_rel"] += ((ks_p - ks_t).abs() / ks_t).tolist()
                single["vm_rel"] += ((vp - vt).norm(dim=1) / vt.norm(dim=1)).tolist()
                W = combo_weights(args.val_combos, C, int(d["id"])).to(dev)
                Sc_p, Sc_t = torch.einsum("wc,cnk->wnk", W, S_p), torch.einsum("wc,cnk->wnk", W, S_t)
                kc_p, kc_t = bt.ks(Sc_p, rho), bt.ks(Sc_t, rho)
                combo["ks_rel"] += ((kc_p - kc_t).abs() / kc_t).tolist()
                vcp, vct = von_mises(Sc_p), von_mises(Sc_t)
                combo["vm_rel"] += ((vcp - vct).norm(dim=1) / vct.norm(dim=1)).tolist()
        K = torch.stack(ks_s)
        if len(ks_s) > 1:
            single["ks_spread"] += (K.std(0) / ks_t).tolist()
        single["ks_rel_mean"] += ((K.mean(0) - ks_t).abs() / ks_t).tolist()
    ema.train()
    out = {}
    for part, a in (("single", single), ("combo", combo)):
        for k, v in a.items():
            if v:
                out[f"{part}/{k}_median"] = float(np.median(v))
                out[f"{part}/{k}_p90"] = float(np.percentile(v, 90))
        out[f"{part}/n"] = len(a["ks_rel"])
    for k, v in grads.items():
        if v:
            out[f"grad/{k}" + ("_median" if k.endswith("cos") else "")] = float(np.median(v) if k.endswith("cos") else np.mean(v))
    out["grad/n"] = len(grads["cos"])
    return out


def fmt_val(v):
    g = lambda k: v.get(k, float("nan"))
    return (f"  single n={v['single/n']}: KS rel {g('single/ks_rel_median'):.4f} (p90 {g('single/ks_rel_p90'):.4f}) "
            f"vm rel {g('single/vm_rel_median'):.4f} (p90 {g('single/vm_rel_p90'):.4f}) | "
            f"KS spread over seeds {g('single/ks_spread_median'):.4f} (p90 {g('single/ks_spread_p90'):.4f}), "
            f"KS rel of the seed mean {g('single/ks_rel_mean_median'):.4f} (p90 {g('single/ks_rel_mean_p90'):.4f})\n"
            f"  combo  n={v['combo/n']}: KS rel {g('combo/ks_rel_median'):.4f} (p90 {g('combo/ks_rel_p90'):.4f}) "
            f"vm rel {g('combo/vm_rel_median'):.4f}\n"
            f"  dKS/dt n={v['grad/n']} single loads: control cos {g('grad/ctrl_cos_median'):+.3f} wrong-mass {g('grad/ctrl_mass'):.1%} "
            f"sign {g('grad/ctrl_sign'):.1%} | model cos {g('grad/cos_median'):+.3f} wrong-mass {g('grad/mass'):.1%} "
            f"sign {g('grad/sign'):.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="data/cross4_11x11/cross4_seed42/compact")
    p.add_argument("--val_full", default="data/cross4_11x11/cross4_seed42/val_full")
    p.add_argument("--split", default="", help="split json (default <data>/split.json)")
    p.add_argument("--stats", default="", help="stats.pt of a train_dsig run to share its normalization")
    p.add_argument("--run_dir", default="training/runs/s42_diff")
    p.add_argument("--ks_rho_mpa", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--epoch_steps", type=int, default=3000)
    p.add_argument("--graphs_per_step", type=int, default=8)
    p.add_argument("--mix_pool", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--grid_dims", default="64,128,192,192,192")
    p.add_argument("--grid_blocks", type=int, default=2)
    p.add_argument("--sample_steps", type=int, default=18, help="Heun steps (2n-1 network evaluations)")
    p.add_argument("--val_max_designs", type=int, default=60)
    p.add_argument("--val_samples", type=int, default=2, help="noise seeds per validation design (spread)")
    p.add_argument("--val_grad_designs", type=int, default=12, help="designs with dKS/dt through the sampler")
    p.add_argument("--val_combos", type=int, default=4)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    args = p.parse_args()

    torch.set_default_dtype(torch.float32)              # core.fem_adjoint (imported via train_dsig) sets float64
    os.makedirs(args.run_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    split = json.load(open(args.split or os.path.join(args.data, "split.json")))
    json.dump(split, open(os.path.join(args.run_dir, "split.json"), "w"))
    train_ids = split["train"]
    have = set(available_designs(args.val_full))
    assert not have & set(train_ids), "validation designs in the training split"
    val_ids = [i for i in split["val"] if i in have][:args.val_max_designs]
    print(f"[data] {len(train_ids)} train / {len(split['val'])} val; validating on {len(val_ids)} from {args.val_full}",
          flush=True)

    static = DsigStatic(args.data)
    stats_path = os.path.join(args.run_dir, "stats.pt")
    if not os.path.exists(stats_path):
        st = torch.load(args.stats, weights_only=False) if args.stats else compute_stats(static, train_ids, rng)
        if "ctrl" not in st:
            st["ctrl"] = control_directions(static, train_ids)
        torch.save(st, stats_path)
    st = torch.load(stats_path, weights_only=False)
    ctrl = st.pop("ctrl")
    st = {k: v.to(dev) for k, v in st.items()}
    bt = Batcher(static, st, dev)

    index, shape = grid_index(static.elements, static.ref_coords)
    model_kwargs = dict(node_in_dim=12, num_nodes=static.N, grid_shape=shape,
                        dims=tuple(int(d) for d in args.grid_dims.split(",")), blocks=args.grid_blocks, node_out_dim=6)
    model = DiffusionUNet(**model_kwargs).to(dev)
    model.set_grid(index)
    ema = copy.deepcopy(model).requires_grad_(False)
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters; grid {shape}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ck_path = os.path.join(args.run_dir, "last.pt")
    start_epoch, step, best, prev_epoch_loss, lr_scale = 0, 0, float("inf"), float("inf"), 1.0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start_epoch, step, best = ck["epoch"], ck["step"], ck["best"]
        prev_epoch_loss, lr_scale = ck["prev_epoch_loss"], ck["lr_scale"]
        print(f"[resume] Resuming from checkpoint: epoch {start_epoch}, step {step}", flush=True)
    json.dump(vars(args), open(os.path.join(args.run_dir, "args.json"), "w"), indent=1)

    def save(path, epoch, full=True, extra=None):
        torch.save({**({"model": model.state_dict(), "opt": opt.state_dict()} if full else {}), "ema": ema.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "prev_epoch_loss": prev_epoch_loss, "lr_scale": lr_scale,
                    "args": vars(args), "model_kwargs": model_kwargs, "stats": {k: v.cpu() for k, v in st.items()},
                    "ctrl": ctrl, "ref_coords": static.ref_coords, **(extra or {})}, path + ".tmp")
        os.replace(path + ".tmp", path)

    mk_loader = lambda ds, shuffle, workers: torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=shuffle, num_workers=workers, collate_fn=lambda x: x[0],
        persistent_workers=True, prefetch_factor=2)
    train_loader = mk_loader(StressDataset(static, args.data, train_ids), True, args.workers)
    vs = copy.copy(static)
    vs.root = args.val_full
    val_loader = mk_loader(DesignDataset(vs, val_ids, with_ds=False), False, 3)
    stream = case_stream(train_loader, len(static.rows), args.graphs_per_step, args.mix_pool, rng)
    log = open(os.path.join(args.run_dir, "log.jsonl"), "a")

    def run_val(epoch):
        t_v = time.time()
        v = validate(ema, val_loader, bt, args, dev, ctrl)
        print(f"[val] epoch {epoch} step {step} ({time.time() - t_v:.0f} s, EMA weights, {args.sample_steps} Heun steps):\n"
              + fmt_val(v), flush=True)
        log.write(json.dumps({"step": step, "epoch": epoch, "val": v}) + "\n"); log.flush()
        return v

    model.train()
    for epoch in range(start_epoch, args.epochs):
        t_ep, ep_loss, t_log = time.time(), 0.0, time.time()
        run = {"loss": 0.0, "lo": 0.0, "nlo": 0, "hi": 0.0, "nhi": 0, "gnorm": 0.0, "n": 0}
        for _ in range(args.epoch_steps):
            t_b, lw_b, S_b = next(stream)
            lr = args.lr * lr_scale * min(1.0, (step + 1) / args.warmup_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            t, lw = t_b.to(dev, non_blocking=True), lw_b.to(dev, non_blocking=True)
            y = (S_b.to(dev, non_blocking=True) - st["s_mean"]) / st["s_std"]
            B = y.size(0)
            sigma = (torch.randn(B, device=dev) * P_STD + P_MEAN).exp()
            Dy = denoise(model, y + torch.randn_like(y) * sigma[:, None, None], sigma, cond_features(bt, t, lw))
            w = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
            per = w * ((Dy - y) ** 2).flatten(1).mean(1)
            loss = per.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            step += 1
            with torch.no_grad():
                dec = min(args.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - dec)
            lv = float(loss)
            ep_loss += lv
            lo = sigma < 0.1                        # the fine-detail end, where the sample's last steps act
            run["loss"] += lv; run["gnorm"] += gnorm; run["n"] += 1
            run["lo"] += float(per[lo].sum()); run["nlo"] += int(lo.sum())
            run["hi"] += float(per[~lo].sum()); run["nhi"] += int((~lo).sum())
            if step % 100 == 0:
                n, dt = run["n"], time.time() - t_log
                rec = {"step": step, "epoch": epoch, "loss": run["loss"] / n, "loss_sigma_lt_0.1": run["lo"] / max(run["nlo"], 1),
                       "loss_sigma_ge_0.1": run["hi"] / max(run["nhi"], 1), "gnorm": run["gnorm"] / n, "lr": lr}
                print(f"[train] epoch {epoch} step {step} loss {rec['loss']:.4f} (sigma<0.1 {rec['loss_sigma_lt_0.1']:.4f}, "
                      f">=0.1 {rec['loss_sigma_ge_0.1']:.4f}) lr {lr:.2e} grad {rec['gnorm']:.2f} {n / dt:.2f} steps/s "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                t_log, run = time.time(), {k: 0 for k in run}
            if args.max_steps and step >= args.max_steps:
                run_val(epoch)
                print(f"[smoke] stopping at step {step}; peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                return
        ep_loss /= args.epoch_steps
        if ep_loss > prev_epoch_loss * 0.995:
            lr_scale *= 0.5
            print(f"[lr] epoch loss {ep_loss:.4f} did not improve on {prev_epoch_loss:.4f}: lr x0.5", flush=True)
        lr_scale *= 0.99
        prev_epoch_loss = min(prev_epoch_loss, ep_loss)
        print(f"[epoch] {epoch} done: loss {ep_loss:.4f}, {(time.time() - t_ep) / 60:.1f} min", flush=True)
        v = run_val(epoch)
        save(os.path.join(args.run_dir, f"epoch_{epoch:03d}.pt"), epoch + 1, full=False, extra={"val": v})
        if v["single/ks_rel_median"] < best:
            best = v["single/ks_rel_median"]
            save(os.path.join(args.run_dir, "best.pt"), epoch + 1, full=False, extra={"val": v})
        save(ck_path, epoch + 1)


if __name__ == "__main__":
    main()
