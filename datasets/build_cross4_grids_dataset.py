"""Varied-grid dsig dataset: cross4_11x11's part with a different NX x NY tile grid per
design (datasets/cross4_grids.py). Labels as in build_cross4_dsig_dataset (every free-end
tile loaded in turn, S, exact dS/dt, KS, dKS/dt); C = NY and K = NX NY differ per design,
so every file carries its own mesh.

    python -m datasets.build_cross4_grids_dataset --root DIR --init        # config + design list, once
    python -m datasets.build_cross4_grids_dataset --root DIR --mem_gb 10   # a worker (shared claim queue)

DIR/designs.json   [{NX, NY, kind, t: [d1..dK]}]          DIR/config.json
DIR/full/NNNNN.npz     NX, NY, t (K,), coords (N,3), S (C,N,6) MPa, dS (C,K,N,6) float16,
                       ks (C,), dks (C,K), max_vm (C,), U (C,N,3) mm, F (C,N,3) N,
                       Dt_node / Dt_tile / Dt_v (sparse dX/dt), and the mesh: node_ids, elements,
                       elem_tile (ix + NX iy), anchored, pad, load_rows
DIR/compact/NNNNN.npz  the same with dS replaced by dSv (C,16,N,6), its products with 16 random
                       directions V (16,K) seeded by (seed, design index)
K follows the dims keys d1..dK (ix outermost): key index = ix NY + iy, not elem_tile's order.
DIR/status/NNNNN.*     .claim (being built), .skip (KS > ks_skip or float16 overflow), .done
                       (jobs/archive_grids.sh then moves the full file to /mnt/public), .errJ (failed attempt J)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from datasets.build_cross4_dsig_dataset import (REQUIRED_ENV, U_SCALE, TooStressed, compact_view,
                                                dir_size_gb, solve_design, tile_motion)
from datasets.cross4_grids import MESH_RES, grid_bc, sample_grids

MAX_ERR = 3


def mem_need_gb(NX, NY):
    """Peak memory of one design (measured: see jobs/build_cross4_grids.slurm)."""
    return 1.5 + 4.5 * (NY * NX * NY) * (120 * NX * NY) * 6 * 8 / 1e9


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6


def save(path, **arrays):
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def init(root, n, seed, grid, ks_skip, F):
    for d in ("full", "compact", "status"):
        os.makedirs(f"{root}/{d}", exist_ok=True)
    if os.path.exists(f"{root}/designs.json"):
        sys.exit(f"{root}/designs.json exists: not overwriting")
    D = [dict(NX=a, NY=b, kind=k, t=list(d.values())) for a, b, d, k in sample_grids(n, seed, grid)]
    txt = json.dumps(D)
    cfg = dict(geometry="cross4_11x11 outline (11 x 11 x 1), NX x NY tiles", num_designs=n, seed=seed,
               grid_range=grid, ks_skip=ks_skip, load_N=F, load_dir=[0, -1, 0], load_rows="every free-end tile, 0..NY-1",
               mesh_resolution=MESH_RES, t_unit="fraction of the tile", ks_rho_per_mpa=0.25,
               ks_nodes="all but the anchored pad (0.1 tile long)", dS_unit="MPa per unit t", U_unit="mm",
               compact_dirs=16, designs_sha256=hashlib.sha256(txt.encode()).hexdigest(),
               env={k: v for k, v in os.environ.items() if k.startswith(("FEA_", "CROSS4_"))})
    json.dump(cfg, open(f"{root}/config.json", "w"), indent=1)
    open(f"{root}/designs.json", "w").write(txt)
    print(f"{n} designs written to {root}/designs.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--init", action="store_true")
    p.add_argument("--num_designs", type=int, default=6000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grid", type=int, nargs=2, default=(7, 15))
    p.add_argument("--ks_skip", type=float, default=800.0)
    p.add_argument("--mem_gb", type=float, default=1e9, help="take only designs whose peak memory fits")
    p.add_argument("--keep_free_gb", type=float, default=100.0,
                   help="wait while starting a design would leave the node with less free memory than this "
                        "(darwin's Slurm does not enforce --mem)")
    p.add_argument("--throttle_gb", type=float, default=90.0, help="wait while full/ holds more (the archiver drains it)")
    p.add_argument("--stale_min", type=float, default=120.0)
    p.add_argument("--ids", type=int, nargs="*")
    a = p.parse_args()
    for k, v in REQUIRED_ENV.items():
        if os.environ.get(k) != v:
            sys.exit(f"set {k}={v}")
    F = float(os.environ.get("FEA_LOAD_N") or 5e7)
    root = a.root
    if a.init:
        return init(root, a.num_designs, a.seed, tuple(a.grid), a.ks_skip, F)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 1))
    cfg = json.load(open(f"{root}/config.json"))
    D = json.load(open(f"{root}/designs.json"))
    st = f"{root}/status"
    mine = [i for i in (a.ids if a.ids else range(len(D))) if mem_need_gb(D[i]["NX"], D[i]["NY"]) <= a.mem_gb]
    # largest first (the end of the queue is short designs), jittered so that workers do not race for the same ones
    rng = np.random.default_rng()
    mine.sort(key=lambda i: -mem_need_gb(D[i]["NX"], D[i]["NY"]) * rng.uniform(0.7, 1.0))
    tag, t_start, ndone, infra = f"{os.uname().nodename}:{os.getpid()}", time.time(), 0, 0

    def closed(i, names):
        return any(f"{i:05d}.{e}" in names for e in ("done", "skip", f"err{MAX_ERR - 1}"))

    def finished(i):
        return any(os.path.exists(f"{st}/{i:05d}.{e}") for e in ("done", "skip"))

    def claim(i):
        cp = f"{st}/{i:05d}.claim"
        try:
            if time.time() - os.path.getmtime(cp) > a.stale_min * 60:
                os.remove(cp)
        except OSError:
            pass
        try:
            fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, tag.encode())
        os.close(fd)
        return True

    def mark(i, ext, msg=""):
        open(f"{st}/{i:05d}.{ext}", "w").write(msg[:2000])

    while True:
        names = set(os.listdir(st))
        todo = [i for i in mine if not closed(i, names)]
        if not todo:
            break
        progress = False
        for i in todo:
            if f"{i:05d}.claim" in names and time.time() - t_start < a.stale_min * 60:
                continue
            while mem_available_gb() - mem_need_gb(D[i]["NX"], D[i]["NY"]) < a.keep_free_gb:
                time.sleep(rng.uniform(20, 60))
            if finished(i) or not claim(i):
                continue
            if finished(i):                                               # done between the check and the claim
                os.remove(f"{st}/{i:05d}.claim")
                continue
            while a.throttle_gb and dir_size_gb(f"{root}/full") > a.throttle_gb:
                time.sleep(60)
                os.utime(f"{st}/{i:05d}.claim")
            progress = True
            d = D[i]
            NX, NY, t = d["NX"], d["NY"], np.array(d["t"])
            keys = [f"d{k + 1}" for k in range(NX * NY)]
            ts = time.time()
            try:
                s, mesh = solve_design(dict(zip(keys, map(float, t))), grid_bc(NX, NY), list(range(NY)), F, 0.25,
                                       workers=1, ks_skip=cfg["ks_skip"], lean=True)
                dS = s["dS"]
                if not np.isfinite(dS).all():
                    raise ValueError("non-finite dS")
                if np.abs(dS).max() > 6e4:
                    raise TooStressed(f"|dS| {np.abs(dS).max():.3g} overflows float16")
                common = dict(NX=np.int32(NX), NY=np.int32(NY), t=t.astype(np.float32), **mesh,
                              coords=s["coords"].astype(np.float32), S=s["S"].astype(np.float32),
                              ks=s["ks"].astype(np.float32), dks=s["dks"].astype(np.float32),
                              max_vm=s["max_vm"].astype(np.float32), U=(s["_U"] * U_SCALE).astype(np.float32),
                              F=s["_F"].astype(np.float32), **tile_motion(s["_D_tile"], mesh["node_ids"], keys))
                ks = s["ks"].max()
                dS = dS.astype(np.float16)
                del s
                save(f"{root}/compact/{i:05d}.npz", **common, **compact_view(None, dS, cfg["compact_dirs"], (cfg["seed"], i)))
                save(f"{root}/full/{i:05d}.npz", **common, dS=dS)
                del dS, common
                mark(i, "done")
                ndone += 1
                infra = 0
                print(f"design {i} {NX}x{NY} {d['kind']}: {time.time() - ts:.0f} s, ks max {ks:.0f} MPa, done {ndone}", flush=True)
            except TooStressed as e:
                mark(i, "skip", str(e))
                infra = 0
                print(f"design {i} {NX}x{NY} {d['kind']}: skipped, {e} ({time.time() - ts:.0f} s)", flush=True)
            except Exception as e:                                        # node trouble or a bad mesh: others may retry
                k = sum(os.path.exists(f"{st}/{i:05d}.err{j}") for j in range(MAX_ERR))
                mark(i, f"err{k}", f"{tag}: {e!r}")
                infra += 1
                print(f"design {i} {NX}x{NY} ERROR (attempt {k}): {e!r}"[:300], flush=True)
            finally:
                try:
                    os.remove(f"{st}/{i:05d}.claim")
                except OSError:
                    pass
            if infra >= 3:
                sys.exit(f"{tag}: 3 errors in a row, stopping this worker")
        if not progress:
            time.sleep(60)
    print(f"finished: {ndone} written, {(time.time() - t_start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
