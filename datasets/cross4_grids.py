"""cross4_11x11's part (same 11 x 11 x 1 outline, supports, material, load and mesh
resolution per tile) with a different tile grid per design: NX tiles along the length,
NY along the height, so a tile is 11/NX x 11/NY x 1. Used by the varied-grid dataset.

    grid_bc(NX, NY)          boundary conditions in the interface solve_design expects
    sample_grids(n, seed)    n designs: [(NX, NY, {d1..dK: t}, kind)]
The CAD model is cross4_11x11's own; the grid size is passed to it in fixed_dims.
"""
import json
from types import SimpleNamespace

import numpy as np

BASE = "data/cross4_11x11"
MESH_RES = (4, 4, 2)


def grid_bc(NX, NY):
    return SimpleNamespace(
        LENGTH=11.0, HEIGHT=11.0, WIDTH=1.0, TILE_LENGTH=11.0 / NX,
        tile_grid=lambda dims=None: (NX, NY, 1),
        fixed_dims=lambda: {"d1": float(NX), "d2": float(NY), "d3": 1.0},
        mesh_resolution=lambda: MESH_RES,
        anchor_condition=lambda node, tol=1e-3: abs(node.coords[2]) < tol)


def sample_grids(n, seed, grid=(7, 15), frac=(0.2, 0.4, 0.4), amp=(0.05, 0.5), amp_hc=(0.5, 2.0),
                 sigma_hc=(1.0, 4.0), t_min=0.03):
    """build_cross4_dsig_dataset.sample_mix's three families with the same parameter
    ranges, NX and NY drawn independently and uniformly from grid (inclusive).
    The uniform-in-volume anchor uses cross4_11x11's thickness -> volume curve: only
    its shape matters, and that hardly depends on the grid."""
    from scipy.stats import qmc
    from datasets.design_sampling import (_build_or_load_volume_inverse, _sample_correlated_field,
                                          _sample_two_level, volume_at)
    tm = json.load(open(f"{BASE}/CAD_model/dims.json"))["d1"]
    _, v_hi, v_inv = _build_or_load_volume_inverse(BASE, f"{BASE}/CAD_model", None, None, tm["min"], tm["max"])
    v_lo = volume_at(BASE, t_min)
    lu = lambda u, a, b: float(np.exp(np.log(a) + u * (np.log(b) - np.log(a))))
    counts = [int(round(f * n)) for f in frac[:2]]
    kinds = np.array(["field"] * counts[0] + ["field_hc"] * counts[1] + ["two_level"] * (n - sum(counts)))
    kinds = kinds[np.random.default_rng([seed, 1]).permutation(n)]
    sob = qmc.Sobol(d=6, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(max(n, 2)))))[:n]
    out = []
    for i in range(n):
        rng, u, kind = np.random.default_rng([seed, 2, i]), sob[i], str(kinds[i])
        NX, NY = (int(v) for v in rng.integers(grid[0], grid[1] + 1, 2))
        keys = [f"d{k + 1}" for k in range(NX * NY)]
        lo, hi = np.full(len(keys), t_min), np.full(len(keys), tm["max"])
        if kind == "two_level":
            d = _sample_two_level(keys, lo, hi, NX, NY, 1, rng, 1.0 + u[1] * 5.0, 0.05 + u[2] * 0.35,
                                  lo[0] + (0.25 + 0.75 * u[0]) * (hi[0] - lo[0]),
                                  None if u[5] < 0.5 else lu(u[5], 2.0, 60.0), (u[3] ** 2) * 0.45,
                                  back_texture=0.3 + 0.5 * u[4])
        else:
            a, sg = (amp, (1.0, 12.0)) if kind == "field" else (amp_hc, sigma_hc)
            d = _sample_correlated_field(keys, lo, hi, np.full(len(keys), float(v_inv(v_lo + u[0] * (v_hi - v_lo)))),
                                         NX, NY, 1, rng, amplitude_frac_up=lu(u[2], *a),
                                         amplitude_frac_down=lu(u[3], *a), sigma=sg[0] + u[1] * (sg[1] - sg[0]))
        out.append((NX, NY, {k: float(v) for k, v in d.items()}, kind))
    return out
