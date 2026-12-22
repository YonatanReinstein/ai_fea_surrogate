"""Data access for the cross4 stress-sensitivity dataset
(datasets/build_cross4_dsig_dataset.py): per design, the nodal stress tensor S
of each of the 11 free-end tile loads and its exact derivative dS/dt with
respect to every tile thickness.

The model is a function of the tile thicknesses t only, so that autograd
d(model)/dt is the same total derivative the labels hold (node motion
included). Per-design node coordinates are therefore NOT an input -- they
depend on t and would hide a gradient path. Inputs per node:
    reference coords (3; the mean over designs, fixed), load weight (1; this
    node's share of the total force, from the design's own coordinates --
    the labels hold nodal forces fixed through the derivative, so it is a
    constant input), anchored (1), thickness of the node's tile (1)    -> 6
per tile (tile_x): thickness, is-loaded-tile                          -> 2
per edge: dx, dy, dz, length of the reference coords                  -> 4
Thickness features are rebuilt from a differentiable t inside the trainer
(thickness_features); the arrays here carry everything else.

t, dS's tile axis and dks are in dims-key order (d1..dK); tile_x, tile_idx
and elem_tile in IRIT order (core.tile_sensitivity.dims_key_order_permutation).
"""
import json
import os

import numpy as np
import torch

from core.tile_sensitivity import dims_key_order_permutation

# the 12 edges of an 8-node hex, as local node-index pairs
HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))


def von_mises(S):
    """von Mises from Voigt (..., 6) stress (sxx, syy, szz, sxy, sxz, syz)."""
    sxx, syy, szz, sxy, sxz, syz = (S[..., i] for i in range(6))
    return torch.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                      + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2) + 1e-12)


def load_vf(static, i):
    """{vf_v (n,N,3), vf_e0 (n,K,6)} of design i (datasets/build_virtual_fields), or {}."""
    if not getattr(static, "vf_root", None):
        return {}
    with np.load(os.path.join(static.vf_root, f"{i:05d}.npz")) as z:
        return {"vf_v": torch.as_tensor(z["v"]), "vf_e0": torch.as_tensor(z["e0"])}


class DsigStatic:
    """Design-independent arrays, built once from mesh.npz + config.json."""

    def __init__(self, root, NX=11, NY=11, length=11.0, height=11.0, ref_designs=None):
        m = np.load(os.path.join(root, "mesh.npz"))
        self.root = root
        self.cfg = json.load(open(os.path.join(root, "config.json")))
        self.elements = m["elements"].astype(np.int64)
        self.elem_tile = m["elem_tile"].astype(np.int64)             # IRIT index ix + NX*iy
        self.anchored = m["anchored"].astype(bool)
        self.pad = m["pad"].astype(bool)                             # left out of KS
        self.rows = [int(r) for r in m["load_rows"]]
        self.N = len(m["node_ids"])
        self.NX, self.NY, self.K = NX, NY, NX * NY
        self.tz, self.ty, self.length = length / NX, height / NY, length
        self.perm = np.array(dims_key_order_permutation(NX, NY, 1))  # t_irit = t[perm]
        e = np.concatenate([self.elements[:, [a, b]] for a, b in HEX_EDGES], axis=0)
        e = np.unique(np.sort(e, axis=1), axis=0)
        self.edge_index = torch.as_tensor(np.concatenate([e, e[:, ::-1]], axis=0).T.copy())
        tile = np.full(self.N, 1 << 30, dtype=np.int64)
        np.minimum.at(tile, self.elements.reshape(-1), np.repeat(self.elem_tile, 8))
        self.node_tile = tile
        # loaded tile of each row and its nodes. Mesh._apply_node_load takes
        # every node of the elements whose centroid is in the load box; the
        # box is exactly that tile, so with fixed topology the set is fixed.
        self.load_tile = {r: (NX - 1) + NX * r for r in self.rows}
        self.load_nodes = {r: np.unique(self.elements[self.elem_tile == t].reshape(-1))
                           for r, t in self.load_tile.items()}
        self.ref_coords = self._ref_coords(ref_designs)
        src, dst = self.edge_index
        d = torch.as_tensor(self.ref_coords[dst] - self.ref_coords[src], dtype=torch.float32)
        self.edge_attr = torch.cat([d, d.norm(dim=1, keepdim=True)], dim=1)

    def _ref_coords(self, ids):
        path = os.path.join(self.root, "ref_coords.npy")
        if os.path.exists(path):
            return np.load(path)
        ids = ids if ids is not None else available_designs(self.root)[:50]
        c = np.mean([np.load(design_path(self.root, i))["coords"].astype(np.float64) for i in ids], axis=0)
        np.save(path + ".tmp.npy", c)
        os.replace(path + ".tmp.npy", path)
        return c

    def load_weights(self, coords, row):
        """(N,) share of the total force at each node for this row's load --
        Mesh._apply_node_load's pyramid rule, on the design's coordinates."""
        ids = self.load_nodes[row]
        c = np.array([0.5 * (2 * row + 1) * self.ty, self.length - 0.5 * self.tz])
        half = np.array([0.5 * self.ty, 0.5 * self.tz])
        d = coords[ids][:, 1:3] - c
        w = np.clip(1.0 - np.max(np.abs(d) / half, axis=1), 0.0, None)
        out = np.zeros(self.N)
        out[ids] = w / w.sum()
        return out


def design_path(root, i):
    return os.path.join(root, "designs", f"{i:05d}.npz")


def available_designs(root):
    return sorted(int(f[:5]) for f in os.listdir(os.path.join(root, "designs"))
                  if f.endswith(".npz") and f[:5].isdigit())


def design_ks(root, ids):
    """(designs, rows) KS in MPa, reading only the small arrays."""
    return np.array([np.load(design_path(root, i))["ks"] for i in ids])


class DesignDataset(torch.utils.data.Dataset):
    """Item = one design, every load row (dict of tensors):
        t (K,) dims order; load_w (C,N); S (C,N,6) MPa; dS (C,K,N,6) float16;
        ks (C,), dks (C,K) dims order; id.
    with_u (a --save_u dataset) also: coords (N,3), U (C,N,3) mm, F (C,N,3) N,
        Dt_node (nnz,), Dt_tile (nnz,), Dt_v (nnz,3) -- the sparse dX/dt.
    Only the arrays used are read (the npz members are separate)."""

    def __init__(self, static, design_ids, with_ds=True, with_u=False):
        self.static, self.ids, self.with_ds, self.with_u = static, list(design_ids), with_ds, with_u

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        keys = ["t", "coords", "S", "ks", "dks"] + (["dS"] if self.with_ds else []) \
            + (["U", "F", "Dt_node", "Dt_tile", "Dt_v"] if self.with_u else [])
        u_root = getattr(self.static, "u_root", None)
        main_keys = [k for k in keys if not (u_root and k in ("U", "F", "Dt_node", "Dt_tile", "Dt_v"))]
        with np.load(design_path(self.static.root, self.ids[i])) as z:
            z = {k: z[k] for k in main_keys if k in z.files or k not in ("Dt_node", "Dt_tile", "Dt_v")}
        if u_root and self.with_u:                  # displacement add-on (builder --u_only), same design ids
            with np.load(design_path(u_root, self.ids[i])) as zu:
                z.update({k: zu[k] for k in ("U", "F", "Dt_node", "Dt_tile", "Dt_v") if k in zu.files})
        for k, shape, dt in (("Dt_node", (0,), np.int32), ("Dt_tile", (0,), np.int16), ("Dt_v", (0, 3), np.float32)):
            if self.with_u and k not in z:          # dX/dt: only --predict_u uses it
                z[k] = np.zeros(shape, dt)
        coords = z["coords"].astype(np.float64)
        out = dict(id=self.ids[i], t=torch.as_tensor(z["t"], dtype=torch.float32),
                   load_w=torch.as_tensor(np.stack([self.static.load_weights(coords, r) for r in self.static.rows]),
                                          dtype=torch.float32),
                   S=torch.as_tensor(z["S"]), ks=torch.as_tensor(z["ks"]), dks=torch.as_tensor(z["dks"]))
        if self.with_ds:
            out["dS"] = torch.as_tensor(z["dS"])
        if self.with_u:
            out.update(coords=torch.as_tensor(z["coords"]), U=torch.as_tensor(z["U"]), F=torch.as_tensor(z["F"]),
                       Dt_node=torch.as_tensor(z["Dt_node"]).long(), Dt_tile=torch.as_tensor(z["Dt_tile"]).long(),
                       Dt_v=torch.as_tensor(z["Dt_v"]))
            out.update(load_vf(self.static, self.ids[i]))
        return out


class UnlabeledDataset(torch.utils.data.Dataset):
    """--mesh_only designs (no solve): t (K,), coords (N,3), F (C,N,3), load_w (C,N)."""

    def __init__(self, static, root):
        self.static, self.root = static, root
        self.ids = available_designs(root)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with np.load(design_path(self.root, self.ids[i])) as z:
            z = {k: z[k] for k in ("t", "coords", "F")}
        coords = z["coords"].astype(np.float64)
        return dict(id=self.ids[i], t=torch.as_tensor(z["t"], dtype=torch.float32),
                    coords=torch.as_tensor(z["coords"]), F=torch.as_tensor(z["F"]),
                    load_w=torch.as_tensor(np.stack([self.static.load_weights(coords, r) for r in self.static.rows]),
                                           dtype=torch.float32))


# Voigt order (sxx, syy, szz, sxy, sxz, syz). Reflecting y flips the two shear
# components that carry one y index -- and it also turns the -y load into a +y
# load, while every dataset case is loaded in -y; by linearity that is one more
# overall sign. Net: normal and xz components flip, xy and yz keep their sign.
# (Checked on the uniform design: mirrored row r == row NY-1-r to round-off.)
MIRROR_SIGN = torch.tensor([-1.0, -1.0, -1.0, 1.0, -1.0, 1.0])


def mirror_maps(static):
    """The cross4 y-mirror (tile row iy -> NY-1-iy, load row r -> NY-1-r) as index
    maps: tmir (K,) in dims order, t'[k] = t[tmir[k]]; nmir (N,), node j of a design
    sits where node nmir[j] of its mirror image does. nmir comes from the mesh of
    the uniform design (exact_uniform_*.npz next to the dataset), which is exactly
    mirror-symmetric (match distance ~1e-15); the averaged reference mesh is not,
    and matching on it gets 32 nodes wrong."""
    import glob
    from scipy.spatial import cKDTree
    NX, NY = static.NX, static.NY
    ix, iy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    tmir = (ix * NY + (NY - 1 - iy)).reshape(-1)
    path = sorted(glob.glob(os.path.join(static.root, "exact_uniform_*.npz")))
    assert path, "mirror_maps needs a uniform design's mesh: recover analysis/probe_dsig_uniform.py from git history (fed57d9) and run it once"
    X = np.load(path[0])["coords"]
    d, nmir = cKDTree(X).query(X * np.array([1.0, -1.0, 1.0]) + np.array([0.0, NY * static.ty, 0.0]))
    assert d.max() < 1e-6 and len(np.unique(nmir)) == static.N, "uniform mesh is not mirror-symmetric"
    return torch.as_tensor(tmir), torch.as_tensor(nmir)


def mirror_case(t, load_w, S, dS, row, tmir, nmir, NY):
    """One training case (t (K,), load_w (N,), S (N,6), dS (K,N,6)) -> its mirror
    image: the exact solution of the mirrored design under the mirrored load."""
    S2, dS2, lw2 = torch.empty_like(S), torch.empty_like(dS), torch.empty_like(load_w)
    S2[nmir] = S * MIRROR_SIGN.to(S.dtype)
    lw2[nmir] = load_w
    dS2[:, nmir] = dS[tmir] * MIRROR_SIGN.to(dS.dtype)       # tile k of the mirror = tile tmir[k] here
    return t[tmir], lw2, S2, dS2, NY - 1 - row


class CompactDataset(torch.utils.data.Dataset):
    """Training copies written by the builder's --compact_dir: like a DesignDataset item with
    with_u, but dS is replaced by dSv (C,m,N,6) = its products with the m directions V (m,K)."""

    def __init__(self, static, root, ks_max=float("inf"), ids=None):
        self.static, self.root = static, root
        self.ids = list(ids) if ids is not None else [i for i, k in zip(available_designs(root), design_ks(root, available_designs(root)))
                    if k.max() <= ks_max]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with np.load(design_path(self.root, self.ids[i])) as z:
            z = {k: z[k] for k in ("t", "coords", "S", "U", "F", "V", "dSv", "Dt_node", "Dt_tile", "Dt_v")}
        c = z["coords"].astype(np.float64)
        out = {k: torch.as_tensor(v) for k, v in z.items()}
        out.update(id=self.ids[i], t=out["t"].float(), Dt_node=out["Dt_node"].long(), Dt_tile=out["Dt_tile"].long(),
                   load_w=torch.as_tensor(np.stack([self.static.load_weights(c, r) for r in self.static.rows]),
                                          dtype=torch.float32))
        out.update(load_vf(self.static, self.ids[i]))
        return out
