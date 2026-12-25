"""Data access for the cross4 stress-sensitivity dataset
(datasets/build_cross4_dsig_dataset.py): per design, the nodal stress tensor S
of each of the 11 free-end tile loads and its exact derivative dS/dt with
respect to every tile thickness.

t, dS's tile axis and dks are in dims-key order (d1..dK), elem_tile in IRIT order
(core.tile_sensitivity.dims_key_order_permutation).
"""
import json
import os

import numpy as np
import torch

from core.tile_sensitivity import dims_key_order_permutation


def von_mises(S):
    """von Mises from Voigt (..., 6) stress (sxx, syy, szz, sxy, sxz, syz)."""
    sxx, syy, szz, sxy, sxz, syz = (S[..., i] for i in range(6))
    return torch.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                      + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2) + 1e-12)


class DsigStatic:
    """Design-independent arrays, built once from mesh.npz + config.json."""

    def __init__(self, root, NX=11, NY=11, length=11.0, height=11.0):
        m = np.load(os.path.join(root, "mesh.npz"))
        self.root = root
        self.vf_root = os.path.join(root, "vf")                      # self-balanced fields, all designs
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
        # loaded tile of each row and its nodes. Mesh._apply_node_load takes
        # every node of the elements whose centroid is in the load box; the
        # box is exactly that tile, so with fixed topology the set is fixed.
        self.load_tile = {r: (NX - 1) + NX * r for r in self.rows}
        self.load_nodes = {r: np.unique(self.elements[self.elem_tile == t].reshape(-1))
                           for r, t in self.load_tile.items()}
        self.ref_coords = self._ref_coords()

    def _ref_coords(self):
        path = os.path.join(self.root, "ref_coords.npy")
        if os.path.exists(path):
            return np.load(path)
        ids = available_designs(self.root)[:50]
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


class DesignDataset(torch.utils.data.Dataset):
    """One item = one design with every load row (dict of tensors):
        id; t (K,); coords (N,3) m; load_w (C,N); S (C,N,6) MPa; U (C,N,3) mm; F (C,N,3) N;
        Dt_node (nnz,), Dt_tile (nnz,), Dt_v (nnz,3): the sparse dX/dt;
        vf_e0 (n,K,6), vf_v (n,N,3): its self-balanced stress fields (utils/virtual_fields.py);
        ks (C,), dks (C,K), dS (C,K,N,6) float16."""
    keys = ("t", "coords", "S", "U", "F", "Dt_node", "Dt_tile", "Dt_v", "ks", "dks", "dS")

    def __init__(self, static, ids):
        self.static, self.ids = static, list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with np.load(design_path(self.static.root, self.ids[i])) as z:            # only these members are read
            out = {k: torch.as_tensor(z[k]) for k in self.keys}
        with np.load(os.path.join(self.static.vf_root, f"{self.ids[i]:05d}.npz")) as z:
            out.update(vf_e0=torch.as_tensor(z["e0"]), vf_v=torch.as_tensor(z["v"]))
        X = out["coords"].numpy().astype(np.float64)
        out.update(id=self.ids[i], t=out["t"].float(), Dt_node=out["Dt_node"].long(), Dt_tile=out["Dt_tile"].long(),
                   load_w=torch.as_tensor(np.stack([self.static.load_weights(X, r) for r in self.static.rows]),
                                          dtype=torch.float32))
        return out


class CompactDataset(DesignDataset):
    """Training copies (the builder's --compact_dir): instead of dS its products dSv (C,m,N,6)
    with the m directions V (m,K)."""
    keys = ("t", "coords", "S", "U", "F", "Dt_node", "Dt_tile", "Dt_v", "V", "dSv")
