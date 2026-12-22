"""Displacement as a sum over scales (partition of unity on the structured grid).

Level l >= 1 has one coarse point every 2^l grid points (the grid CNN's own
levels). Each coarse point c carries a translation a_c (3) and a displacement
gradient G_c (3x3), and contributes
    u_l(n) = sum_c w_lc(n) [a_c + G_c (x_n - x_c)]
with trilinear hat weights w (sum to 1) and x the design's ACTUAL node
coordinates, so a rigid motion of any region is represented without spurious
strain. Level 0 is a plain per-node correction. Predicting u this way removes the
conditioning problem of a per-node displacement output: large motions live in
the coarse coefficients, whose errors are smooth, and only small corrections are
per node. The stress D B u of the sum is compatible by construction.
"""
import numpy as np
import torch
import torch.nn as nn


def hat_weights(index, shape, stride):
    """(N,8) coarse flat ids and (N,8) weights: linear hats centred at multiples of stride."""
    cs = [(d - 1) // s + 1 for d, s in zip(shape, stride)]
    lo, fr = [], []
    for a in range(3):
        q = index[:, a] / stride[a]
        i0 = np.minimum(np.floor(q).astype(np.int64), cs[a] - 1)
        f = np.where(i0 >= cs[a] - 1, 0.0, q - i0)          # past the last point: constant
        lo.append(i0); fr.append(f)
    ids, w = [], []
    for b in range(8):
        o = [(b >> 2) & 1, (b >> 1) & 1, b & 1]
        i = [np.minimum(lo[a] + o[a], cs[a] - 1) for a in range(3)]
        ids.append((i[0] * cs[1] + i[1]) * cs[2] + i[2])
        w.append(np.prod([fr[a] if o[a] else 1 - fr[a] for a in range(3)], axis=0))
    return np.stack(ids, 1), np.stack(w, 1), tuple(cs)


class MultiscaleU(nn.Module):
    """coefficients per level -> u (B,N,3), same length unit as G * X."""

    def __init__(self, index, shape, strides):
        super().__init__()
        self.L = len(strides)
        self.shapes = []
        for l, s in enumerate(strides):
            ids, w, cs = hat_weights(np.asarray(index), shape, s)
            self.shapes.append(cs)
            self.register_buffer(f"ids{l}", torch.as_tensor(ids))
            self.register_buffer(f"w{l}", torch.as_tensor(w, dtype=torch.float32))

    def basis(self, X, l):
        """ids (N,8), w (N,8), offsets x_n - x_c (B,N,8,3); x_c = weighted mean of the nodes c touches."""
        ids, w = getattr(self, f"ids{l}"), getattr(self, f"w{l}").to(X)
        n = int(np.prod(self.shapes[l]))
        f = ids.reshape(-1)
        den = torch.zeros(n).to(X).index_add(0, f, w.reshape(-1)).clamp_min(1e-12)
        num = torch.zeros(X.size(0), n, 3).to(X).index_add(1, f, (w[None, ..., None] * X[:, :, None]).reshape(X.size(0), -1, 3))
        xc = num / den[None, :, None]
        return ids, w, X[:, :, None] - xc[:, ids]

    def level(self, X, l, coef):
        """coef (B,nc,12) = a (3), G (3x3 row-major) -> u_l (B,N,3)."""
        ids, w, d = self.basis(X, l)
        c = coef[:, ids]                                                   # (B,N,8,12)
        u = c[..., :3] + torch.einsum("bnkij,bnkj->bnki", c[..., 3:].unflatten(-1, (3, 3)), d)
        return (w[None, ..., None] * u).sum(2)

    def forward(self, X, coefs):
        """sum of the levels; coefs[l] (B,nc_l,12)."""
        return sum(self.level(X, l, c) for l, c in enumerate(coefs))

    @torch.no_grad()
    def decompose(self, X, U, lam=1e-4):
        """Coarsest level first, each a ridge least-squares fit of what the coarser ones
        left. X (N,3), U (C,N,3) -> ([coef (C,nc,12)] in level order, remainder (C,N,3))."""
        C, N = U.shape[:2]
        r, out = U.clone(), [None] * self.L
        for l in reversed(range(self.L)):
            ids, w, d = self.basis(X[None], l)
            nc = int(np.prod(self.shapes[l]))
            h = d.abs().amax().clamp_min(1e-12)
            A = torch.zeros(N, nc * 4).to(X)
            A.scatter_add_(1, (ids[..., None] * 4 + torch.arange(4, device=X.device)).reshape(N, -1),
                           torch.cat([w[..., None], w[..., None] * d[0] / h], -1).reshape(N, -1))
            M = A.T @ A
            M.diagonal().add_(lam * M.diagonal().mean())
            c = torch.cholesky_solve(A.T @ r.permute(1, 0, 2).reshape(N, -1), torch.linalg.cholesky(M))
            r = r - (A @ c).reshape(N, C, 3).permute(1, 0, 2)
            c = c.reshape(nc, 4, C, 3).permute(2, 0, 1, 3)                  # (C,nc,4,3): a, then d/dx_j of u_i
            out[l] = torch.cat([c[:, :, 0], (c[:, :, 1:] / h).transpose(2, 3).flatten(2)], -1)
        return out, r
