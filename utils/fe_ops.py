"""Differentiable, batched, matrix-free C3D8I operators on the fixed dsig mesh.

The same element as core/fem_adjoint.py (2x2x2 Gauss, Wilson's three
incompatible modes condensed per element, CalculiX's stress recovery), written
for many displacement fields at once and for autograd through BOTH the
displacement and the node coordinates, on any device:

    FEOps(conn, anchored, E, nu)
      .gauss_stress(X, U)     (B,M,8,6)  integration-point stress
      .nodal_stress(X, U)     (B,N,6)    nodal-averaged stress = the dsig label S
      .internal_force(X, U)   (B,N,3)    sum_e sum_p detJ B^T sigma  (= K(X) U, no K assembled)
      .residual(X, U, F)      (B,N,3)    K U - F, anchored DOFs zeroed

X (N,3) or (B,N,3) in the mesh's length unit; U (B,N,3) in the SAME unit
(the builder stores mm: pass U / 1e3 for a metre mesh); stresses come out in
E's unit (Pa for E = 2e11), forces in N.
"""
import numpy as np
import torch

_dtype = torch.get_default_dtype()
from core.fem_adjoint import _elastic, _btdb, gauss_to_node, _dN, _GP, _selector   # noqa: E402
torch.set_default_dtype(_dtype)     # core.fem_adjoint sets float64 as the default on import; undo that here


# Device-aware copies of core.fem_adjoint._geom / _bubble_B / _B (those build
# their constants on the CPU). Same formulas; check_displacement_view checks
# the result against the solver's own labels.
def _B(dNdx):
    return torch.einsum("...ia,kcia->...kc", dNdx, _selector(dNdx.shape[-2]).to(dNdx))


def _geom(coords):
    dN = _dN(_GP).to(coords)
    J = torch.einsum("pia,mib->mpab", dN, coords)
    detJ = torch.linalg.det(J)
    dNdx = torch.einsum("pia,mpba->mpib", dN, torch.linalg.inv(J))
    return _B(dNdx), detJ


def _bubble_B(coords):
    dN0 = _dN(np.zeros((1, 3))).to(coords)
    invJ0 = torch.linalg.inv(torch.einsum("pia,mib->mpab", dN0, coords)[:, 0])
    xi = torch.as_tensor(_GP).to(coords)
    dNa = torch.zeros(len(_GP), 3, 3).to(coords)
    for a in range(3):
        dNa[:, a, a] = -2.0 * xi[:, a]
    return _B(torch.einsum("pab,mcb->mpac", dNa, invJ0))


class FEOps:
    def __init__(self, conn, anchored, E=2e11, nu=0.3, incompatible=True, chunk=None):
        self.conn = torch.as_tensor(np.asarray(conn), dtype=torch.long)          # (M,8)
        self.N = int(self.conn.max()) + 1
        self.anchored = torch.as_tensor(np.asarray(anchored), dtype=torch.bool)  # (N,)
        self.E, self.nu = E, nu
        self.D = _elastic(E, nu).double()
        self.G2N = gauss_to_node().double()
        self.incompatible = incompatible
        self.chunk = chunk or len(self.conn)
        self.count = torch.bincount(self.conn.reshape(-1), minlength=self.N).double()

    def to(self, dev):
        for k in ("conn", "anchored", "D", "G2N", "count"):
            setattr(self, k, getattr(self, k).to(dev))
        return self

    def _elements(self, X):
        """Per-element geometry: B (B?,M,P,6,24), detJ, and the condensation
        matrix Mc = Kaa^-1 Kua^T (…,M,9,24) with Ba."""
        Xe = X[..., self.conn, :]                                   # (…,M,8,3)
        shp = Xe.shape[:-2]
        Xf = Xe.reshape(-1, 8, 3)
        B, detJ = _geom(Xf)
        out = {"B": B, "detJ": detJ}
        if self.incompatible:
            Ba = _bubble_B(Xf)
            D = self.D.to(Xf)
            Kua = _btdb(B, D, Ba, detJ)
            Kaa = _btdb(Ba, D, Ba, detJ)
            out["Ba"], out["Mc"] = Ba, torch.linalg.solve(Kaa, Kua.transpose(1, 2))
        return {k: v.reshape(*shp, *v.shape[1:]) for k, v in out.items()}

    def gauss_stress(self, X, U, geo=None):
        geo = geo or self._elements(X)
        ue = U[:, self.conn, :].reshape(U.shape[0], len(self.conn), 24)            # (B,M,24)
        lead = "m" if geo["B"].dim() == 4 else "bm"
        eps = torch.einsum(f"{lead}plj,bmj->bmpl", geo["B"], ue)
        if self.incompatible:
            ae = -torch.einsum(f"{lead}aj,bmj->bma", geo["Mc"], ue)
            eps = eps + torch.einsum(f"{lead}pla,bma->bmpl", geo["Ba"], ae)
        return torch.einsum("kl,bmpl->bmpk", self.D.to(eps), eps), geo

    def nodal_stress(self, X, U):
        sig, _ = self.gauss_stress(X, U)
        sn = torch.einsum("np,bmpk->bmnk", self.G2N.to(sig), sig)                  # (B,M,8,6)
        acc = torch.zeros(U.shape[0], self.N, 6, dtype=sig.dtype, device=sig.device)
        acc = acc.index_add(1, self.conn.reshape(-1), sn.reshape(U.shape[0], -1, 6))
        return acc / self.count.to(acc)[None, :, None]

    def internal_force(self, X, U):
        sig, geo = self.gauss_stress(X, U)
        lead = "m" if geo["B"].dim() == 4 else "bm"
        fe = torch.einsum(f"{lead}pkj,bmpk,{lead}p->bmj", geo["B"], sig, geo["detJ"])  # (B,M,24)
        out = torch.zeros(U.shape[0], self.N, 3, dtype=fe.dtype, device=fe.device)
        return out.index_add(1, self.conn.reshape(-1), fe.reshape(U.shape[0], -1, 3))

    def residual(self, X, U, F):
        r = self.internal_force(X, U) - F
        return r.masked_fill(self.anchored[None, :, None], 0.0)

    def node_flow(self, X, U):
        """Per node, sum over its elements of |f_e at the node|: the force
        flowing through it, a scale for the residual."""
        sig, geo = self.gauss_stress(X, U)
        lead = "m" if geo["B"].dim() == 4 else "bm"
        fe = torch.einsum(f"{lead}pkj,bmpk,{lead}p->bmj", geo["B"], sig, geo["detJ"])
        fe = fe.reshape(U.shape[0], -1, 8, 3).norm(dim=-1)
        out = torch.zeros(U.shape[0], self.N, dtype=fe.dtype, device=fe.device)
        return out.index_add(1, self.conn.reshape(-1), fe.reshape(U.shape[0], -1))

    def nodal_from_gauss(self, sig):
        """(B,M,8,6) integration-point stress -> (B,N,6) nodal-averaged (the dsig S),
        the solver's recovery; linear, no geometry."""
        sn = torch.einsum("np,bmpk->bmnk", self.G2N.to(sig), sig)
        acc = torch.zeros(sig.shape[0], self.N, 6, dtype=sig.dtype, device=sig.device)
        acc = acc.index_add(1, self.conn.reshape(-1), sn.reshape(sig.shape[0], -1, 6))
        return acc / self.count.to(acc)[None, :, None]

    def residual_flow_sig(self, X, sig, F):
        """For an integration-point stress field sig (B,M,8,6) in E's unit:
        (sum_e sum_p detJ B^T sig - F, anchored DOFs zeroed (B,N,3); per-node force
        flow (B,N)). Linear in sig."""
        geo = self._elements(X)
        lead = "m" if geo["B"].dim() == 4 else "bm"
        B_ = sig.shape[0]
        fe = torch.einsum(f"{lead}pkj,bmpk,{lead}p->bmj", geo["B"].to(sig), sig, geo["detJ"].to(sig)).reshape(B_, -1, 8, 3)
        idx = self.conn.reshape(-1)
        fint = torch.zeros(B_, self.N, 3, dtype=fe.dtype, device=fe.device).index_add(1, idx, fe.reshape(B_, -1, 3))
        flow = torch.zeros(B_, self.N, dtype=fe.dtype, device=fe.device).index_add(
            1, idx, fe.norm(dim=-1).reshape(B_, -1))
        return (fint - F).masked_fill(self.anchored[None, :, None], 0.0), flow

    def residual_flow(self, X, U, F):
        """(K U - F with anchored DOFs zeroed (B,N,3), per-node force flow (B,N))."""
        sig, _ = self.gauss_stress(X, U)
        return self.residual_flow_sig(X, sig, F)
