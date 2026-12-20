"""Self-balanced stress fields tau for a compatibility loss that differentiates nothing.

Principle of virtual forces: a stress field sigma comes from some displacement
(eps = D^-1 sigma is compatible and zero at the anchored nodes) exactly when
    q(tau) = int tau : D^-1 sigma dV = 0   for every tau with  int B^T tau dV = 0.
q is linear in sigma, so a predicted stress can be supervised with it directly.

tau is made by an arbitrary (incompatible) pre-strain eps0: solve K v = int B^T D eps0 and
take tau = D (B v + Ba a - eps0) -- the residual stress of that pre-strain, which carries no
load. One factorization gives all fields of a mesh. Same C3D8I element as the solver, its
incompatible modes a included (int Ba^T tau = 0 as well, as for the labels).
eps0 is constant per tile: differences BETWEEN tiles are what decides how the load splits
between load paths, the part equilibrium leaves open. Stored per field: eps0 per tile and v.
"""
import numpy as np
import scipy.sparse as sp
import torch


def _eigen_modes(ops, geo, e0):
    """e0 (n,M,6) -> Gauss-constant pre-strain's element force (n,M,24) and bubble part (n,M,9)."""
    D, B, Ba, w = ops.D.to(e0), geo["B"], geo["Ba"], geo["detJ"]
    s0 = torch.einsum("kl,nml->nmk", D, e0)
    fu = torch.einsum("mpkj,nmk,mp->nmj", B, s0, w)
    fa = torch.einsum("mpka,nmk,mp->nma", Ba, s0, w)
    Kaa = torch.einsum("mpka,kl,mplb,mp->mab", Ba, D, Ba, w)
    return fu - torch.einsum("maj,nma->nmj", geo["Mc"], fa), torch.linalg.solve(Kaa[None], fa[..., None])[..., 0]


def tau(ops, X, v, e0_tile, elem_tile, geo=None):
    """(n,M,8,6) stress in E's unit; X (N,3), v (n,N,3) in X's unit, e0_tile (n,K,6)."""
    geo = geo or ops._elements(X)
    e0 = e0_tile[:, elem_tile]
    sig, _ = ops.gauss_stress(X, v, geo)
    _, a0 = _eigen_modes(ops, geo, e0)
    eps = torch.einsum("mpla,nma->nmpl", geo["Ba"], a0) - e0[:, :, None]
    return sig + torch.einsum("kl,nmpl->nmpk", ops.D.to(eps), eps)


def inner(ops, detJ, a, b):
    """int a : D^-1 b dV over the mesh, a and b (...,M,8,6) stress."""
    C = torch.linalg.inv(ops.D.double()).to(b)
    return torch.einsum("...mpk,kl,...mpl,mp->...", a, C, b, detJ.to(b))


def make_fields(ops, X, elem_tile, n, rng, grid=(11, 11)):
    """n random fields for the mesh X (N,3) float64, ops in float64 on the CPU:
    (e0_tile (n,K,6), v (n,N,3)), each scaled to int tau : D^-1 tau dV = 1."""
    from scipy.ndimage import gaussian_filter
    from core.fem_adjoint import _SPDFactor, element_stiffness
    K = int(elem_tile.max()) + 1
    e0 = rng.standard_normal((n, 6, grid[1], grid[0]))                 # IRIT tile order ix + NX*iy
    for i in range(n):                                                 # half white, half smooth over 1-3 tiles
        if i % 2:
            e0[i] = gaussian_filter(e0[i], sigma=(0, *[rng.uniform(0.6, 2.0)] * 2), mode="reflect")
            e0[i] /= e0[i].std()
    e0 = torch.as_tensor(e0.reshape(n, 6, K).transpose(0, 2, 1).copy())
    geo = ops._elements(X)
    fu, _ = _eigen_modes(ops, geo, e0[:, elem_tile])
    conn = ops.conn.numpy()
    dof = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    Nd = 3 * ops.N
    E, nu = float(ops.E), float(ops.nu)
    Ke = element_stiffness(X[ops.conn], E, nu).numpy()
    A = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (Nd, Nd))
    free = np.repeat(~ops.anchored.numpy(), 3)
    A = A[free][:, free]
    A = ((A + A.T) * 0.5).tocsr()
    R = np.zeros((Nd, n))
    for i in range(n):
        np.add.at(R[:, i], dof.ravel(), fu[i].numpy().ravel())
    V = np.zeros((Nd, n))
    V[free] = np.asarray(_SPDFactor(A).solve(R[free])).reshape(-1, n)
    v = torch.as_tensor(V.T.reshape(n, ops.N, 3).copy())
    ta = tau(ops, X, v, e0, elem_tile, geo)
    s = inner(ops, geo["detJ"], ta, ta).sqrt()[:, None, None]
    return e0 / s, v / s


def compat_rel(ops, geo, sig, taus, ref):
    """sig (M,8,6), taus (n,M,8,6) unit fields -> rms_n |q| / ||ref||: the share of the stress's
    energy norm that does forbidden work on an average tau. 0 for a solution."""
    q = inner(ops, geo["detJ"], taus, sig[None])
    return (q.pow(2).mean() + 1e-20).sqrt() / inner(ops, geo["detJ"], ref, ref).sqrt()
