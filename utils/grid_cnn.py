"""Grid CNN surrogate: a 3D U-Net over the whole mesh as one logical grid.

Every mesh node is one point of a dense grid (utils.structured_grid); its
raw inputs are the channels of that point (no per-node encoder). Points without a node (the holes) are
kept at exactly zero: features are masked after every convolution and the norms
take their statistics over solid points only, so a hole acts like the padding
outside the mesh. No per-node embedding and no edges.

The levels follow the tiling. A tile is `pitch` cells wide (cross4: 9 = 3 hole, 3
arm, 3 hole), and the strides down to the tile level are the prime factors of the
pitch (3, 3), so every tile is sampled at the same places. The last of them reads
exactly one tile's own points, borders included: one point per tile. Below that the
tile grid is halved. Upsampling interpolates between the positions the strided
convs really sample."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import MLP


class MaskedGroupNorm(nn.Module):
    """GroupNorm per sample with statistics over the solid points only."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.g, self.eps = next(g for g in (8, 4, 2, 1) if dim % g == 0), eps
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))

    def forward(self, x, mask):
        B, C = x.shape[:2]
        h = x.to(torch.promote_types(x.dtype, torch.float32)).reshape(B, self.g, C // self.g, *x.shape[2:])
        n = mask.sum() * (C // self.g)
        dims = (2, 3, 4, 5)
        mean = (h * mask).sum(dims, keepdim=True) / n
        var = ((h - mean).pow(2) * mask).sum(dims, keepdim=True) / n
        h = ((h - mean) / (var + self.eps).sqrt()).reshape(x.shape)
        return (h * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1)) * mask


def _kernel(shape):
    """3 along every axis that has more than one point, else 1."""
    k = tuple(3 if s > 1 else 1 for s in shape)
    return dict(kernel_size=k, padding=tuple(x // 2 for x in k))


class _Res(nn.Module):
    """Pre-norm residual conv at one resolution."""
    def __init__(self, dim, shape):
        super().__init__()
        self.norm, self.conv = MaskedGroupNorm(dim), nn.Conv3d(dim, dim, **_kernel(shape))

    def forward(self, x, mask):
        return x + self.conv(F.gelu(self.norm(x, mask))) * mask


def _factors(n):
    f, p = [], 2
    while n > 1:
        while n % p == 0:
            f.append(p)
            n //= p
        p += 1
    return f


def _interp(n, m, stride, first):
    """(n, m) linear interpolation from m coarse points at fine positions first + stride * i."""
    x = ((torch.arange(n, dtype=torch.float32) - first) / stride).clamp(0, m - 1)
    lo = x.floor().long().clamp(max=max(m - 2, 0))
    W = torch.zeros(n, m)
    W[torch.arange(n), lo] = 1 - (x - lo)
    if m > 1:
        W[torch.arange(n), lo + 1] = x - lo
    return W


class GridCNN(nn.Module):
    """x (B, N, node_in_dim) -> (B, N, node_out_dim). dims: channels per level,
    finest first. pitch: cells per tile in the plane; lead: empty points put before
    each axis so that tiles start at multiples of the pitch (structured_grid.tile_pitch)."""
    grid_cnn = True

    def __init__(self, node_in_dim, num_nodes, grid_shape, pitch, lead, dims=(64, 128, 192, 192, 192), blocks=2,
                 node_out_dim=6, use_checkpoint=False):
        super().__init__()
        assert not use_checkpoint, "use_checkpoint is not wired for grid_cnn"
        self.lead = tuple(lead)
        self.grid_shape = tuple(n + a for n, a in zip(grid_shape, self.lead))
        assert all((n - 1) % pitch == 0 for n in self.grid_shape[1:]), "the grid is not a whole number of tiles"
        to_tile = _factors(pitch)
        L = len(dims)
        assert L > len(to_tile), "too few levels to reach one point per tile"
        self.tile_level = len(to_tile)
        shapes, downs = [self.grid_shape], []
        for l in range(L - 1):
            spec = []
            for a, d in enumerate(shapes[-1]):
                if d == 1:
                    spec.append((1, 1, 0))
                elif a == 0 or l >= len(to_tile):
                    spec.append((3, 2, 1))                                   # (kernel, stride, padding)
                elif l == len(to_tile) - 1:
                    spec.append((to_tile[l] + 1, to_tile[l], 0))             # one tile, both borders
                else:
                    spec.append((2 * (to_tile[l] // 2) + 1, to_tile[l], to_tile[l] // 2))
            new = tuple((d + 2 * p - k) // s + 1 for d, (k, s, p) in zip(shapes[-1], spec))
            for a, (k, s, p) in enumerate(spec):
                self.register_buffer(f"up{l}_{a}", _interp(shapes[-1][a], new[a], s, (k - 1) / 2 - p), persistent=False)
            downs.append(dict(zip(("kernel_size", "stride", "padding"), zip(*spec))))
            shapes.append(new)
        self.shapes = shapes
        # persistent, so a checkpoint carries its own grid
        self.register_buffer("node_point", torch.zeros(num_nodes, dtype=torch.long))
        for l, s in enumerate(shapes):
            self.register_buffer(f"mask{l}", torch.zeros(1, 1, *s))
        self.stem = nn.Conv3d(node_in_dim, dims[0], **_kernel(shapes[0]))      # raw node inputs -> channels
        self.enc = nn.ModuleList([nn.ModuleList([_Res(dims[l], shapes[l]) for _ in range(blocks)]) for l in range(L)])
        self.down_norm = nn.ModuleList([MaskedGroupNorm(dims[l]) for l in range(L - 1)])
        self.down = nn.ModuleList([nn.Conv3d(dims[l], dims[l + 1], **downs[l]) for l in range(L - 1)])
        self.up_proj = nn.ModuleList([nn.Conv3d(dims[l + 1], dims[l], 1) for l in range(L - 1)])
        self.dec = nn.ModuleList([nn.ModuleList([_Res(dims[l], shapes[l]) for _ in range(blocks)]) for l in range(L - 1)])
        self.out_norm = MaskedGroupNorm(dims[0])
        self.head = MLP([dims[0], dims[0], node_out_dim], norm=None, act="gelu")

    def set_grid(self, index):
        """index (N,3) grid point of every node. A coarse point is solid when the
        strided conv that makes it sees any solid point."""
        i = torch.as_tensor(index, device=self.node_point.device) + torch.tensor(self.lead, device=self.node_point.device)
        _, H, W = self.grid_shape
        self.node_point.copy_((i[:, 0] * H + i[:, 1]) * W + i[:, 2])
        m = torch.zeros(self.mask0.numel(), device=i.device)
        m[self.node_point] = 1.0
        m = m.view_as(self.mask0)
        self.mask0.copy_(m)
        for l, d in enumerate(self.down):
            k, p = d.kernel_size, d.padding
            m = F.max_pool3d(F.pad(m, (p[2], p[2], p[1], p[1], p[0], p[0])), k, d.stride)
            getattr(self, f"mask{l + 1}").copy_(m)

    def set_tile_grid(self, NX, NY, NZ):
        """Nothing to build (interface of the hierarchical models)."""

    def _up(self, l, x):
        """Level l + 1 -> level l, each coarse point at the position it was sampled from."""
        x = torch.einsum("bcxyz,Xx->bcXyz", x, getattr(self, f"up{l}_0"))
        x = torch.einsum("bcxyz,Yy->bcxYz", x, getattr(self, f"up{l}_1"))
        return torch.einsum("bcxyz,Zz->bcxyZ", x, getattr(self, f"up{l}_2"))

    def forward(self, x):
        B, N, _ = x.shape
        G = x.new_zeros(B, x.size(2), self.mask0.numel()).index_copy(2, self.node_point, x.transpose(1, 2))
        masks = [getattr(self, f"mask{l}") for l in range(len(self.enc))]
        G = self.stem(G.view(B, -1, *self.grid_shape)) * masks[0]
        skips = []
        for l, blocks in enumerate(self.enc):
            for b in blocks:
                G = b(G, masks[l])
            if l < len(self.down):
                skips.append(G)
                G = self.down[l](F.gelu(self.down_norm[l](G, masks[l]))) * masks[l + 1]
        for l in reversed(range(len(self.down))):
            G = skips[l] + self._up(l, self.up_proj[l](G)) * masks[l]
            for b in self.dec[l]:
                G = b(G, masks[l])
        h = self.out_norm(G, masks[0]).flatten(2)[:, :, self.node_point].transpose(1, 2)
        return self.head(h.reshape(B * N, -1)).view(B, N, -1)
