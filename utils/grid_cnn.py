"""Grid CNN surrogate: a 3D U-Net over the whole mesh as one logical grid.

Every mesh node is one point of a dense grid (utils.structured_grid); its
attributes are the channels of that point. Points without a node (the holes) are
kept at exactly zero: features are masked after every convolution and the norms
take their statistics over solid points only, so a hole acts like the padding
outside the mesh. No per-node embedding and no edges."""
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


class GridCNN(nn.Module):
    """x (B, N, node_in_dim) -> (B, N, node_out_dim). dims: channels per level,
    finest first; every level below the first halves each axis longer than 1."""
    grid_cnn = True

    def __init__(self, node_in_dim, num_nodes, grid_shape, dims=(64, 128, 192, 192, 192), blocks=2, node_out_dim=6,
                 use_checkpoint=False, ms_levels=0):
        super().__init__()
        assert not use_checkpoint, "use_checkpoint is not wired for grid_cnn"
        self.grid_shape = tuple(grid_shape)
        shapes, strides = [self.grid_shape], []
        for _ in dims[1:]:
            s = tuple(2 if d > 1 else 1 for d in shapes[-1])
            strides.append(s)
            shapes.append(tuple((d - 1) // x + 1 for d, x in zip(shapes[-1], s)))
        self.shapes = shapes
        # persistent, so a checkpoint carries its own grid
        self.register_buffer("node_point", torch.zeros(num_nodes, dtype=torch.long))
        for l, s in enumerate(shapes):
            self.register_buffer(f"mask{l}", torch.zeros(1, 1, *s))
        self.node_enc = MLP([node_in_dim, dims[0], dims[0]], norm=None, act="gelu")     # smooth: trained on its derivatives
        L = len(dims)
        self.enc = nn.ModuleList([nn.ModuleList([_Res(dims[l], shapes[l]) for _ in range(blocks)]) for l in range(L)])
        self.down_norm = nn.ModuleList([MaskedGroupNorm(dims[l]) for l in range(L - 1)])
        self.down = nn.ModuleList([nn.Conv3d(dims[l], dims[l + 1], stride=strides[l], **_kernel(shapes[l]))
                                   for l in range(L - 1)])
        self.up_proj = nn.ModuleList([nn.Conv3d(dims[l + 1], dims[l], 1) for l in range(L - 1)])
        self.dec = nn.ModuleList([nn.ModuleList([_Res(dims[l], shapes[l]) for _ in range(blocks)]) for l in range(L - 1)])
        self.out_norm = MaskedGroupNorm(dims[0])
        self.head = MLP([dims[0], dims[0], node_out_dim], norm=None, act="gelu")
        # ms_levels > 0 (utils/multiscale_u.py): also 12 displacement coefficients at every coarse point of
        # levels 1..ms_levels; levels past the U-Net's own come from further strided convs of the bottleneck
        self.ms_levels = ms_levels
        if ms_levels:
            assert ms_levels >= L - 1
            self.ms_down, self.ms_head = nn.ModuleList(), nn.ModuleList()
            for l in range(L, ms_levels + 1):
                s = tuple(2 if d > 1 else 1 for d in shapes[-1])
                self.ms_down.append(nn.Conv3d(dims[-1], dims[-1], stride=s, **_kernel(shapes[-1])))
                shapes.append(tuple((d - 1) // x + 1 for d, x in zip(shapes[-1], s)))
            for l in range(1, ms_levels + 1):
                d = dims[min(l, L - 1)]
                self.ms_head.append(nn.Sequential(nn.Conv3d(d, d, 1), nn.GELU(), nn.Conv3d(d, 12, 1)))
                for q in self.ms_head[-1][-1].parameters():      # start from the mean displacement: random
                    nn.init.zeros_(q)                            # coefficients give 20x stress errors

    def set_grid(self, index):
        """index (N,3) grid point of every node. A coarse point is solid when the
        strided conv that makes it sees any solid point."""
        i = torch.as_tensor(index, device=self.node_point.device)
        _, H, W = self.grid_shape
        self.node_point.copy_((i[:, 0] * H + i[:, 1]) * W + i[:, 2])
        m = torch.zeros(self.mask0.numel(), device=i.device)
        m[self.node_point] = 1.0
        m = m.view_as(self.mask0)
        self.mask0.copy_(m)
        for l, d in enumerate(self.down):
            m = F.max_pool3d(m, d.kernel_size, d.stride, d.padding)
            getattr(self, f"mask{l + 1}").copy_(m)

    def set_tile_grid(self, NX, NY, NZ):
        """Nothing to build (interface of the hierarchical models)."""

    def forward(self, x):
        B, N, _ = x.shape
        h = self.node_enc(x.reshape(B * N, -1)).view(B, N, -1)
        C = h.size(2)
        G = h.new_zeros(B, C, self.mask0.numel()).index_copy(2, self.node_point, h.transpose(1, 2))
        G = G.view(B, C, *self.grid_shape)
        masks = [getattr(self, f"mask{l}") for l in range(len(self.enc))]
        skips = []
        for l, blocks in enumerate(self.enc):
            for b in blocks:
                G = b(G, masks[l])
            if l < len(self.down):
                skips.append(G)
                G = self.down[l](F.gelu(self.down_norm[l](G, masks[l]))) * masks[l + 1]
        feats = {len(self.down): G}
        h = G
        for k, d in enumerate(self.ms_down if self.ms_levels else ()):
            h = F.gelu(d(h))
            feats[len(self.enc) + k] = h
        for l in reversed(range(len(self.down))):
            up = F.interpolate(self.up_proj[l](G), size=self.shapes[l], mode="trilinear", align_corners=False)
            G = skips[l] + up * masks[l]
            for b in self.dec[l]:
                G = b(G, masks[l])
            feats[l] = G
        h = self.out_norm(G, masks[0]).flatten(2)[:, :, self.node_point].transpose(1, 2)
        out = self.head(h.reshape(B * N, C)).view(B, N, -1)
        if not self.ms_levels:
            return out
        return out, [self.ms_head[l - 1](feats[l]).flatten(2).transpose(1, 2) for l in range(1, self.ms_levels + 1)]
