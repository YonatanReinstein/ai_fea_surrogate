"""Denoiser for the stress diffusion model: the grid CNN's U-Net (utils/grid_cnn.py)
with the noise level as a second input.

Every mesh node is one point of a dense grid; holes stay exactly zero (masked
after every conv, norms over solid points only), as in GridCNN. The noise level
enters every residual block as a per-channel scale and shift after the norm
(FiLM), zero-initialized so the network starts as the plain U-Net."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import MLP

from utils.grid_cnn import MaskedGroupNorm, _kernel


class FourierEmb(nn.Module):
    """Scalar (B,) -> (B, 2*n) random-frequency Fourier features."""
    def __init__(self, n=64, scale=16.0):
        super().__init__()
        self.register_buffer("freq", torch.randn(n) * scale)

    def forward(self, c):
        a = 2 * math.pi * c[:, None].float() * self.freq[None]
        return torch.cat([a.cos(), a.sin()], dim=1)


class _ResT(nn.Module):
    """Pre-norm residual conv, norm output modulated by the noise embedding."""
    def __init__(self, dim, shape, emb_dim):
        super().__init__()
        self.norm, self.conv = MaskedGroupNorm(dim), nn.Conv3d(dim, dim, **_kernel(shape))
        self.film = nn.Linear(emb_dim, 2 * dim)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, mask, emb):
        s, b = self.film(emb)[:, :, None, None, None].chunk(2, dim=1)
        h = (self.norm(x, mask) * (1 + s) + b) * mask
        return x + self.conv(F.gelu(h)) * mask


class DiffusionUNet(nn.Module):
    """(x (B,N,in_dim), c_noise (B,)) -> (B,N,out_dim). x = condition features
    and the scaled noisy stress, concatenated per node."""

    def __init__(self, node_in_dim, num_nodes, grid_shape, dims=(64, 128, 192, 192, 192), blocks=2, node_out_dim=6,
                 emb_dim=256):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        shapes, strides = [self.grid_shape], []
        for _ in dims[1:]:
            s = tuple(2 if d > 1 else 1 for d in shapes[-1])
            strides.append(s)
            shapes.append(tuple((d - 1) // x + 1 for d, x in zip(shapes[-1], s)))
        self.shapes = shapes
        self.register_buffer("node_point", torch.zeros(num_nodes, dtype=torch.long))
        for l, s in enumerate(shapes):
            self.register_buffer(f"mask{l}", torch.zeros(1, 1, *s))
        self.emb = nn.Sequential(FourierEmb(emb_dim // 2), nn.Linear(emb_dim, emb_dim), nn.GELU(),
                                 nn.Linear(emb_dim, emb_dim), nn.GELU())
        self.node_enc = MLP([node_in_dim, dims[0], dims[0]], norm=None, act="gelu")
        L = len(dims)
        self.enc = nn.ModuleList([nn.ModuleList([_ResT(dims[l], shapes[l], emb_dim) for _ in range(blocks)])
                                  for l in range(L)])
        self.down_norm = nn.ModuleList([MaskedGroupNorm(dims[l]) for l in range(L - 1)])
        self.down = nn.ModuleList([nn.Conv3d(dims[l], dims[l + 1], stride=strides[l], **_kernel(shapes[l]))
                                   for l in range(L - 1)])
        self.up_proj = nn.ModuleList([nn.Conv3d(dims[l + 1], dims[l], 1) for l in range(L - 1)])
        self.dec = nn.ModuleList([nn.ModuleList([_ResT(dims[l], shapes[l], emb_dim) for _ in range(blocks)])
                                  for l in range(L - 1)])
        self.out_norm = MaskedGroupNorm(dims[0])
        self.head = MLP([dims[0], dims[0], node_out_dim], norm=None, act="gelu")

    def set_grid(self, index):
        """index (N,3) grid point of every node (as GridCNN.set_grid)."""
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

    def forward(self, x, c_noise):
        B, N, _ = x.shape
        emb = self.emb(c_noise)
        h = self.node_enc(x.reshape(B * N, -1)).view(B, N, -1)
        C = h.size(2)
        G = h.new_zeros(B, C, self.mask0.numel()).index_copy(2, self.node_point, h.transpose(1, 2))
        G = G.view(B, C, *self.grid_shape)
        masks = [getattr(self, f"mask{l}") for l in range(len(self.enc))]
        skips = []
        for l, blocks in enumerate(self.enc):
            for b in blocks:
                G = b(G, masks[l], emb)
            if l < len(self.down):
                skips.append(G)
                G = self.down[l](F.gelu(self.down_norm[l](G, masks[l]))) * masks[l + 1]
        for l in reversed(range(len(self.down))):
            up = F.interpolate(self.up_proj[l](G), size=self.shapes[l], mode="trilinear", align_corners=False)
            G = skips[l] + up * masks[l]
            for b in self.dec[l]:
                G = b(G, masks[l], emb)
        h = self.out_norm(G, masks[0]).flatten(2)[:, :, self.node_point].transpose(1, 2)
        return self.head(h.reshape(B * N, C)).view(B, N, -1)
