"""Tile-token transformer surrogate: every tile of the mesh is one token.

The mesh is one structured grid with holes (utils.structured_grid), and every
tile is a box of that grid (cross4 11x11: 2x10x10 points, the anchored first
column 2x10x16). The model is a U-Net whose bottleneck is a transformer across
the tiles:

    node MLP -> scatter to the grid -> full-resolution conv stem (skip S0)
    -> cut out each tile's box (padded to the largest box, holes and padding at
       zero) -> per-tile conv encoder (shared weights, two stride-2 levels with
       residual convs below full resolution, skips)
    -> flatten -> linear -> token  (+ 2D sin/cos embedding of the tile's (row, column))
    -> transformer encoder over the tokens (global attention)
    -> linear -> per-tile conv decoder (with the per-tile skips)
    -> paste the tiles back into the grid; a point on a tile seam belongs to
       both tiles and gets the mean of their two outputs
    -> + S0 -> full-resolution conv decoder -> node MLP head.

Inputs and output are those of utils.grid_cnn.GridCNN (per node: reference
coords, anchored, nodal force, tile thickness -> stress), so the trainer's
grid path (Batcher.forward_grid) drives both. Attention is written out with
matmul + softmax: the Sobolev loss takes a double backward, which the fused
scaled_dot_product_attention kernels do not support."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models import MLP

from utils.grid_cnn import MaskedGroupNorm, _Res, _kernel


class ChanNorm(nn.Module):
    """LayerNorm over the channels of every grid point (no statistics across
    points, so a tile's overall level -- e.g. how thick it is -- survives)."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps)

    def forward(self, x, mask):
        return self.ln(x.movedim(1, -1)).movedim(-1, 1) * mask


class _TRes(nn.Module):
    """Pre-norm residual conv inside one tile box."""
    def __init__(self, dim, shape):
        super().__init__()
        self.norm, self.conv = ChanNorm(dim), nn.Conv3d(dim, dim, **_kernel(shape))

    def forward(self, x, mask):
        return x + self.conv(F.gelu(self.norm(x, mask))) * mask


class Block(nn.Module):
    """Pre-norm transformer encoder layer, attention written out (double-backward safe)."""
    def __init__(self, d, heads, mlp_ratio=4, qk_norm=False):
        super().__init__()
        self.h = heads
        # QK-norm: LayerNorm on q and k per head bounds the attention logits (tiletf_v1 diverged at epoch 4 without it)
        self.qn = nn.LayerNorm(d // heads) if qk_norm else nn.Identity()
        self.kn = nn.LayerNorm(d // heads) if qk_norm else nn.Identity()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        a = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(D // self.h), dim=-1)
        x = x + self.proj((a @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


def up_nearest(x, size):
    """Nearest-neighbour upsampling of (B,C,*s) to size by repeat + crop (the
    trilinear backward on hundreds of tiny tile volumes was half the step time)."""
    for d, n in enumerate(size):
        ax = 2 + d
        if x.size(ax) != n:
            x = x.repeat_interleave(-(-n // x.size(ax)), dim=ax).narrow(ax, 0, n)
    return x


def sincos_2d(rows, cols, d):
    """(T, d) fixed 2D sin/cos embedding: d/2 channels for the row, d/2 for the column."""
    assert d % 4 == 0
    q = d // 4
    freq = 1.0 / (100.0 ** (torch.arange(q, dtype=torch.float64) / q))       # periods 2 pi .. 2 pi * 100 tiles

    def enc(p):
        a = torch.as_tensor(p, dtype=torch.float64)[:, None] * freq[None]
        return torch.cat([a.sin(), a.cos()], dim=1)
    return torch.cat([enc(rows), enc(cols)], dim=1).float()


class TileTransformer(nn.Module):
    """x (B, N, node_in_dim) -> (B, N, node_out_dim)."""
    grid_cnn = True             # the trainer feeds it like GridCNN

    def __init__(self, node_in_dim, num_nodes, grid_shape, num_tiles, box, stem_dim=64, tile_dims=(64, 128, 192),
                 d_model=192, depth=6, heads=6, stem_blocks=2, tile_blocks=2, dec_blocks=2, node_out_dim=6,
                 use_checkpoint=False, qk_norm=False):
        super().__init__()
        assert not use_checkpoint, "use_checkpoint is not wired for tile_tf"
        assert tile_dims[0] == stem_dim
        self.grid_shape, self.box, self.K = tuple(grid_shape), tuple(box), num_tiles
        shapes, strides = [self.box], []
        for _ in tile_dims[1:]:
            s = tuple(2 if d > 1 else 1 for d in shapes[-1])
            strides.append(s)
            shapes.append(tuple((d - 1) // x + 1 for d, x in zip(shapes[-1], s)))
        self.shapes = shapes
        G, P = int(np.prod(self.grid_shape)), int(np.prod(self.box))
        # persistent buffers: a checkpoint carries its own grid and tiles
        self.register_buffer("node_point", torch.zeros(num_nodes, dtype=torch.long))
        self.register_buffer("mask0", torch.zeros(1, 1, *self.grid_shape))
        self.register_buffer("tile_point", torch.full((num_tiles * P,), G, dtype=torch.long))  # G = padding slot
        for l, s in enumerate(shapes):
            self.register_buffer(f"tmask{l}", torch.zeros(num_tiles, 1, *s))
        self.register_buffer("seam_count", torch.ones(1, 1, G))
        self.register_buffer("pos", torch.zeros(num_tiles, d_model))

        self.node_enc = MLP([node_in_dim, stem_dim, stem_dim], norm=None, act="gelu")
        self.stem = nn.ModuleList([_Res(stem_dim, self.grid_shape) for _ in range(stem_blocks)])
        L = len(tile_dims)
        # no per-tile convs at full resolution: the full-grid stem and decoder do that work
        self.tenc = nn.ModuleList([nn.ModuleList([_TRes(tile_dims[l], shapes[l]) for _ in range(tile_blocks if l else 0)])
                                   for l in range(L)])
        self.tdown_norm = nn.ModuleList([ChanNorm(tile_dims[l]) for l in range(L - 1)])
        self.tdown = nn.ModuleList([nn.Conv3d(tile_dims[l], tile_dims[l + 1], stride=strides[l], **_kernel(shapes[l]))
                                    for l in range(L - 1)])
        flat = tile_dims[-1] * int(np.prod(shapes[-1]))
        self.tok_norm = ChanNorm(tile_dims[-1])
        self.to_tok = nn.Linear(flat, d_model)
        self.blocks = nn.ModuleList([Block(d_model, heads, qk_norm=qk_norm) for _ in range(depth)])
        self.tok_out_norm = nn.LayerNorm(d_model)
        self.from_tok = nn.Linear(d_model, flat)
        self.tbott = nn.ModuleList([_TRes(tile_dims[-1], shapes[-1]) for _ in range(tile_blocks)])
        self.tup_proj = nn.ModuleList([nn.Conv3d(tile_dims[l + 1], tile_dims[l], 1) for l in range(L - 1)])
        self.tdec = nn.ModuleList([nn.ModuleList([_TRes(tile_dims[l], shapes[l]) for _ in range(tile_blocks if l else 0)])
                                   for l in range(L - 1)])
        self.dec = nn.ModuleList([_Res(stem_dim, self.grid_shape) for _ in range(dec_blocks)])
        self.out_norm = MaskedGroupNorm(stem_dim)
        self.head = MLP([stem_dim, stem_dim, node_out_dim], norm=None, act="gelu")

    def set_grid(self, index, elements, elem_tile, NX):
        """index (N,3) grid point of every node; elements (E,8), elem_tile (E,) IRIT
        tile index ix + NX*iy. Every tile must be a box of the grid holding only its
        own nodes (asserted)."""
        dev = self.node_point.device
        I = np.asarray(index)
        _, H, W = self.grid_shape
        flat = (I[:, 0] * H + I[:, 1]) * W + I[:, 2]
        self.node_point.copy_(torch.as_tensor(flat, device=dev))
        m = torch.zeros(self.mask0.numel(), device=dev)
        m[self.node_point] = 1.0
        self.mask0.copy_(m.view_as(self.mask0))
        G = self.mask0.numel()
        tp = np.full((self.K,) + self.box, G, dtype=np.int64)
        tm = np.zeros((self.K, 1) + self.box, dtype=np.float32)
        cnt = np.zeros(G)
        E, et = np.asarray(elements), np.asarray(elem_tile)
        for k in range(self.K):
            n = np.unique(E[et == k])
            lo, hi = I[n].min(0), I[n].max(0)
            ext = hi - lo + 1
            assert (ext <= np.array(self.box)).all(), f"tile {k} box {ext} > {self.box}"
            inb = np.where((I >= lo).all(1) & (I <= hi).all(1))[0]
            assert set(inb.tolist()) == set(n.tolist()), f"tile {k}'s box holds other tiles' nodes"
            r = I[n] - lo
            tp[k, r[:, 0], r[:, 1], r[:, 2]] = flat[n]
            tm[k, 0, r[:, 0], r[:, 1], r[:, 2]] = 1.0
            cnt[flat[n]] += 1
        self.tile_point.copy_(torch.as_tensor(tp.reshape(-1), device=dev))
        m = torch.as_tensor(tm, device=dev)
        self.tmask0.copy_(m)
        for l, d in enumerate(self.tdown):
            m = F.max_pool3d(m, d.kernel_size, d.stride, d.padding)
            getattr(self, f"tmask{l + 1}").copy_(m)
        self.seam_count.copy_(torch.as_tensor(np.maximum(cnt, 1), dtype=torch.float32, device=dev).view(1, 1, G))
        k = np.arange(self.K)
        self.pos.copy_(sincos_2d(k // NX, k % NX, self.pos.size(1)).to(dev))      # (row iy, column ix)

    def set_tile_grid(self, NX, NY, NZ):
        """Nothing to build (interface of the hierarchical models)."""

    def forward(self, x):
        B, N, _ = x.shape
        K = self.K
        h = self.node_enc(x.reshape(B * N, -1)).view(B, N, -1)
        C = h.size(2)
        G = h.new_zeros(B, C, self.mask0.numel()).index_copy(2, self.node_point, h.transpose(1, 2))
        G = G.view(B, C, *self.grid_shape)
        for b in self.stem:
            G = b(G, self.mask0)
        S0 = G
        # cut out the tiles: (B*K, C, *box)
        Gf = torch.cat([G.flatten(2), G.new_zeros(B, C, 1)], dim=2)
        T = Gf[:, :, self.tile_point].view(B, C, K, *self.box).transpose(1, 2).reshape(B * K, C, *self.box)
        tm = [getattr(self, f"tmask{l}").repeat(B, 1, 1, 1, 1) for l in range(len(self.shapes))]
        skips = []
        for l, blocks in enumerate(self.tenc):
            for b in blocks:
                T = b(T, tm[l])
            if l < len(self.tdown):
                skips.append(T)
                T = self.tdown[l](F.gelu(self.tdown_norm[l](T, tm[l]))) * tm[l + 1]
        Cb = T.size(1)
        tok = self.to_tok(self.tok_norm(T, tm[-1]).reshape(B, K, -1)) + self.pos.to(T.dtype)
        for blk in self.blocks:
            tok = blk(tok)
        T = self.from_tok(self.tok_out_norm(tok)).view(B * K, Cb, *self.shapes[-1]) * tm[-1]
        for b in self.tbott:
            T = b(T, tm[-1])
        for l in reversed(range(len(self.tdown))):
            up = up_nearest(self.tup_proj[l](T), self.shapes[l])
            T = skips[l] + up * tm[l]
            for b in self.tdec[l]:
                T = b(T, tm[l])
        # paste back: seam points get the mean of their tiles
        T = T.view(B, K, C, -1).transpose(1, 2).reshape(B, C, -1)
        D = T.new_zeros(B, C, self.mask0.numel() + 1).index_add(2, self.tile_point, T)[:, :, :-1]
        G = S0 + (D / self.seam_count.to(D.dtype)).view_as(S0)
        for b in self.dec:
            G = b(G, self.mask0)
        h = self.out_norm(G, self.mask0).flatten(2)[:, :, self.node_point].transpose(1, 2)
        return self.head(h.reshape(B * N, C)).view(B, N, -1)
