"""Pairwise Geometric Graph Transformer with distance-biased attention and pair updates."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .egnn import GaussianRBF


def to_dense_batch(
    h: torch.Tensor,
    pos: torch.Tensor,
    is_ligand: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack disjoint graph batch into padded dense tensors (B, N_max, ...)."""
    counts = torch.bincount(batch, minlength=num_graphs)
    max_n = int(counts.max().item())
    b_size = num_graphs
    feat_dim = h.shape[-1]

    h_dense = h.new_zeros((b_size, max_n, feat_dim))
    pos_dense = pos.new_zeros((b_size, max_n, 3))
    lig_dense = torch.zeros((b_size, max_n), dtype=torch.bool, device=h.device)
    node_mask = torch.zeros((b_size, max_n), dtype=torch.bool, device=h.device)

    for g in range(b_size):
        idx = batch == g
        n_g = int(idx.sum().item())
        h_dense[g, :n_g] = h[idx]
        pos_dense[g, :n_g] = pos[idx]
        lig_dense[g, :n_g] = is_ligand[idx]
        node_mask[g, :n_g] = True

    return h_dense, pos_dense, lig_dense, node_mask


class PairwiseGeometricAttention(nn.Module):
    """Multi-head attention biased by invariant 3D pairwise geometric representations."""

    def __init__(
        self,
        hidden_dim: int,
        pair_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.pair_bias = nn.Linear(pair_dim, num_heads, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Pairwise outer-product update inspired by AF3/Boltz pairformer blocks
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.pair_left = nn.Linear(hidden_dim, pair_dim)
        self.pair_right = nn.Linear(hidden_dim, pair_dim)
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim * 2, pair_dim),
            nn.SiLU(),
            nn.Linear(pair_dim, pair_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update node features `h` (B, N, D) and pair features `z` (B, N, N, D_p)."""
        b, n, d = h.shape
        h_in = self.norm1(h)
        qkv = self.qkv(h_in).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, N, H, Hd)
        q = q.transpose(1, 2)  # (B, H, N, Hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + self.pair_bias(z).permute(0, 3, 1, 2)

        key_mask = node_mask[:, None, None, :]  # (B, 1, 1, N)
        logits = logits.masked_fill(~key_mask, -1e9)
        attn = self.attn_drop(torch.softmax(logits, dim=-1))

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, d)
        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        h = h * node_mask.unsqueeze(-1).float()

        # Symmetric pairwise update
        z_in = self.pair_norm(z)
        left = self.pair_left(h).unsqueeze(2)
        right = self.pair_right(h).unsqueeze(1)
        outer = 0.5 * (left * right + (left * right).transpose(1, 2))
        z = z + self.pair_mlp(torch.cat([z_in, outer], dim=-1))
        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        z = z * pair_mask.unsqueeze(-1).float()
        return h, z


class GeometricGraphTransformer(nn.Module):
    """SE(3)-invariant pairwise geometric transformer for 3D complexes."""

    def __init__(
        self,
        hidden_dim: int = 96,
        pair_dim: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        num_rbf: int = 24,
        cutoff: float = 8.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.pair_init = nn.Sequential(
            nn.Linear(num_rbf + 4, pair_dim),
            nn.SiLU(),
            nn.Linear(pair_dim, pair_dim),
        )
        self.layers = nn.ModuleList(
            [
                PairwiseGeometricAttention(
                    hidden_dim=hidden_dim,
                    pair_dim=pair_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        h_nodes: torch.Tensor,
        pos: torch.Tensor,
        is_ligand: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_dense, z_dense, pooled_ligand, pooled_interface, node_mask)."""
        h_dense, pos_dense, lig_dense, node_mask = to_dense_batch(
            h_nodes, pos, is_ligand, batch, num_graphs
        )
        b, n, _ = pos_dense.shape
        diff = pos_dense.unsqueeze(2) - pos_dense.unsqueeze(1)
        dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-8)

        rbf_flat, _ = self.rbf(dist.view(-1))
        rbf_mat = rbf_flat.view(b, n, n, -1)

        # Pair entity flags: [lig-lig, pocket-pocket, lig-pocket, inv_dist]
        ll = (lig_dense.unsqueeze(2) & lig_dense.unsqueeze(1)).float()
        pp = ((~lig_dense).unsqueeze(2) & (~lig_dense).unsqueeze(1)).float()
        lp = (lig_dense.unsqueeze(2) ^ lig_dense.unsqueeze(1)).float()
        inv_d = 1.0 / (dist + 1.0)
        pair_type = torch.stack([ll, pp, lp, inv_d], dim=-1)

        z = self.pair_init(torch.cat([rbf_mat, pair_type], dim=-1))
        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        z = z * pair_mask.unsqueeze(-1).float()

        for layer in self.layers:
            h_dense, z = layer(h_dense, z, node_mask)

        # Pool ligand node features
        lig_f = (lig_dense & node_mask).unsqueeze(-1).float()
        pooled_lig = (h_dense * lig_f).sum(dim=1) / torch.clamp(lig_f.sum(dim=1), min=1.0)

        # Pool cross-interface pairwise embeddings (fallback to lig-lig if no pocket atoms)
        inter_mask = (lig_dense.unsqueeze(2) ^ lig_dense.unsqueeze(1)) & pair_mask
        has_inter = inter_mask.any(dim=(1, 2))
        fallback_mask = (lig_dense.unsqueeze(2) & lig_dense.unsqueeze(1)) & pair_mask
        eff_mask = torch.where(has_inter[:, None, None], inter_mask, fallback_mask)
        eff_f = eff_mask.unsqueeze(-1).float()
        pooled_inter = (z * eff_f).sum(dim=(1, 2)) / torch.clamp(eff_f.sum(dim=(1, 2)), min=1.0)

        return h_dense, z, pooled_lig, pooled_inter, node_mask
