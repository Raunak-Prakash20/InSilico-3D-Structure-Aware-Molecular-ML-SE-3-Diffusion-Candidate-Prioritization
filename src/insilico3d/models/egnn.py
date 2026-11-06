"""SE(3)-equivariant graph neural network layers with RBF distance envelopes."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class GaussianRBF(nn.Module):
    """Gaussian radial basis expansion with smooth cosine distance cutoff."""

    def __init__(self, num_rbf: int = 24, cutoff: float = 8.0) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = float(cutoff)
        centers = torch.linspace(0.5, self.cutoff, num_rbf)
        self.register_buffer("centers", centers)
        width = (self.cutoff - 0.5) / max(1, num_rbf - 1)
        self.gamma = 1.0 / (2.0 * (width ** 2) + 1e-6)

    def cutoff_envelope(self, dist: torch.Tensor) -> torch.Tensor:
        """Smooth C1 cutoff decaying from 1 at d=0 to 0 for d >= cutoff."""
        scaled = torch.clamp(dist / self.cutoff, min=0.0, max=1.0)
        return 0.5 * (1.0 + torch.cos(math.pi * scaled)) * (dist < self.cutoff).float()

    def forward(self, dist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (rbf_features [E, num_rbf], envelope [E, 1])."""
        diff = dist.unsqueeze(-1) - self.centers.unsqueeze(0)
        rbf = torch.exp(-self.gamma * (diff ** 2))
        env = self.cutoff_envelope(dist).unsqueeze(-1)
        return rbf * env, env


class SE3EquivariantLayer(nn.Module):
    """E(n)/SE(3)-equivariant message passing layer with optional fixed-receptor masking."""

    def __init__(
        self,
        hidden_dim: int,
        num_rbf: int = 24,
        num_edge_types: int = 7,
        cutoff: float = 8.0,
        update_coords: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.update_coords = update_coords
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.edge_type_emb = nn.Embedding(num_edge_types, 16)

        edge_in_dim = hidden_dim * 2 + num_rbf + 16
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

        if update_coords:
            self.coord_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            # Small initialization keeps early coordinate updates smooth
            nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.05)
            nn.init.zeros_(self.coord_mlp[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        coord_update_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update invariant node embeddings `h` and equivariant 3D positions `pos`."""
        src, dst = edge_index[0], edge_index[1]
        rel_pos = pos[dst] - pos[src]  # (E, 3)
        dist = torch.sqrt(torch.sum(rel_pos ** 2, dim=-1) + 1e-8)  # (E,)

        rbf_feat, env = self.rbf(dist)
        et_feat = self.edge_type_emb(edge_type)
        msg_in = torch.cat([h[src], h[dst], rbf_feat, et_feat], dim=-1)
        m_ij = self.edge_mlp(msg_in) * env  # (E, D)

        # Aggregate messages to destination nodes
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m_ij)
        h_next = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))

        pos_next = pos
        if self.update_coords:
            # Normalized displacement preserves exact SO(3) equivariance
            unit_dir = rel_pos / (dist.unsqueeze(-1) + 1.0)
            weights = torch.tanh(self.coord_mlp(m_ij)) * env  # (E, 1)
            coord_delta = torch.zeros_like(pos)
            coord_delta.index_add_(0, dst, unit_dir * weights)
            if coord_update_mask is not None:
                coord_delta = coord_delta * coord_update_mask.unsqueeze(-1).float()
            pos_next = pos + coord_delta

        return h_next, pos_next


class SE3EquivariantEncoder(nn.Module):
    """Multi-layer SE(3)-equivariant encoder returning invariant node/graph and equivariant coords."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 3,
        num_rbf: int = 24,
        num_edge_types: int = 7,
        cutoff: float = 8.0,
        update_coords: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                SE3EquivariantLayer(
                    hidden_dim=hidden_dim,
                    num_rbf=num_rbf,
                    num_edge_types=num_edge_types,
                    cutoff=cutoff,
                    update_coords=update_coords,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        is_ligand: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (node_embeddings, updated_coords, pooled_ligand_embeddings)."""
        h = self.node_in(x)
        cur_pos = pos
        for layer in self.layers:
            h, cur_pos = layer(
                h, cur_pos, edge_index, edge_type, coord_update_mask=is_ligand
            )

        if batch is None:
            batch = torch.zeros(h.shape[0], dtype=torch.long, device=h.device)
        num_graphs = int(batch.max().item()) + 1 if h.numel() > 0 else 1

        pool_mask = is_ligand.float() if is_ligand is not None else torch.ones(
            h.shape[0], device=h.device
        )
        pooled = torch.zeros((num_graphs, h.shape[1]), device=h.device, dtype=h.dtype)
        counts = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        pooled.index_add_(0, batch, h * pool_mask.unsqueeze(-1))
        counts.index_add_(0, batch, pool_mask.unsqueeze(-1))
        pooled = pooled / torch.clamp(counts, min=1.0)
        return h, cur_pos, pooled
