"""Multi-task 3D structure & interaction predictor combining SE(3) EGNN, Transformer, and invariant context."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .egnn import SE3EquivariantEncoder
from .geometric_transformer import GeometricGraphTransformer


class MultiTask3DNet(nn.Module):
    """Jointly predicts binding potency, physicochemical/3D properties, PLIF score, and uncertainty."""

    def __init__(
        self,
        in_dim: int = 24,
        hidden_dim: int = 96,
        pair_dim: int = 32,
        num_egnn_layers: int = 3,
        num_transformer_layers: int = 2,
        num_heads: int = 4,
        num_rbf: int = 24,
        cutoff: float = 8.0,
        num_properties: int = 6,
        global_feat_dim: int = 136,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.global_feat_dim = global_feat_dim
        self.egnn = SE3EquivariantEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_egnn_layers,
            num_rbf=num_rbf,
            cutoff=cutoff,
            update_coords=True,
            dropout=dropout,
        )
        self.transformer = GeometricGraphTransformer(
            hidden_dim=hidden_dim,
            pair_dim=pair_dim,
            num_layers=num_transformer_layers,
            num_heads=num_heads,
            num_rbf=num_rbf,
            cutoff=cutoff,
            dropout=dropout,
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        joint_dim = hidden_dim * 3 + pair_dim
        self.fusion = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Task heads
        self.potency_head = nn.Linear(hidden_dim, 2)  # [mean, log_var]
        self.property_head = nn.Linear(hidden_dim, num_properties)
        self.interface_head = nn.Sequential(
            nn.Linear(pair_dim + hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Homoscedastic task uncertainty weights (potency, properties, interface)
        self.task_log_vars = nn.Parameter(torch.zeros(3))

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor,
        is_ligand: torch.Tensor,
        num_graphs: Optional[int] = None,
        global_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run SE(3)-equivariant encoding + pairwise geometric attention + invariant context fusion."""
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        h_egnn, pos_refined, pool_egnn = self.egnn(
            x=x,
            pos=pos,
            edge_index=edge_index,
            edge_type=edge_type,
            batch=batch,
            is_ligand=is_ligand,
        )
        _, _, pool_trans, pool_inter, _ = self.transformer(
            h_nodes=h_egnn,
            pos=pos_refined,
            is_ligand=is_ligand,
            batch=batch,
            num_graphs=num_graphs,
        )

        if global_feat is None:
            global_feat = torch.zeros(
                (num_graphs, self.global_feat_dim), device=x.device, dtype=x.dtype
            )
        pool_global = self.global_proj(global_feat)

        embedding = self.fusion(torch.cat([pool_egnn, pool_trans, pool_inter, pool_global], dim=-1))
        pot_out = self.potency_head(embedding)
        potency_pred = pot_out[:, 0]
        potency_logvar = torch.clamp(pot_out[:, 1], min=-2.0, max=1.5)
        prop_pred = self.property_head(embedding)
        inter_pred = self.interface_head(torch.cat([pool_inter, embedding], dim=-1)).squeeze(-1)

        return {
            "potency_pred": potency_pred,
            "potency_logvar": potency_logvar,
            "prop_pred": prop_pred,
            "interface_pred": inter_pred,
            "embedding": embedding,
            "pos_refined": pos_refined,
        }
