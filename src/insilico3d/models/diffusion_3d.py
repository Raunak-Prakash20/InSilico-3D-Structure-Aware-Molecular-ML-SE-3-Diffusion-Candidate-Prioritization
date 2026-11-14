"""Constraint-aware SE(3)-equivariant 3D molecular coordinate diffusion model."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .egnn import GaussianRBF


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.999)


def _compute_reference_center(
    coords: torch.Tensor, batch: torch.Tensor, is_ligand: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Return per-graph center (pocket centroid when present, else ligand CoM)."""
    has_pocket = ~is_ligand
    centers = torch.zeros((num_graphs, 3), device=coords.device, dtype=coords.dtype)
    for g in range(num_graphs):
        g_mask = batch == g
        pkt_mask = g_mask & has_pocket
        if pkt_mask.any():
            centers[g] = coords[pkt_mask].mean(dim=0)
        else:
            lig_mask = g_mask & is_ligand
            if lig_mask.any():
                centers[g] = coords[lig_mask].mean(dim=0)
    return centers


def subtract_ligand_com(
    coords: torch.Tensor, batch: torch.Tensor, is_ligand: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Project ligand coordinates onto the zero center-of-mass (zero-CoM) subspace."""
    out = coords.clone()
    lig_f = is_ligand.float().unsqueeze(-1)
    sums = torch.zeros((num_graphs, 3), device=coords.device, dtype=coords.dtype)
    counts = torch.zeros((num_graphs, 1), device=coords.device, dtype=coords.dtype)
    sums.index_add_(0, batch, coords * lig_f)
    counts.index_add_(0, batch, lig_f)
    means = sums / torch.clamp(counts, min=1.0)
    out[is_ligand] = coords[is_ligand] - means[batch[is_ligand]]
    return out


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class EquivariantScoreLayer(nn.Module):
    """SE(3)-equivariant denoising message passing block."""

    def __init__(self, hidden_dim: int, num_rbf: int = 24, cutoff: float = 8.0) -> None:
        super().__init__()
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.edge_type_emb = nn.Embedding(7, 12)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_rbf + 12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.disp_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.xavier_uniform_(self.disp_mlp[-1].weight, gain=0.05)
        nn.init.zeros_(self.disp_mlp[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        is_ligand: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        rel = pos[dst] - pos[src]
        dist = torch.sqrt(torch.sum(rel ** 2, dim=-1) + 1e-8)
        rbf_feat, env = self.rbf(dist)
        et = self.edge_type_emb(edge_type)
        m_ij = self.edge_mlp(torch.cat([h[src], h[dst], rbf_feat, et], dim=-1)) * env

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m_ij)
        h_next = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))

        unit_dir = rel / (dist.unsqueeze(-1) + 1.0)
        delta = torch.zeros_like(pos)
        delta.index_add_(0, dst, unit_dir * torch.tanh(self.disp_mlp(m_ij)) * env)
        delta = delta * is_ligand.float().unsqueeze(-1)
        return h_next, pos + delta


class SE3DiffusionModel(nn.Module):
    """SE(3)-equivariant DDPM for 3D ligand generation with bond & clash physical guidance."""

    def __init__(
        self,
        in_dim: int = 24,
        hidden_dim: int = 64,
        num_layers: int = 3,
        timesteps: int = 50,
        cutoff: float = 8.0,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        betas = _cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Posterior mean coefficients: mu_t = c1 * x0_hat + c2 * x_t
        post_c1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-8)
        post_c2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod + 1e-8)
        post_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-8)
        self.register_buffer("post_c1", post_c1)
        self.register_buffer("post_c2", post_c2)
        self.register_buffer("post_std", torch.sqrt(torch.clamp(post_var, min=1e-6)))

        self.time_emb = SinusoidalTimeEmb(hidden_dim)
        self.node_in = nn.Sequential(
            nn.Linear(in_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [EquivariantScoreLayer(hidden_dim=hidden_dim, cutoff=cutoff) for _ in range(num_layers)]
        )

    def predict_noise(
        self,
        x: torch.Tensor,
        pos_t: torch.Tensor,
        t_per_node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: torch.Tensor,
        is_ligand: torch.Tensor,
        num_graphs: Optional[int] = None,
    ) -> torch.Tensor:
        """Predict SE(3)-equivariant coordinate noise in the zero-CoM ligand subspace."""
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        t_feat = self.time_emb(t_per_node)
        h = self.node_in(torch.cat([x, t_feat], dim=-1))
        pos_cur = pos_t
        for layer in self.layers:
            h, pos_cur = layer(h, pos_cur, edge_index, edge_type, is_ligand)

        eps_hat = pos_cur - pos_t
        eps_hat = subtract_ligand_com(eps_hat, batch, is_ligand, num_graphs)
        eps_hat = eps_hat * is_ligand.float().unsqueeze(-1)
        return eps_hat

    def training_loss(self, batch_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute denoising score-matching MSE loss in pocket/CoM-centered frame."""
        x = batch_data["x"]
        pos_raw = batch_data["pos"]
        edge_index = batch_data["edge_index"]
        edge_type = batch_data["edge_type"]
        batch = batch_data["batch"]
        is_ligand = batch_data["is_ligand"]
        num_graphs = int(batch_data["num_graphs"])

        # Center each complex around its pocket centroid (or ligand CoM) so x_0 ~ O(1..5 Å)
        centers = _compute_reference_center(pos_raw, batch, is_ligand, num_graphs)
        pos_0 = pos_raw - centers[batch]

        t_graph = torch.randint(0, self.timesteps, (num_graphs,), device=x.device)
        t_node = t_graph[batch]

        raw_noise = torch.randn_like(pos_0) * is_ligand.float().unsqueeze(-1)
        eps = subtract_ligand_com(raw_noise, batch, is_ligand, num_graphs)

        sqrt_a = self.sqrt_alphas_cumprod[t_node].unsqueeze(-1)
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod[t_node].unsqueeze(-1)
        pos_t = pos_0.clone()
        pos_t[is_ligand] = sqrt_a[is_ligand] * pos_0[is_ligand] + sqrt_1ma[is_ligand] * eps[is_ligand]

        eps_hat = self.predict_noise(
            x, pos_t, t_node, edge_index, edge_type, batch, is_ligand, num_graphs
        )
        return torch.mean((eps_hat[is_ligand] - eps[is_ligand]) ** 2)

    @staticmethod
    def _physical_guidance_grad(
        pos: torch.Tensor,
        is_ligand: torch.Tensor,
        cov_edges: torch.Tensor,
        target_bond_lengths: torch.Tensor,
        bond_weight: float,
        clash_weight: float,
        min_intra_dist: float = 1.95,
        min_inter_dist: float = 2.40,
    ) -> torch.Tensor:
        """Compute analytical gradient of bond-length, intra-repulsion, and pocket-clash energy."""
        grad = torch.zeros_like(pos)
        if cov_edges.numel() > 0 and bond_weight > 0.0:
            src, dst = cov_edges[0], cov_edges[1]
            diff = pos[src] - pos[dst]
            dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-8)
            err = dist - target_bond_lengths
            dir_vec = diff / dist.unsqueeze(-1)
            bond_g = 2.0 * bond_weight * err.unsqueeze(-1) * dir_vec
            grad.index_add_(0, src, bond_g)
            grad.index_add_(0, dst, -bond_g)

            # Intramolecular non-bonded repulsion prevents ligand atom collapse
            lig_idx = torch.where(is_ligand)[0]
            n_l = lig_idx.numel()
            if n_l > 1:
                pos_l = pos[lig_idx]
                diff_ll = pos_l.unsqueeze(1) - pos_l.unsqueeze(0)
                dist_ll = torch.sqrt(torch.sum(diff_ll ** 2, dim=-1) + 1e-8)
                nonbonded = ~torch.eye(n_l, device=pos.device, dtype=torch.bool)
                # Map global covalent edges to local ligand indices
                cov_local_src = cov_edges[0]
                cov_local_dst = cov_edges[1]
                valid_cov = (cov_local_src < n_l) & (cov_local_dst < n_l)
                if valid_cov.any():
                    nonbonded[cov_local_src[valid_cov], cov_local_dst[valid_cov]] = False
                    nonbonded[cov_local_dst[valid_cov], cov_local_src[valid_cov]] = False
                intra_ov = torch.clamp(min_intra_dist - dist_ll, min=0.0) * nonbonded.float()
                intra_g = -2.0 * max(bond_weight, clash_weight) * (intra_ov / dist_ll).unsqueeze(-1) * diff_ll
                grad[lig_idx] = grad[lig_idx] + intra_g.sum(dim=1)

        if (~is_ligand).any() and clash_weight > 0.0:
            lig_idx = torch.where(is_ligand)[0]
            pkt_idx = torch.where(~is_ligand)[0]
            diff_lp = pos[lig_idx].unsqueeze(1) - pos[pkt_idx].unsqueeze(0)
            dist_lp = torch.sqrt(torch.sum(diff_lp ** 2, dim=-1) + 1e-8)
            overlap = torch.clamp(min_inter_dist - dist_lp, min=0.0)
            rep_grad = -2.0 * clash_weight * (overlap / dist_lp).unsqueeze(-1) * diff_lp
            grad[lig_idx] = grad[lig_idx] + rep_grad.sum(dim=1)

        grad = grad * is_ligand.float().unsqueeze(-1)
        return torch.clamp(grad, min=-0.5, max=0.5)

    @torch.no_grad()
    def sample(
        self,
        graph: Dict[str, torch.Tensor],
        bond_guidance_weight: float = 0.25,
        clash_guidance_weight: float = 0.35,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate constrained 3D ligand coordinates via physics-guided reverse DDPM."""
        gen = torch.Generator(device=graph["x"].device).manual_seed(seed) if seed is not None else None

        x = graph["x"]
        pos_raw = graph["pos"]
        edge_index = graph["edge_index"]
        edge_type = graph["edge_type"]
        is_ligand = graph["is_ligand"]
        cov_edges = graph["covalent_edge_index"]
        cov_lengths = graph["covalent_bond_lengths"]
        n_total = x.shape[0]
        batch = torch.zeros(n_total, dtype=torch.long, device=x.device)

        centers = _compute_reference_center(pos_raw, batch, is_ligand, 1)
        pos_centered = pos_raw - centers[batch]

        pos_t = pos_centered.clone()
        init_noise = torch.randn(pos_raw.shape, generator=gen, device=x.device, dtype=pos_raw.dtype)
        init_noise = subtract_ligand_com(init_noise, batch, is_ligand, 1)
        pos_t[is_ligand] = init_noise[is_ligand] * 2.0

        for step in reversed(range(self.timesteps)):
            t_node = torch.full((n_total,), step, dtype=torch.long, device=x.device)
            eps_hat = self.predict_noise(
                x, pos_t, t_node, edge_index, edge_type, batch, is_ligand, 1
            )

            sqrt_a_bar = self.sqrt_alphas_cumprod[step]
            sqrt_1ma_bar = self.sqrt_one_minus_alphas_cumprod[step]
            x0_hat = (pos_t[is_ligand] - sqrt_1ma_bar * eps_hat[is_ligand]) / torch.clamp(sqrt_a_bar, min=1e-4)
            x0_hat = torch.clamp(x0_hat, min=-12.0, max=12.0)

            mean_lig = self.post_c1[step] * x0_hat + self.post_c2[step] * pos_t[is_ligand]
            if step > 0:
                z = torch.randn(pos_t.shape, generator=gen, device=x.device, dtype=pos_t.dtype)
                z = subtract_ligand_com(z, batch, is_ligand, 1)
                pos_t[is_ligand] = mean_lig + self.post_std[step] * z[is_ligand]
            else:
                pos_t[is_ligand] = mean_lig

            # Apply physics-guided covalent bond, intra-repulsion, and pocket clash correction
            n_phys = 8 if step < 6 else 1
            for _ in range(n_phys):
                phys_grad = self._physical_guidance_grad(
                    pos_t,
                    is_ligand,
                    cov_edges,
                    cov_lengths,
                    bond_weight=bond_guidance_weight,
                    clash_weight=clash_guidance_weight,
                )
                pos_t[is_ligand] = pos_t[is_ligand] - phys_grad[is_ligand]

        return pos_t + centers[batch]
