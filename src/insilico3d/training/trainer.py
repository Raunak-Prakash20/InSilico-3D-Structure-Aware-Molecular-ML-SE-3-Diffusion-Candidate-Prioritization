"""Scalable PyTorch training loops with AMP, DDP hooks, and multi-task uncertainty loss."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import InSilico3DDataset, collate_3d_batch
from ..data.interactions import compute_physical_constraint_violations
from ..models.diffusion_3d import SE3DiffusionModel
from ..models.multitask_3d import MultiTask3DNet


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_distributed_if_needed() -> Tuple[bool, int, torch.device]:
    """Initialize PyTorch DDP when launched under torchrun; otherwise return local device."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        return True, local_rank, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, device


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


class StandardScalerTensor(nn.Module):
    """Differentiable target scaler stored cleanly inside model checkpoints."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, y: torch.Tensor) -> None:
        self.mean.copy_(y.mean(dim=0))
        std = y.std(dim=0, unbiased=False)
        self.std.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean) / self.std

    def inverse_transform(self, y_norm: torch.Tensor) -> torch.Tensor:
        return y_norm * self.std + self.mean


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def compute_multitask_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    pot_scaler: StandardScalerTensor,
    prop_scaler: StandardScalerTensor,
    inter_scaler: StandardScalerTensor,
    task_log_vars: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Kendall homoscedastic multi-task loss across standardized potency, properties, and interface."""
    y_pot_norm = pot_scaler.transform(batch["y_potency"].unsqueeze(-1)).squeeze(-1)
    pot_mu = outputs["potency_pred"]
    pot_lv = outputs["potency_logvar"]
    # Hybrid MSE + Gaussian aleatoric NLL prevents variance inflation from damping potency gradients
    mse_pot = torch.mean((y_pot_norm - pot_mu) ** 2)
    nll_pot = 0.5 * torch.mean(torch.exp(-pot_lv) * (y_pot_norm - pot_mu) ** 2 + pot_lv)
    loss_pot = 0.7 * mse_pot + 0.3 * nll_pot

    y_prop_norm = prop_scaler.transform(batch["y_props"])
    loss_prop = torch.mean((outputs["prop_pred"] - y_prop_norm) ** 2)

    y_int_norm = inter_scaler.transform(batch["y_interface"].unsqueeze(-1)).squeeze(-1)
    loss_int = torch.mean((outputs["interface_pred"] - y_int_norm) ** 2)

    lv = torch.clamp(task_log_vars, min=-2.0, max=2.0)
    total = (
        1.25 * torch.exp(-lv[0]) * loss_pot
        + 0.40 * torch.exp(-lv[1]) * loss_prop
        + 0.40 * torch.exp(-lv[2]) * loss_int
        + 0.35 * lv.sum()
    )
    metrics = {
        "loss_total": float(total.item()),
        "loss_potency": float(loss_pot.item()),
        "loss_props": float(loss_prop.item()),
        "loss_interface": float(loss_int.item()),
    }
    return total, metrics


def train_multitask_model(
    model: MultiTask3DNet,
    train_ds: InSilico3DDataset,
    val_ds: InSilico3DDataset,
    epochs: int = 45,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    use_amp: bool = False,
    checkpoint_path: Optional[str | Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train MultiTask3DNet with target scaling, cosine annealing, and validation checkpointing."""
    set_seed(seed)
    is_ddp, _, device = init_distributed_if_needed()
    model = model.to(device)

    pot_scaler = StandardScalerTensor(1).to(device)
    pot_scaler.fit(train_ds.potency.unsqueeze(-1).to(device))
    prop_scaler = StandardScalerTensor(train_ds.properties.shape[1]).to(device)
    prop_scaler.fit(train_ds.properties.to(device))
    inter_scaler = StandardScalerTensor(1).to(device)
    inter_scaler.fit(train_ds.interface_scores.unsqueeze(-1).to(device))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_3d_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_3d_batch
    )

    if is_ddp:
        ddp_model: nn.Module = nn.parallel.DistributedDataParallel(model)
    else:
        ddp_model = model

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_rmse = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        ddp_model.train()
        train_losses: List[float] = []
        for raw_batch in train_loader:
            b = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out = ddp_model(
                    x=b["x"],
                    pos=b["pos"],
                    edge_index=b["edge_index"],
                    edge_type=b["edge_type"],
                    batch=b["batch"],
                    is_ligand=b["is_ligand"],
                    num_graphs=b["num_graphs"],
                    global_feat=b.get("global_feat"),
                )
                base_mod = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                loss, _ = compute_multitask_loss(
                    out, b, pot_scaler, prop_scaler, inter_scaler, base_mod.task_log_vars
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        scheduler.step()

        # Validation pass
        ddp_model.eval()
        val_losses: List[float] = []
        val_preds, val_trues = [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                b = _move_batch(raw_batch, device)
                out = ddp_model(
                    x=b["x"],
                    pos=b["pos"],
                    edge_index=b["edge_index"],
                    edge_type=b["edge_type"],
                    batch=b["batch"],
                    is_ligand=b["is_ligand"],
                    num_graphs=b["num_graphs"],
                    global_feat=b.get("global_feat"),
                )
                base_mod = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                vloss, _ = compute_multitask_loss(
                    out, b, pot_scaler, prop_scaler, inter_scaler, base_mod.task_log_vars
                )
                val_losses.append(float(vloss.item()))
                vp_unscaled = pot_scaler.inverse_transform(out["potency_pred"].unsqueeze(-1)).squeeze(-1)
                val_preds.append(vp_unscaled.cpu())
                val_trues.append(b["y_potency"].cpu())

        vp = torch.cat(val_preds) if val_preds else torch.zeros(1)
        vt = torch.cat(val_trues) if val_trues else torch.zeros(1)
        val_rmse = float(torch.sqrt(torch.mean((vp - vt) ** 2)).item())
        rec = {
            "epoch": float(epoch),
            "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
            "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
            "val_potency_rmse": val_rmse,
        }
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[MultiTask3D] Epoch {epoch:02d}/{epochs} | "
                f"train_loss={rec['train_loss']:.4f} | val_rmse={val_rmse:.4f}",
                flush=True,
            )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            base_mod = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
            best_state = {
                "model_state": {k: v.cpu().clone() for k, v in base_mod.state_dict().items()},
                "pot_scaler": {k: v.cpu().clone() for k, v in pot_scaler.state_dict().items()},
                "prop_scaler": {k: v.cpu().clone() for k, v in prop_scaler.state_dict().items()},
                "inter_scaler": {k: v.cpu().clone() for k, v in inter_scaler.state_dict().items()},
                "best_val_rmse": best_val_rmse,
                "epoch": epoch,
            }

    if best_state is not None:
        model.load_state_dict(best_state["model_state"])
        pot_scaler.load_state_dict(best_state["pot_scaler"])
        prop_scaler.load_state_dict(best_state["prop_scaler"])
        inter_scaler.load_state_dict(best_state["inter_scaler"])
        if checkpoint_path is not None:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, checkpoint_path)

    return {
        "history": history,
        "best_val_rmse": best_val_rmse,
        "pot_scaler": pot_scaler.cpu(),
        "prop_scaler": prop_scaler.cpu(),
        "inter_scaler": inter_scaler.cpu(),
    }


@torch.no_grad()
def predict_multitask(
    model: MultiTask3DNet,
    dataset: InSilico3DDataset,
    pot_scaler: StandardScalerTensor,
    prop_scaler: StandardScalerTensor,
    inter_scaler: StandardScalerTensor,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Run inference over a 3D dataset returning potency, uncertainty, props, interface, and embeddings."""
    device = next(model.parameters()).device
    pot_scaler = pot_scaler.to(device)
    prop_scaler = prop_scaler.to(device)
    inter_scaler = inter_scaler.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_3d_batch)

    model.eval()
    pot_preds, pot_sigmas, prop_preds, inter_preds, embeddings = [], [], [], [], []
    for raw_batch in loader:
        b = _move_batch(raw_batch, device)
        out = model(
            x=b["x"],
            pos=b["pos"],
            edge_index=b["edge_index"],
            edge_type=b["edge_type"],
            batch=b["batch"],
            is_ligand=b["is_ligand"],
            num_graphs=b["num_graphs"],
            global_feat=b.get("global_feat"),
        )
        pot_unscaled = pot_scaler.inverse_transform(out["potency_pred"].unsqueeze(-1)).squeeze(-1)
        pot_preds.append(pot_unscaled.cpu().numpy())
        pot_sigmas.append((torch.exp(0.5 * out["potency_logvar"]) * pot_scaler.std.squeeze()).cpu().numpy())
        prop_preds.append(prop_scaler.inverse_transform(out["prop_pred"]).cpu().numpy())
        int_unscaled = inter_scaler.inverse_transform(out["interface_pred"].unsqueeze(-1)).squeeze(-1)
        inter_preds.append(int_unscaled.cpu().numpy())
        embeddings.append(out["embedding"].cpu().numpy())

    return {
        "pred_potency": np.concatenate(pot_preds, axis=0),
        "uncertainty_sigma": np.concatenate(pot_sigmas, axis=0),
        "pred_props": np.concatenate(prop_preds, axis=0),
        "pred_interface": np.concatenate(inter_preds, axis=0),
        "embeddings": np.concatenate(embeddings, axis=0),
    }


def train_diffusion_model(
    model: SE3DiffusionModel,
    train_ds: InSilico3DDataset,
    val_ds: InSilico3DDataset,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    bond_guidance_weight: float = 0.25,
    clash_guidance_weight: float = 0.35,
    checkpoint_path: Optional[str | Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train SE3DiffusionModel and benchmark unconstrained vs. physics-guided 3D generation."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_3d_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses: List[float] = []
        for raw_batch in loader:
            b = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        ep_loss = float(np.mean(losses))
        history.append({"epoch": float(epoch), "diffusion_loss": ep_loss})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[SE3Diffusion] Epoch {epoch:02d}/{epochs} | loss={ep_loss:.4f}", flush=True)

    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": model.state_dict()}, checkpoint_path)

    # Evaluate physical validity on up to 12 held-out validation structures:
    # compare unconstrained vs. physics-guided reverse sampling
    model.eval()
    eval_n = min(len(val_ds), 12)
    unconstrained_metrics: List[Dict[str, float]] = []
    guided_metrics: List[Dict[str, float]] = []
    for idx in range(eval_n):
        g = _move_batch(val_ds[idx], device)
        is_lig = g["is_ligand"]
        cov_e = g["covalent_edge_index"]
        cov_l = g["covalent_bond_lengths"]
        pkt_pos = g["pos"][~is_lig] if (~is_lig).any() else None

        pos_free = model.sample(g, bond_guidance_weight=0.0, clash_guidance_weight=0.0, seed=seed + idx)
        unconstrained_metrics.append(
            compute_physical_constraint_violations(pos_free[is_lig], cov_e, cov_l, pkt_pos)
        )

        pos_guided = model.sample(
            g,
            bond_guidance_weight=bond_guidance_weight,
            clash_guidance_weight=clash_guidance_weight,
            seed=seed + idx,
        )
        guided_metrics.append(
            compute_physical_constraint_violations(pos_guided[is_lig], cov_e, cov_l, pkt_pos)
        )

    def _avg(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {"bond_length_rmse": 0.0, "bond_violation_rate": 0.0, "intra_clashes": 0.0, "inter_clashes": 0.0}
        return {k: float(np.mean([m[k] for m in items])) for k in items[0]}

    return {
        "history": history,
        "unconstrained_eval": _avg(unconstrained_metrics),
        "guided_eval": _avg(guided_metrics),
    }
