"""Scalable PyTorch Dataset, batch collation, and leak-free molecular splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.utils.data import Dataset

from .graph_builder import build_complex_graph
from .structures import ProteinPocket


PROPERTY_TARGET_COLS = ["cLogP", "TPSA", "QED", "SA_Score", "Rg", "strain_energy"]


def compute_murcko_scaffold(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES (falls back to input SMILES)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaf if scaf else smiles


def scaffold_split(
    smiles_list: Sequence[str],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Assign 'train', 'val', 'test' labels with zero Bemis-Murcko scaffold overlap."""
    n = len(smiles_list)
    scaf_groups: Dict[str, List[int]] = {}
    for idx, smi in enumerate(smiles_list):
        scaf = compute_murcko_scaffold(smi)
        scaf_groups.setdefault(scaf, []).append(idx)

    # Sort largest scaffold groups first with deterministic tie-breaking
    rng = np.random.default_rng(seed)
    groups = list(scaf_groups.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round(n * val_fraction)))

    labels = np.array(["train"] * n, dtype=object)
    test_count = 0
    val_count = 0
    for grp in groups:
        if test_count < n_test and (test_count + len(grp) <= n_test + 2 or test_count == 0):
            for idx in grp:
                labels[idx] = "test"
            test_count += len(grp)
        elif val_count < n_val and (val_count + len(grp) <= n_val + 2 or val_count == 0):
            for idx in grp:
                labels[idx] = "val"
            val_count += len(grp)
        else:
            for idx in grp:
                labels[idx] = "train"
    return labels


def temporal_split(
    dates: Sequence[Any],
    cutoff: Any,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Strict chronological split: train/val <= cutoff < test with zero time overlap."""
    parsed = pd.to_numeric(pd.Series(dates), errors="coerce")
    if parsed.isna().any():
        parsed = pd.to_datetime(pd.Series(dates))
        cutoff_val = pd.to_datetime(cutoff)
    else:
        cutoff_val = float(cutoff)

    is_test = (parsed > cutoff_val).to_numpy()
    labels = np.array(["train"] * len(dates), dtype=object)
    labels[is_test] = "test"

    train_idx = np.where(~is_test)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(train_idx)
    n_val = max(1, int(round(len(train_idx) * val_fraction))) if len(train_idx) > 4 else 0
    for idx in train_idx[:n_val]:
        labels[idx] = "val"
    return labels


class InSilico3DDataset(Dataset):
    """Disk-cacheable 3D complex graph dataset for multi-task & diffusion training."""

    def __init__(
        self,
        graphs: List[Dict[str, torch.Tensor]],
        potency: np.ndarray,
        properties: np.ndarray,
        interface_scores: np.ndarray,
        compound_ids: Sequence[str],
    ) -> None:
        self.graphs = graphs
        self.potency = torch.tensor(potency, dtype=torch.float32)
        self.properties = torch.tensor(properties, dtype=torch.float32)
        self.interface_scores = torch.tensor(interface_scores, dtype=torch.float32)
        self.compound_ids = list(compound_ids)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {k: v.clone() for k, v in self.graphs[idx].items()}
        item["y_potency"] = self.potency[idx]
        item["y_props"] = self.properties[idx]
        item["y_interface"] = self.interface_scores[idx]
        item["compound_id"] = self.compound_ids[idx]
        return item

    @classmethod
    def from_records(
        cls,
        df: pd.DataFrame,
        mols: Sequence[Chem.Mol],
        pocket: Optional[ProteinPocket] = None,
        cutoff_angstrom: float = 8.0,
        cache_path: Optional[str | Path] = None,
    ) -> "InSilico3DDataset":
        if cache_path is not None and Path(cache_path).exists():
            payload = torch.load(cache_path, weights_only=False)
            return cls(
                graphs=payload["graphs"],
                potency=payload["potency"],
                properties=payload["properties"],
                interface_scores=payload["interface_scores"],
                compound_ids=payload["compound_ids"],
            )

        graphs = [
            build_complex_graph(mol, pocket=pocket, cutoff_angstrom=cutoff_angstrom)
            for mol in mols
        ]
        potency = df["pIC50"].to_numpy(dtype=np.float32)
        props = df[PROPERTY_TARGET_COLS].to_numpy(dtype=np.float32)
        interface_scores = df["PLIF_score"].to_numpy(dtype=np.float32)
        compound_ids = df["compound_id"].astype(str).tolist()

        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "graphs": graphs,
                    "potency": potency,
                    "properties": props,
                    "interface_scores": interface_scores,
                    "compound_ids": compound_ids,
                },
                cache_path,
            )
        return cls(graphs, potency, props, interface_scores, compound_ids)


def collate_3d_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-size 3D complex graphs into a disjoint single batched graph."""
    xs, poss, is_ligs = [], [], []
    edge_indices, edge_types = [], []
    cov_edges, cov_lengths = [], []
    global_feats = []
    batch_idx = []
    y_potency, y_props, y_interface = [], [], []
    compound_ids: List[str] = []

    offset = 0
    for g_idx, item in enumerate(batch):
        n = int(item["num_nodes"].item())
        xs.append(item["x"])
        poss.append(item["pos"])
        is_ligs.append(item["is_ligand"])
        edge_indices.append(item["edge_index"] + offset)
        edge_types.append(item["edge_type"])
        if "global_feat" in item:
            global_feats.append(item["global_feat"])
        if item["covalent_edge_index"].numel() > 0:
            cov_edges.append(item["covalent_edge_index"] + offset)
            cov_lengths.append(item["covalent_bond_lengths"])
        batch_idx.append(torch.full((n,), g_idx, dtype=torch.long))
        y_potency.append(item["y_potency"])
        y_props.append(item["y_props"])
        y_interface.append(item["y_interface"])
        compound_ids.append(item["compound_id"])
        offset += n

    return {
        "x": torch.cat(xs, dim=0),
        "pos": torch.cat(poss, dim=0),
        "is_ligand": torch.cat(is_ligs, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1),
        "edge_type": torch.cat(edge_types, dim=0),
        "covalent_edge_index": (
            torch.cat(cov_edges, dim=1) if cov_edges else torch.zeros((2, 0), dtype=torch.long)
        ),
        "covalent_bond_lengths": (
            torch.cat(cov_lengths, dim=0) if cov_lengths else torch.zeros((0,), dtype=torch.float32)
        ),
        "global_feat": torch.cat(global_feats, dim=0) if global_feats else torch.zeros((len(batch), 136)),
        "batch": torch.cat(batch_idx, dim=0),
        "num_graphs": len(batch),
        "y_potency": torch.stack(y_potency, dim=0),
        "y_props": torch.stack(y_props, dim=0),
        "y_interface": torch.stack(y_interface, dim=0),
        "compound_ids": compound_ids,
    }
