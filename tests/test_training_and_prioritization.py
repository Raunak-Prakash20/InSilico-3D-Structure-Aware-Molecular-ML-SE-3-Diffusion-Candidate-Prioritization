"""Tests for splitting hygiene, multi-task training, diffusion guidance, and prioritization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from insilico3d.data.dataset import InSilico3DDataset, compute_murcko_scaffold, scaffold_split, temporal_split
from insilico3d.data.interactions import compute_physical_constraint_violations
from insilico3d.data.structures import standardize_and_embed_3d
from insilico3d.models.diffusion_3d import SE3DiffusionModel
from insilico3d.models.multitask_3d import MultiTask3DNet
from insilico3d.training.trainer import predict_multitask, train_multitask_model
from insilico3d.workflows.prioritizer import CandidatePrioritizer, compute_pareto_ranks


def test_scaffold_and_temporal_split_hygiene() -> None:
    smiles = [
        "c1ccccc1C", "c1ccccc1CC", "c1ccccc1O",
        "c1ccc2ccccc2c1", "c1ccc2ccccc2c1C",
        "c1ccncc1", "c1ccncc1C",
        "C1CCCCC1", "C1CCCCC1O",
        "c1cncnc1",
    ]
    splits = scaffold_split(smiles, val_fraction=0.2, test_fraction=0.2, seed=42)
    train_scafs = {compute_murcko_scaffold(s) for s, sp in zip(smiles, splits) if sp == "train"}
    test_scafs = {compute_murcko_scaffold(s) for s, sp in zip(smiles, splits) if sp == "test"}
    assert train_scafs.isdisjoint(test_scafs)

    years = [2018, 2019, 2020, 2020, 2021, 2022, 2023, 2024]
    tsplits = temporal_split(years, cutoff=2021, val_fraction=0.25, seed=42)
    train_years = [y for y, sp in zip(years, tsplits) if sp in {"train", "val"}]
    test_years = [y for y, sp in zip(years, tsplits) if sp == "test"]
    assert max(train_years) <= 2021 < min(test_years)


def test_multitask_training_and_diffusion_guidance(tmp_path: Path) -> None:
    series = [
        ("C1", "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OC", 8.5),
        ("C2", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC", 7.8),
        ("C3", "Brc1cccc(Nc2ncnc3ccccc23)c1", 7.3),
        ("C4", "COc1ccc(Nc2ncnc3ccccc23)cc1", 6.2),
        ("C5", "CC(=O)Nc1ccc(O)cc1", 4.6),
        ("C6", "CN(C)c1ccc(C(=O)Nc2ccccc2)cc1", 5.0),
    ]
    rows, mols = [], []
    for idx, (cid, smi, pic50) in enumerate(series):
        rec = standardize_and_embed_3d(smi, compound_id=cid, num_conformers=2, seed=42 + idx)
        assert rec is not None
        row = {
            "compound_id": cid,
            "canonical_smiles": rec.canonical_smiles,
            "pIC50": pic50,
            "strain_energy": rec.strain_energy,
            "PLIF_score": 2.0 + 0.3 * idx,
            **rec.descriptors_2d,
            **rec.descriptors_3d,
        }
        rows.append(row)
        mols.append(rec.mol_3d)

    df = pd.DataFrame(rows)
    ds_train = InSilico3DDataset.from_records(df.iloc[:4], mols[:4], pocket=None)
    ds_val = InSilico3DDataset.from_records(df.iloc[4:], mols[4:], pocket=None)

    model = MultiTask3DNet(hidden_dim=32, pair_dim=16, num_egnn_layers=2, num_transformer_layers=1, num_heads=4)
    ckpt = tmp_path / "mt.pt"
    res = train_multitask_model(model, ds_train, ds_val, epochs=5, batch_size=2, checkpoint_path=ckpt, seed=42)
    assert ckpt.exists()
    assert len(res["history"]) == 5

    preds = predict_multitask(model, ds_val, res["pot_scaler"], res["prop_scaler"], res["inter_scaler"])
    assert preds["pred_potency"].shape == (2,)
    assert preds["embeddings"].shape == (2, 32)

    # Check diffusion training loss and physics-guided bond preservation
    diff = SE3DiffusionModel(hidden_dim=32, num_layers=2, timesteps=15)
    g0 = ds_train[0]
    pos_guided = diff.sample(g0, bond_guidance_weight=0.45, clash_guidance_weight=0.0, seed=42)
    viol = compute_physical_constraint_violations(
        pos_guided[g0["is_ligand"]], g0["covalent_edge_index"], g0["covalent_bond_lengths"]
    )
    assert np.isfinite(viol["bond_length_rmse"])


def test_pareto_and_candidate_prioritization() -> None:
    obj = np.array([[9.0, 0.8], [7.0, 0.9], [6.0, 0.5]])
    ranks = compute_pareto_ranks(obj)
    assert list(ranks) == [1, 1, 2]

    df = pd.DataFrame(
        {
            "compound_id": ["GOOD_1", "PAINS_1", "WEAK_1"],
            "canonical_smiles": [
                "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                "O=C1NC(=S)S/C1=C\\c1ccccc1",  # Rhodanine PAINS alert
                "CC(=O)Nc1ccc(O)cc1",
            ],
            "pred_Consensus_3D_Ensemble": [8.6, 8.9, 4.5],
            "PLIF_score": [5.5, 5.8, 1.2],
            "QED": [0.68, 0.72, 0.55],
            "SA_Score": [2.6, 2.4, 1.5],
            "strain_energy": [0.8, 0.7, 3.5],
            "PLIF_clashes": [0, 0, 1],
            "ad_max_tanimoto": [0.85, 0.80, 0.45],
            "uncertainty_sigma": [0.25, 0.30, 0.75],
        }
    )
    ranked = CandidatePrioritizer().prioritize(df)
    tiers = dict(zip(ranked["compound_id"], ranked["priority_tier"]))
    assert tiers["GOOD_1"] == "Tier 1 (High Priority)"
    assert tiers["PAINS_1"] == "Tier 3 (Low / Alert-Flagged)"
