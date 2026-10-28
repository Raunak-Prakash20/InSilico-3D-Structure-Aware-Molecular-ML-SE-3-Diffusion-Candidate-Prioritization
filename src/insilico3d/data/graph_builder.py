"""Convert 3D molecules and receptor pockets into geometric graph tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors

from .structures import ProteinPocket

ELEMENTS_LIST = ["C", "N", "O", "S", "F", "CL", "BR", "P", "I"]
NODE_FEAT_DIM = 24
NUM_EDGE_TYPES = 7
GLOBAL_FEAT_DIM = 136
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)


def _compute_invariant_global_feat(mol: Chem.Mol) -> np.ndarray:
    """Compute 136-d SE(3)-invariant ligand feature vector (128-bit Morgan + 8 phys descriptors)."""
    fp = _MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
    phys = np.array(
        [
            Descriptors.MolWt(mol) / 500.0,
            Crippen.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 150.0,
            Lipinski.NumHDonors(mol) / 5.0,
            Lipinski.NumHAcceptors(mol) / 10.0,
            Lipinski.NumRotatableBonds(mol) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(mol) / 5.0,
            QED.qed(mol),
        ],
        dtype=np.float32,
    )
    return np.concatenate([fp, phys], axis=0)[None, :]


def _element_one_hot(symbol: str) -> List[float]:
    sym = symbol.strip().upper()
    vec = [0.0] * (len(ELEMENTS_LIST) + 1)
    if sym in ELEMENTS_LIST:
        vec[ELEMENTS_LIST.index(sym)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def _featurize_ligand_atoms(mol: Chem.Mol) -> np.ndarray:
    """Featurize heavy ligand atoms into shape (N_l, 24)."""
    feats = np.zeros((mol.GetNumAtoms(), NODE_FEAT_DIM), dtype=np.float32)
    hyb_map = {
        Chem.HybridizationType.SP: 0,
        Chem.HybridizationType.SP2: 1,
        Chem.HybridizationType.SP3: 2,
    }
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol().upper()
        oh = _element_one_hot(sym)
        feats[i, 0:10] = oh
        feats[i, 10] = atom.GetAtomicNum() / 20.0
        feats[i, 11] = min(atom.GetDegree(), 4) / 4.0
        feats[i, 12] = float(atom.GetFormalCharge())
        hyb_idx = hyb_map.get(atom.GetHybridization(), 3)
        feats[i, 13 + hyb_idx] = 1.0
        feats[i, 17] = 1.0 if atom.GetIsAromatic() else 0.0
        feats[i, 18] = 1.0 if atom.IsInRing() else 0.0
        feats[i, 19] = 1.0 if (sym in {"N", "O"} and atom.GetTotalNumHs() > 0) else 0.0
        feats[i, 20] = 1.0 if sym in {"N", "O", "S"} else 0.0
        feats[i, 21] = 1.0 if sym == "C" else 0.0
        feats[i, 22] = 1.0  # is_ligand
        feats[i, 23] = 0.0  # is_pocket
    return feats


def _featurize_pocket_atoms(pocket: ProteinPocket) -> np.ndarray:
    """Featurize protein pocket heavy atoms into shape (N_p, 24)."""
    n_p = pocket.num_atoms
    feats = np.zeros((n_p, NODE_FEAT_DIM), dtype=np.float32)
    roles = pocket.atom_roles()  # [HBD, HBA, aromatic, hydrophobic, charged]
    elem_num = {"C": 6.0, "N": 7.0, "O": 8.0, "S": 16.0, "P": 15.0}
    for i, elem in enumerate(pocket.elements):
        e = elem.upper()
        feats[i, 0:10] = _element_one_hot(e)
        feats[i, 10] = elem_num.get(e, 6.0) / 20.0
        feats[i, 11] = 0.5
        feats[i, 12] = 0.0
        feats[i, 14] = 1.0  # approximate SP2/peptide backbone hybridization
        feats[i, 17] = float(roles[i, 2])
        feats[i, 18] = float(roles[i, 2])
        feats[i, 19] = float(roles[i, 0])  # HBD
        feats[i, 20] = float(roles[i, 1])  # HBA
        feats[i, 21] = float(roles[i, 3])  # hydrophobic
        feats[i, 22] = 0.0  # is_ligand
        feats[i, 23] = 1.0  # is_pocket
    return feats


def build_complex_graph(
    ligand_mol: Chem.Mol,
    pocket: Optional[ProteinPocket] = None,
    cutoff_angstrom: float = 6.0,
    pocket_cutoff_angstrom: float = 4.0,
    max_pocket_atoms: int = 48,
) -> Dict[str, torch.Tensor]:
    """Build a 3D PyTorch graph dictionary for a ligand or protein-ligand complex."""
    heavy_lig = Chem.RemoveHs(ligand_mol)
    if heavy_lig.GetNumConformers() == 0:
        raise ValueError("Ligand molecule requires 3D conformer coordinates.")

    lig_coords = np.asarray(heavy_lig.GetConformer(0).GetPositions(), dtype=np.float32)
    lig_feats = _featurize_ligand_atoms(heavy_lig)
    n_lig = heavy_lig.GetNumAtoms()

    # Extract ligand covalent bonds and equilibrium distances
    cov_src: List[int] = []
    cov_dst: List[int] = []
    cov_types: List[int] = []
    cov_lengths: List[float] = []
    bond_type_map = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    cov_pair_set: set[Tuple[int, int]] = set()
    for bond in heavy_lig.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = bond_type_map.get(bond.GetBondType(), 0)
        blen = float(np.linalg.norm(lig_coords[u] - lig_coords[v]))
        for a, b in ((u, v), (v, u)):
            cov_src.append(a)
            cov_dst.append(b)
            cov_types.append(btype)
            cov_lengths.append(blen)
            cov_pair_set.add((a, b))

    if pocket is not None and pocket.num_atoms > 0:
        # Sub-select nearest pocket heavy atoms around the ligand to keep 3D graphs compact
        dists_lp = np.linalg.norm(
            pocket.coords[:, None, :] - lig_coords[None, :, :], axis=-1
        ).min(axis=1)
        keep_idx = np.where(dists_lp <= cutoff_angstrom)[0]
        if len(keep_idx) < 12:
            keep_idx = np.argsort(dists_lp)[: min(24, pocket.num_atoms)]
        elif len(keep_idx) > max_pocket_atoms:
            keep_idx = keep_idx[np.argsort(dists_lp[keep_idx])[:max_pocket_atoms]]
        p_coords = pocket.coords[keep_idx]
        p_feats = _featurize_pocket_atoms(pocket)[keep_idx]
        all_coords = np.concatenate([lig_coords, p_coords], axis=0)
        all_feats = np.concatenate([lig_feats, p_feats], axis=0)
        is_ligand = np.concatenate(
            [np.ones(n_lig, dtype=bool), np.zeros(len(keep_idx), dtype=bool)], axis=0
        )
    else:
        all_coords = lig_coords
        all_feats = lig_feats
        is_ligand = np.ones(n_lig, dtype=bool)

    n_total = all_coords.shape[0]
    dist_mat = np.linalg.norm(all_coords[:, None, :] - all_coords[None, :, :], axis=-1)

    edge_src: List[int] = list(cov_src)
    edge_dst: List[int] = list(cov_dst)
    edge_type: List[int] = list(cov_types)

    for i in range(n_total):
        for j in range(n_total):
            if i == j or (i, j) in cov_pair_set:
                continue
            d = dist_mat[i, j]
            if is_ligand[i] and is_ligand[j]:
                if d <= cutoff_angstrom:
                    edge_src.append(i)
                    edge_dst.append(j)
                    edge_type.append(4)  # intramolecular spatial
            elif (not is_ligand[i]) and (not is_ligand[j]):
                if d <= pocket_cutoff_angstrom:
                    edge_src.append(i)
                    edge_dst.append(j)
                    edge_type.append(5)  # pocket internal
            else:
                if d <= cutoff_angstrom:
                    edge_src.append(i)
                    edge_dst.append(j)
                    edge_type.append(6)  # protein-ligand interface

    global_feat = _compute_invariant_global_feat(heavy_lig)

    return {
        "x": torch.from_numpy(all_feats),
        "pos": torch.from_numpy(all_coords),
        "edge_index": torch.tensor([edge_src, edge_dst], dtype=torch.long),
        "edge_type": torch.tensor(edge_type, dtype=torch.long),
        "is_ligand": torch.from_numpy(is_ligand),
        "covalent_edge_index": torch.tensor([cov_src, cov_dst], dtype=torch.long),
        "covalent_bond_lengths": torch.tensor(cov_lengths, dtype=torch.float32),
        "global_feat": torch.from_numpy(global_feat),
        "num_nodes": torch.tensor(n_total, dtype=torch.long),
    }
