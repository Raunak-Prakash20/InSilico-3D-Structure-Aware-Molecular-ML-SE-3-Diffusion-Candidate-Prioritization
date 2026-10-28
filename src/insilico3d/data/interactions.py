"""3D protein-ligand interaction fingerprinting (PLIF) and physical constraint checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem

from .structures import ProteinPocket


_VDW_RADII: Dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}


@dataclass
class InteractionSummary:
    """Quantified 3D protein-ligand interaction profile and geometric quality metrics."""

    hbond_count: int
    hydrophobic_count: int
    pi_stacking_count: int
    salt_bridge_count: int
    halogen_bond_count: int
    clash_count: int
    soft_clash_count: int
    contact_residues: List[str]
    interface_density: float
    plif_score: float
    residue_contact_matrix: np.ndarray  # (N_lig, N_unique_res) binary contacts < 4.5 Å
    details: Dict[str, List[str]] = field(default_factory=dict)

    def to_feature_dict(self) -> Dict[str, float]:
        return {
            "PLIF_hbonds": float(self.hbond_count),
            "PLIF_hydrophobic": float(self.hydrophobic_count),
            "PLIF_pi_stacking": float(self.pi_stacking_count),
            "PLIF_salt_bridges": float(self.salt_bridge_count),
            "PLIF_halogen_bonds": float(self.halogen_bond_count),
            "PLIF_clashes": float(self.clash_count),
            "PLIF_soft_clashes": float(self.soft_clash_count),
            "PLIF_contact_residues": float(len(self.contact_residues)),
            "PLIF_interface_density": float(self.interface_density),
            "PLIF_score": float(self.plif_score),
        }


def _ligand_atom_roles(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
    """Return (N_l, 6) roles: [HBD, HBA, aromatic, hydrophobic, pos_charge, neg_charge] + halogen."""
    n = mol.GetNumAtoms()
    roles = np.zeros((n, 6), dtype=np.float32)
    is_halogen = np.zeros(n, dtype=bool)
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol().upper()
        if sym in {"N", "O"} and atom.GetTotalNumHs() > 0:
            roles[i, 0] = 1.0  # HBD
        if sym in {"N", "O", "S"}:
            roles[i, 1] = 1.0  # HBA
        if atom.GetIsAromatic():
            roles[i, 2] = 1.0  # Aromatic
        if sym == "C" and not atom.GetIsAromatic():
            roles[i, 3] = 1.0  # Aliphatic hydrophobic
        elif sym == "C" and atom.GetIsAromatic():
            roles[i, 3] = 0.5
        if atom.GetFormalCharge() > 0:
            roles[i, 4] = 1.0
        elif atom.GetFormalCharge() < 0:
            roles[i, 5] = 1.0
        if sym in {"CL", "BR", "I"}:
            is_halogen[i] = True
    return roles, is_halogen


def compute_plif(
    ligand_mol: Chem.Mol,
    pocket: ProteinPocket,
    clash_cutoff: float = 2.0,
    soft_clash_cutoff: float = 2.4,
    hbond_cutoff: float = 3.5,
    hydrophobic_cutoff: float = 4.5,
    pi_cutoff: float = 5.2,
    salt_bridge_cutoff: float = 4.5,
    contact_cutoff: float = 4.5,
) -> InteractionSummary:
    """Compute 3D Protein-Ligand Interaction Fingerprints (PLIF) and clash metrics."""
    heavy_lig = Chem.RemoveHs(ligand_mol)
    if heavy_lig.GetNumConformers() == 0:
        raise ValueError("Ligand molecule must have 3D coordinates.")

    lig_coords = np.asarray(heavy_lig.GetConformer(0).GetPositions(), dtype=np.float32)
    lig_roles, is_halogen = _ligand_atom_roles(heavy_lig)
    pocket_roles = pocket.atom_roles()  # [HBD, HBA, aromatic, hydrophobic, charged]

    dist_mat = np.linalg.norm(
        lig_coords[:, None, :] - pocket.coords[None, :, :], axis=-1
    )  # (N_l, N_p)

    # Steric clashes
    clash_pairs = np.argwhere(dist_mat < clash_cutoff)
    soft_pairs = np.argwhere((dist_mat >= clash_cutoff) & (dist_mat < soft_clash_cutoff))

    # Hydrogen bonds: (lig HBD & pocket HBA) or (lig HBA & pocket HBD) within hbond_cutoff
    hb_mask = (dist_mat <= hbond_cutoff) & (
        (lig_roles[:, 0:1] * pocket_roles[None, :, 1] > 0.5)
        | (lig_roles[:, 1:2] * pocket_roles[None, :, 0] > 0.5)
    )
    hb_count = int(hb_mask.sum())

    # Hydrophobic contacts
    hydro_mask = (dist_mat <= hydrophobic_cutoff) & (
        lig_roles[:, 3:4] * pocket_roles[None, :, 3] > 0.25
    )
    hydro_count = int(hydro_mask.sum())

    # Aromatic pi-stacking (at residue level to avoid overcounting ring atoms)
    pi_mask = (dist_mat <= pi_cutoff) & (
        lig_roles[:, 2:3] * pocket_roles[None, :, 2] > 0.5
    )
    pi_residues = {pocket.residue_keys[j] for _, j in np.argwhere(pi_mask)}
    pi_count = len(pi_residues)

    # Salt bridges
    salt_mask = (dist_mat <= salt_bridge_cutoff) & (
        (lig_roles[:, 4:5] + lig_roles[:, 5:6]) * pocket_roles[None, :, 4] > 0.5
    )
    salt_count = int(salt_mask.sum())

    # Halogen bonds (Cl/Br/I to pocket O/N/S within 3.7 Å)
    hal_mask = (dist_mat <= 3.7) & (is_halogen[:, None] & (pocket_roles[None, :, 1] > 0.5))
    hal_count = int(hal_mask.sum())

    # Residue-level contact matrix (N_lig, N_unique_res)
    unique_res = pocket.unique_residues
    res_to_idx = {r: idx for idx, r in enumerate(unique_res)}
    res_contact_mat = np.zeros((heavy_lig.GetNumAtoms(), len(unique_res)), dtype=np.float32)
    contact_res_set: set[str] = set()
    for i, j in np.argwhere(dist_mat <= contact_cutoff):
        rkey = pocket.residue_keys[int(j)]
        res_contact_mat[int(i), res_to_idx[rkey]] = 1.0
        contact_res_set.add(rkey)

    n_lig_atoms = max(1, heavy_lig.GetNumAtoms())
    interface_density = float((dist_mat <= contact_cutoff).any(axis=1).mean())

    # Balanced geometric interaction score (higher is more favorable, clashes penalized)
    plif_score = float(
        1.2 * min(hb_count, 6)
        + 0.35 * min(hydro_count, 16)
        + 1.0 * min(pi_count, 4)
        + 1.3 * min(salt_count, 3)
        + 0.7 * min(hal_count, 3)
        - 2.5 * len(clash_pairs)
        - 0.4 * len(soft_pairs)
    )

    details = {
        "hbond_residues": sorted({pocket.residue_keys[int(j)] for _, j in np.argwhere(hb_mask)}),
        "pi_residues": sorted(pi_residues),
        "clash_residues": sorted({pocket.residue_keys[int(j)] for _, j in clash_pairs}),
    }

    return InteractionSummary(
        hbond_count=hb_count,
        hydrophobic_count=hydro_count,
        pi_stacking_count=pi_count,
        salt_bridge_count=salt_count,
        halogen_bond_count=hal_count,
        clash_count=int(len(clash_pairs)),
        soft_clash_count=int(len(soft_pairs)),
        contact_residues=sorted(contact_res_set),
        interface_density=interface_density,
        plif_score=plif_score,
        residue_contact_matrix=res_contact_mat,
        details=details,
    )


def compute_physical_constraint_violations(
    ligand_coords: torch.Tensor,
    covalent_edges: torch.Tensor,
    target_bond_lengths: torch.Tensor,
    pocket_coords: Optional[torch.Tensor] = None,
    bond_tol: float = 0.15,
    min_intra_dist: float = 1.15,
    min_inter_dist: float = 2.10,
) -> Dict[str, float]:
    """Evaluate covalent bond accuracy, intramolecular clashes, and pocket clashes."""
    with torch.no_grad():
        if covalent_edges.numel() > 0:
            src, dst = covalent_edges[0], covalent_edges[1]
            pred_lengths = torch.norm(ligand_coords[src] - ligand_coords[dst], dim=-1)
            bond_err = torch.abs(pred_lengths - target_bond_lengths)
            bond_rmse = float(torch.sqrt(torch.mean(bond_err ** 2)).item())
            bond_viol_rate = float((bond_err > bond_tol).float().mean().item())
        else:
            bond_rmse = 0.0
            bond_viol_rate = 0.0

        n = ligand_coords.shape[0]
        dist_intra = torch.cdist(ligand_coords, ligand_coords)
        eye = torch.eye(n, device=ligand_coords.device, dtype=torch.bool)
        # Mask bonded and self pairs
        nonbonded = ~eye
        if covalent_edges.numel() > 0:
            nonbonded[covalent_edges[0], covalent_edges[1]] = False
            nonbonded[covalent_edges[1], covalent_edges[0]] = False
        intra_clashes = int(((dist_intra < min_intra_dist) & nonbonded).sum().item() // 2)

        inter_clashes = 0
        if pocket_coords is not None and pocket_coords.numel() > 0:
            dist_inter = torch.cdist(ligand_coords, pocket_coords)
            inter_clashes = int((dist_inter < min_inter_dist).sum().item())

    return {
        "bond_length_rmse": bond_rmse,
        "bond_violation_rate": bond_viol_rate,
        "intra_clashes": float(intra_clashes),
        "inter_clashes": float(inter_clashes),
    }
