"""3D molecular structure ingestion, conformer generation, pocket parsing, and co-folding I/O."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    Descriptors3D,
    Lipinski,
    QED,
    RDConfig,
    rdForceFieldHelpers,
    rdMolAlign,
    rdMolDescriptors,
)
from rdkit.Chem.MolStandardize import rdMolStandardize

_SA_CONTRIB_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_CONTRIB_DIR not in sys.path:
    sys.path.append(_SA_CONTRIB_DIR)
import sascorer  # type: ignore  # noqa: E402


# Amino acid chemical role lookup for pocket interface modeling
_HYDROPHOBIC_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
_AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS"}
_POS_RES = {"LYS", "ARG", "HIS"}
_NEG_RES = {"ASP", "GLU"}
_POLAR_DONOR_ATOMS = {"N", "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "OG", "OG1", "OH", "SG"}
_POLAR_ACCEPTOR_ATOMS = {"O", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "ND1", "NE2", "SD"}


@dataclass
class ProteinPocket:
    """Represents a 3D receptor binding pocket extracted from PDB or mmCIF."""

    pdb_id: str
    atom_names: List[str]
    elements: List[str]
    residue_names: List[str]
    residue_ids: List[int]
    chain_ids: List[str]
    coords: np.ndarray  # shape (N_p, 3)
    centroid: np.ndarray  # shape (3,)
    ref_ligand_mol: Optional[Chem.Mol] = None
    residue_keys: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.residue_keys and self.residue_names:
            self.residue_keys = [
                f"{c}:{r}:{rid}"
                for c, r, rid in zip(self.chain_ids, self.residue_names, self.residue_ids)
            ]

    @property
    def num_atoms(self) -> int:
        return int(self.coords.shape[0])

    @property
    def unique_residues(self) -> List[str]:
        seen: Dict[str, None] = {}
        for k in self.residue_keys:
            seen[k] = None
        return list(seen.keys())

    def atom_roles(self) -> np.ndarray:
        """Return (N_p, 5) binary roles: [HBD, HBA, aromatic, hydrophobic, charged]."""
        roles = np.zeros((self.num_atoms, 5), dtype=np.float32)
        for i, (aname, elem, rname) in enumerate(
            zip(self.atom_names, self.elements, self.residue_names)
        ):
            if aname in _POLAR_DONOR_ATOMS or elem == "N":
                roles[i, 0] = 1.0
            if aname in _POLAR_ACCEPTOR_ATOMS or elem in {"O", "S"}:
                roles[i, 1] = 1.0
            if rname in _AROMATIC_RES and elem == "C" and aname not in {"CA", "C", "CB"}:
                roles[i, 2] = 1.0
            if rname in _HYDROPHOBIC_RES and elem == "C":
                roles[i, 3] = 1.0
            if rname in _POS_RES or rname in _NEG_RES:
                if aname in {"NZ", "NH1", "NH2", "OD1", "OD2", "OE1", "OE2"}:
                    roles[i, 4] = 1.0
        return roles


@dataclass
class Molecule3DRecord:
    """Container for standardized 3D ligand coordinates, strain, and descriptors."""

    compound_id: str
    smiles: str
    canonical_smiles: str
    mol_3d: Chem.Mol  # Heavy-atom or full-atom 3D RDKit Mol
    coords: np.ndarray  # Heavy-atom coordinates (N_l, 3)
    strain_energy: float
    global_min_energy: float
    descriptors_2d: Dict[str, float]
    descriptors_3d: Dict[str, float]


def standardize_smiles(smiles: str) -> Optional[Tuple[Chem.Mol, str]]:
    """Strip salts, neutralize charges, canonicalize, and return (mol, canonical_smiles)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
        can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return mol, can
    except Exception:
        return None


def compute_canonical_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """Compute the 13 canonical 2D physicochemical descriptors + CNS MPO."""
    heavy = Chem.RemoveHs(mol) if mol.GetNumAtoms() > mol.GetNumHeavyAtoms() else mol
    mw = float(Descriptors.MolWt(heavy))
    clogp = float(Crippen.MolLogP(heavy))
    tpsa = float(rdMolDescriptors.CalcTPSA(heavy))
    hbd = float(Lipinski.NumHDonors(heavy))
    hba = float(Lipinski.NumHAcceptors(heavy))
    rotb = float(Lipinski.NumRotatableBonds(heavy))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(heavy))
    heavy_atoms = float(heavy.GetNumHeavyAtoms())
    rings = float(rdMolDescriptors.CalcNumRings(heavy))
    arom_rings = float(rdMolDescriptors.CalcNumAromaticRings(heavy))
    aliph_rings = float(rdMolDescriptors.CalcNumAliphaticRings(heavy))
    qed_val = float(QED.qed(heavy))
    sa_val = float(sascorer.calculateScore(heavy))
    cns_mpo = _compute_cns_mpo(mw, clogp, tpsa, hbd)
    return {
        "MW": mw,
        "cLogP": clogp,
        "TPSA": tpsa,
        "HBD": hbd,
        "HBA": hba,
        "RotB": rotb,
        "Fsp3": fsp3,
        "HeavyAtoms": heavy_atoms,
        "Rings": rings,
        "AromaticRings": arom_rings,
        "AliphaticRings": aliph_rings,
        "QED": qed_val,
        "SA_Score": sa_val,
        "CNS_MPO": cns_mpo,
    }


def _compute_cns_mpo(mw: float, clogp: float, tpsa: float, hbd: float) -> float:
    """Compute a 4-component Pfizer-style desirability proxy (0 to 4 scaled to 0..6)."""
    def _ramp(val: float, good: float, bad: float) -> float:
        if val <= good:
            return 1.0
        if val >= bad:
            return 0.0
        return (bad - val) / (bad - good)

    s_mw = _ramp(mw, 360.0, 500.0)
    s_logp = _ramp(clogp, 3.0, 5.0)
    s_hbd = _ramp(hbd, 0.5, 3.5)
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif tpsa < 40.0:
        s_tpsa = max(0.0, (tpsa - 20.0) / 20.0)
    else:
        s_tpsa = max(0.0, (120.0 - tpsa) / 30.0)
    return float(1.5 * (s_mw + s_logp + s_hbd + s_tpsa))


def compute_3d_shape_descriptors(mol_3d: Chem.Mol, conf_id: int = -1) -> Dict[str, float]:
    """Compute RDKit 3D geometric shape and spatial compactness descriptors."""
    heavy = Chem.RemoveHs(mol_3d)
    if heavy.GetNumConformers() == 0:
        return {
            "Rg": 0.0,
            "Asphericity": 0.0,
            "Spherocity": 0.0,
            "InertialShapeFactor": 0.0,
            "NPR1": 0.0,
            "NPR2": 0.0,
            "PMI1": 0.0,
            "PMI2": 0.0,
        }
    return {
        "Rg": float(Descriptors3D.RadiusOfGyration(heavy, confId=conf_id)),
        "Asphericity": float(Descriptors3D.Asphericity(heavy, confId=conf_id)),
        "Spherocity": float(Descriptors3D.SpherocityIndex(heavy, confId=conf_id)),
        "InertialShapeFactor": float(Descriptors3D.InertialShapeFactor(heavy, confId=conf_id)),
        "NPR1": float(Descriptors3D.NPR1(heavy, confId=conf_id)),
        "NPR2": float(Descriptors3D.NPR2(heavy, confId=conf_id)),
        "PMI1": float(Descriptors3D.PMI1(heavy, confId=conf_id)),
        "PMI2": float(Descriptors3D.PMI2(heavy, confId=conf_id)),
    }


def _minimize_conformer_energy(mol_h: Chem.Mol, conf_id: int) -> float:
    """Minimize a single conformer with MMFF94s (or UFF fallback) and return kcal/mol."""
    if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol_h):
        props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol_h, props, confId=conf_id)
        if ff is not None:
            ff.Minimize(maxIts=300)
            return float(ff.CalcEnergy())
    uff = rdForceFieldHelpers.UFFGetMoleculeForceField(mol_h, confId=conf_id)
    if uff is not None:
        uff.Minimize(maxIts=300)
        return float(uff.CalcEnergy())
    return 0.0


def standardize_and_embed_3d(
    smiles: str,
    compound_id: str = "MOL_0",
    num_conformers: int = 6,
    optimize_mmff: bool = True,
    seed: int = 42,
) -> Optional[Molecule3DRecord]:
    """Standardize SMILES, generate ETKDGv3 conformers, minimize, and extract 3D/2D properties."""
    std = standardize_smiles(smiles)
    if std is None:
        return None
    mol_2d, can_smiles = std

    mol_h = Chem.AddHs(mol_2d)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 0
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True

    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_conformers), params=params))
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=1, params=params))
    if not conf_ids:
        return None

    energies: List[Tuple[float, int]] = []
    for cid in conf_ids:
        if optimize_mmff:
            e = _minimize_conformer_energy(mol_h, cid)
        else:
            e = 0.0
        energies.append((e, cid))

    energies.sort(key=lambda item: item[0])
    min_energy, best_cid = energies[0]
    strain_energy = float(max(0.0, energies[-1][0] - min_energy)) if len(energies) > 1 else 0.0

    # Copy best conformer to heavy-atom molecule while retaining 3D geometry
    best_mol_h = Chem.Mol(mol_h)
    best_mol_h.RemoveAllConformers()
    best_mol_h.AddConformer(mol_h.GetConformer(best_cid), assignId=True)
    heavy_3d = Chem.RemoveHs(best_mol_h)
    coords = np.asarray(heavy_3d.GetConformer(0).GetPositions(), dtype=np.float32)

    desc_2d = compute_canonical_descriptors(heavy_3d)
    desc_3d = compute_3d_shape_descriptors(heavy_3d, conf_id=0)

    return Molecule3DRecord(
        compound_id=compound_id,
        smiles=smiles,
        canonical_smiles=can_smiles,
        mol_3d=heavy_3d,
        coords=coords,
        strain_energy=strain_energy,
        global_min_energy=float(min_energy),
        descriptors_2d=desc_2d,
        descriptors_3d=desc_3d,
    )


def _infer_element(atom_name: str, elem_col: str) -> str:
    elem = elem_col.strip().upper()
    if elem:
        return elem[:2].strip()
    stripped = "".join(ch for ch in atom_name.strip() if ch.isalpha())
    return stripped[0].upper() if stripped else "C"


def _build_pocket_from_records(
    pdb_id: str,
    records: List[Tuple[str, str, str, int, str, np.ndarray]],
    ref_coords: Optional[np.ndarray],
    center: Optional[np.ndarray],
    radius: float,
    ref_ligand_mol: Optional[Chem.Mol] = None,
) -> ProteinPocket:
    if not records:
        raise ValueError(f"No protein heavy atoms found for {pdb_id}.")

    all_coords = np.stack([r[5] for r in records], axis=0).astype(np.float32)
    if ref_coords is not None and len(ref_coords) > 0:
        # Select protein atoms within `radius` Å of any reference ligand heavy atom
        dists = np.linalg.norm(all_coords[:, None, :] - ref_coords[None, :, :], axis=-1)
        mask = dists.min(axis=1) <= radius
        pocket_center = ref_coords.mean(axis=0).astype(np.float32)
    elif center is not None:
        pocket_center = np.asarray(center, dtype=np.float32)
        dists = np.linalg.norm(all_coords - pocket_center[None, :], axis=-1)
        mask = dists <= radius
    else:
        pocket_center = all_coords.mean(axis=0).astype(np.float32)
        dists = np.linalg.norm(all_coords - pocket_center[None, :], axis=-1)
        mask = dists <= radius

    indices = np.where(mask)[0]
    if len(indices) == 0:
        # Fallback to nearest 80 heavy atoms around pocket_center
        dists_c = np.linalg.norm(all_coords - pocket_center[None, :], axis=-1)
        indices = np.argsort(dists_c)[: min(80, len(records))]

    selected = [records[int(idx)] for idx in indices]
    return ProteinPocket(
        pdb_id=pdb_id,
        atom_names=[r[0] for r in selected],
        elements=[r[1] for r in selected],
        residue_names=[r[2] for r in selected],
        residue_ids=[r[3] for r in selected],
        chain_ids=[r[4] for r in selected],
        coords=np.stack([r[5] for r in selected], axis=0).astype(np.float32),
        centroid=pocket_center,
        ref_ligand_mol=ref_ligand_mol,
    )


def parse_pdb_pocket(
    pdb_path: str | Path,
    ligand_resname: Optional[str] = None,
    center: Optional[Sequence[float]] = None,
    radius: float = 6.5,
) -> ProteinPocket:
    """Parse a PDB file and extract heavy atoms within `radius` Å of ligand or centroid."""
    path = Path(pdb_path)
    protein_records: List[Tuple[str, str, str, int, str, np.ndarray]] = []
    ligand_lines: List[str] = []
    ligand_coords: List[np.ndarray] = []

    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            rec_type = line[:6].strip()
            if rec_type not in {"ATOM", "HETATM"}:
                continue
            resname = line[17:20].strip()
            if resname in {"HOH", "WAT", "DOD"}:
                continue
            atom_name = line[12:16].strip()
            elem = _infer_element(atom_name, line[76:78] if len(line) >= 78 else "")
            if elem == "H":
                continue
            chain = line[21:22].strip() or "A"
            try:
                res_id = int(line[22:26].strip())
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float32,
                )
            except ValueError:
                continue

            if ligand_resname and resname == ligand_resname and rec_type == "HETATM":
                ligand_lines.append(line)
                ligand_coords.append(xyz)
            elif rec_type == "ATOM":
                protein_records.append((atom_name, elem, resname, res_id, chain, xyz))

    ref_mol: Optional[Chem.Mol] = None
    if ligand_lines:
        pdb_block = "".join(ligand_lines) + "END\n"
        ref_mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
        if ref_mol is not None:
            try:
                Chem.SanitizeMol(ref_mol)
            except Exception:
                pass

    ref_xyz = np.stack(ligand_coords, axis=0) if ligand_coords else None
    c_arr = np.asarray(center, dtype=np.float32) if center is not None else None
    return _build_pocket_from_records(
        pdb_id=path.stem,
        records=protein_records,
        ref_coords=ref_xyz,
        center=c_arr,
        radius=radius,
        ref_ligand_mol=ref_mol,
    )


def parse_mmcif_pocket(
    cif_path: str | Path,
    ligand_resname: Optional[str] = None,
    center: Optional[Sequence[float]] = None,
    radius: float = 6.5,
) -> ProteinPocket:
    """Parse an mmCIF (`_atom_site`) file and extract binding pocket heavy atoms."""
    path = Path(cif_path)
    cols: List[str] = []
    in_atom_site = False
    protein_records: List[Tuple[str, str, str, int, str, np.ndarray]] = []
    ligand_coords: List[np.ndarray] = []

    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                if in_atom_site and cols and line.startswith("#"):
                    in_atom_site = False
                continue
            if line == "loop_":
                cols = []
                in_atom_site = False
                continue
            if line.startswith("_atom_site."):
                in_atom_site = True
                cols.append(line.split(".", 1)[1])
                continue
            if in_atom_site and cols:
                if line.startswith("_") or line.startswith("data_"):
                    in_atom_site = False
                    continue
                parts = line.split()
                if len(parts) < len(cols):
                    continue
                row = dict(zip(cols, parts))
                rec_type = row.get("group_PDB", "ATOM")
                resname = row.get("label_comp_id", row.get("auth_comp_id", ""))
                if resname in {"HOH", "WAT", "DOD"}:
                    continue
                atom_name = row.get("label_atom_id", row.get("auth_atom_id", "")).strip('"')
                elem = _infer_element(atom_name, row.get("type_symbol", ""))
                if elem == "H":
                    continue
                chain = row.get("auth_asym_id", row.get("label_asym_id", "A"))
                try:
                    res_id = int(row.get("auth_seq_id", row.get("label_seq_id", "0")))
                    xyz = np.array(
                        [
                            float(row["Cartn_x"]),
                            float(row["Cartn_y"]),
                            float(row["Cartn_z"]),
                        ],
                        dtype=np.float32,
                    )
                except (ValueError, KeyError):
                    continue

                if ligand_resname and resname == ligand_resname and rec_type == "HETATM":
                    ligand_coords.append(xyz)
                elif rec_type == "ATOM":
                    protein_records.append((atom_name, elem, resname, res_id, chain, xyz))

    ref_xyz = np.stack(ligand_coords, axis=0) if ligand_coords else None
    c_arr = np.asarray(center, dtype=np.float32) if center is not None else None
    return _build_pocket_from_records(
        pdb_id=path.stem,
        records=protein_records,
        ref_coords=ref_xyz,
        center=c_arr,
        radius=radius,
    )


def align_ligand_to_pocket(
    mol_3d: Chem.Mol,
    pocket: ProteinPocket,
    reference_mol: Optional[Chem.Mol] = None,
    n_rotations: int = 16,
    seed: int = 42,
) -> Tuple[Chem.Mol, np.ndarray, float]:
    """Place a 3D ligand into `pocket` via Open3DAlign or clash-minimizing rigid search.

    Returns (aligned_mol, aligned_coords, estimated_bound_strain).
    """
    aligned = Chem.Mol(mol_3d)
    conf = aligned.GetConformer(0)
    orig_coords = np.asarray(conf.GetPositions(), dtype=np.float32)

    ref = reference_mol if reference_mol is not None else pocket.ref_ligand_mol
    if ref is not None and ref.GetNumConformers() > 0:
        try:
            o3a = rdMolAlign.GetO3A(aligned, ref)
            o3a.Align()
            coords = np.asarray(aligned.GetConformer(0).GetPositions(), dtype=np.float32)
            # Nudge ligand centroid closer to pocket centroid if far away
            dist_to_pocket = np.linalg.norm(coords.mean(axis=0) - pocket.centroid)
            if dist_to_pocket > 6.0:
                coords = coords - coords.mean(axis=0, keepdims=True) + pocket.centroid[None, :]
                for idx, pos in enumerate(coords):
                    aligned.GetConformer(0).SetAtomPosition(idx, pos.tolist())
            return aligned, coords, _rigid_clash_score(coords, pocket.coords)
        except Exception:
            pass

    # Fallback: sample rigid rotations centered at pocket centroid and pick lowest clash
    rng = np.random.default_rng(seed)
    centered = orig_coords - orig_coords.mean(axis=0, keepdims=True)
    best_coords = centered + pocket.centroid[None, :]
    best_score = _rigid_clash_score(best_coords, pocket.coords)

    for _ in range(n_rotations):
        q = rng.normal(size=3)
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-6:
            continue
        # Random orthogonal matrix via QR decomposition
        mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(mat) < 0:
            mat[:, 0] *= -1.0
        cand = centered @ mat.T + pocket.centroid[None, :]
        score = _rigid_clash_score(cand, pocket.coords)
        if score < best_score:
            best_score = score
            best_coords = cand.astype(np.float32)

    for idx, pos in enumerate(best_coords):
        aligned.GetConformer(0).SetAtomPosition(idx, pos.tolist())
    return aligned, best_coords, float(best_score)


def _rigid_clash_score(ligand_coords: np.ndarray, pocket_coords: np.ndarray) -> float:
    dists = np.linalg.norm(ligand_coords[:, None, :] - pocket_coords[None, :, :], axis=-1)
    min_d = dists.min(axis=1)
    # Penalize severe clashes (< 2.2 Å) and reward proximity near 3.2 - 4.2 Å
    clashes = np.maximum(0.0, 2.2 - min_d) ** 2
    far_penalty = np.maximum(0.0, min_d - 4.5) * 0.05
    return float(clashes.sum() + far_penalty.mean())


def load_sdf_molecules(sdf_path: str | Path, remove_hs: bool = True) -> List[Chem.Mol]:
    """Load valid RDKit molecules from an SDF file."""
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=remove_hs, sanitize=True)
    return [m for m in supplier if m is not None]


def save_sdf_molecules(mols: Sequence[Chem.Mol], sdf_path: str | Path) -> Path:
    """Write a sequence of RDKit molecules to an SDF file."""
    out = Path(sdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out))
    for mol in mols:
        writer.write(mol)
    writer.close()
    return out


def export_boltz_yaml(
    protein_sequence: str,
    ligand_smiles: str,
    output_path: str | Path,
    protein_id: str = "A",
    ligand_id: str = "B",
    msa_mode: str = "empty",
) -> Path:
    """Export a Boltz-2 compatible YAML co-folding specification."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        f"      id: {protein_id}\n"
        f"      sequence: {protein_sequence}\n"
        f"      msa: {msa_mode}\n"
        "  - ligand:\n"
        f"      id: {ligand_id}\n"
        f"      smiles: '{ligand_smiles}'\n"
    )
    out.write_text(yaml_text, encoding="utf-8")
    return out


def export_af3_json(
    job_name: str,
    protein_sequence: str,
    ligand_smiles: str,
    output_path: str | Path,
    seeds: Sequence[int] = (1,),
) -> Path:
    """Export an AlphaFold 3 compatible JSON co-folding input."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": job_name,
        "modelSeeds": list(seeds),
        "sequences": [
            {"protein": {"id": "A", "sequence": protein_sequence}},
            {"ligand": {"id": "B", "smiles": ligand_smiles}},
        ],
        "dialect": "alphafold3",
        "version": 1,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def parse_cofolding_confidences(json_path: str | Path) -> Dict[str, Any]:
    """Parse AlphaFold 3 or Boltz-2 confidence summary JSON metrics."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {
        "iptm": float(data.get("iptm", data.get("protein_iptm", 0.0))),
        "ptm": float(data.get("ptm", 0.0)),
        "plddt": float(data.get("complex_plddt", data.get("plddt", 0.0))),
        "ranking_score": float(data.get("ranking_score", data.get("confidence_score", 0.0))),
        "has_clash": bool(data.get("has_clash", False)),
    }
