"""Tests for PDB/mmCIF pocket parsing, 3D conformer strain, PLIF contacts, and Boltz/AF3 I/O."""

from __future__ import annotations

import json
from pathlib import Path

from insilico3d.data.interactions import compute_plif
from insilico3d.data.structures import (
    export_af3_json,
    export_boltz_yaml,
    parse_cofolding_confidences,
    parse_mmcif_pocket,
    parse_pdb_pocket,
    standardize_and_embed_3d,
)


_SAMPLE_PDB = """\
ATOM      1  N   LYS A 101      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  LYS A 101      11.200  10.000  10.000  1.00 20.00           C
ATOM      3  NZ  LYS A 101      12.500  12.200  10.000  1.00 20.00           N
ATOM      4  CG  PHE A 102      15.000  10.000  11.000  1.00 20.00           C
ATOM      5  CZ  PHE A 102      16.200  10.000  11.500  1.00 20.00           C
ATOM      6  O   MET A 103      12.800   8.500  10.000  1.00 20.00           O
HETATM    7  C1  LIG A 200      13.500  10.200  10.200  1.00 20.00           C
HETATM    8  O1  LIG A 200      12.600  10.000  10.100  1.00 20.00           O
HETATM    9  O   HOH A 301      30.000  30.000  30.000  1.00 20.00           O
END
"""

_SAMPLE_CIF = """\
data_TEST
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM N N LYS A 101 10.0 10.0 10.0
ATOM NZ N LYS A 101 12.5 12.2 10.0
ATOM CZ C PHE A 102 16.2 10.0 11.5
HETATM O1 O LIG A 200 12.6 10.0 10.1
HETATM O O HOH A 301 30.0 30.0 30.0
#
"""


def test_pdb_and_mmcif_pocket_parsing(tmp_path: Path) -> None:
    pdb_file = tmp_path / "sample.pdb"
    pdb_file.write_text(_SAMPLE_PDB, encoding="utf-8")
    pocket_pdb = parse_pdb_pocket(pdb_file, ligand_resname="LIG", radius=6.5)
    assert pocket_pdb.num_atoms == 6
    assert len(pocket_pdb.unique_residues) == 3

    cif_file = tmp_path / "sample.cif"
    cif_file.write_text(_SAMPLE_CIF, encoding="utf-8")
    pocket_cif = parse_mmcif_pocket(cif_file, ligand_resname="LIG", radius=6.5)
    assert pocket_cif.num_atoms == 3


def test_conformer_embedding_and_plif(tmp_path: Path) -> None:
    pdb_file = tmp_path / "sample.pdb"
    pdb_file.write_text(_SAMPLE_PDB, encoding="utf-8")
    pocket = parse_pdb_pocket(pdb_file, ligand_resname="LIG", radius=6.5)

    rec = standardize_and_embed_3d("COc1cc2ncnc(Nc3ccccc3)c2cc1OC", num_conformers=4, seed=42)
    assert rec is not None
    assert rec.coords.shape[1] == 3
    assert rec.strain_energy >= 0.0
    assert "QED" in rec.descriptors_2d and "Rg" in rec.descriptors_3d

    # Translate ligand centroid onto pocket centroid so contacts are formed
    lig = rec.mol_3d
    conf = lig.GetConformer(0)
    shift = pocket.centroid - rec.coords.mean(axis=0)
    for i in range(lig.GetNumAtoms()):
        pos = rec.coords[i] + shift
        conf.SetAtomPosition(i, pos.tolist())

    plif = compute_plif(lig, pocket)
    assert plif.residue_contact_matrix.shape == (lig.GetNumAtoms(), len(pocket.unique_residues))
    assert plif.hbond_count >= 1 or plif.hydrophobic_count >= 1


def test_boltz_and_af3_io(tmp_path: Path) -> None:
    yaml_p = export_boltz_yaml("MKTAYIAK", "CCO", tmp_path / "boltz.yaml")
    assert "smiles: 'CCO'" in yaml_p.read_text(encoding="utf-8")

    af3_p = export_af3_json("egfr_test", "MKTAYIAK", "CCO", tmp_path / "af3.json")
    assert json.loads(af3_p.read_text(encoding="utf-8"))["dialect"] == "alphafold3"

    conf_p = tmp_path / "summary.json"
    conf_p.write_text(json.dumps({"iptm": 0.87, "ptm": 0.91, "complex_plddt": 84.2, "has_clash": False}))
    parsed = parse_cofolding_confidences(conf_p)
    assert parsed["iptm"] == 0.87
    assert parsed["has_clash"] is False
