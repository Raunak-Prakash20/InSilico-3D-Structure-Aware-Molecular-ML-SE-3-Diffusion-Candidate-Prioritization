"""Unit tests verifying exact SO(3)/SE(3) equivariance and invariance."""

from __future__ import annotations

import torch

from insilico3d.data.graph_builder import build_complex_graph
from insilico3d.data.structures import standardize_and_embed_3d
from insilico3d.models.diffusion_3d import SE3DiffusionModel
from insilico3d.models.egnn import SE3EquivariantEncoder
from insilico3d.models.multitask_3d import MultiTask3DNet


def _random_so3_rotation(seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn(3, 3, generator=gen)
    q, _ = torch.linalg.qr(mat)
    if torch.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def test_se3_equivariant_encoder_rotation_and_translation() -> None:
    torch.manual_seed(42)
    rec = standardize_and_embed_3d("COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC", num_conformers=2, seed=42)
    assert rec is not None
    g = build_complex_graph(rec.mol_3d, pocket=None, cutoff_angstrom=8.0)

    enc = SE3EquivariantEncoder(in_dim=24, hidden_dim=32, num_layers=2, dropout=0.0)
    enc.eval()

    rot = _random_so3_rotation(99)
    trans = torch.tensor([5.2, -3.1, 8.7], dtype=torch.float32)

    pos_orig = g["pos"]
    pos_rot = pos_orig @ rot.T + trans.unsqueeze(0)

    batch = torch.zeros(g["x"].shape[0], dtype=torch.long)
    with torch.no_grad():
        h1, x1, p1 = enc(g["x"], pos_orig, g["edge_index"], g["edge_type"], batch, g["is_ligand"])
        h2, x2, p2 = enc(g["x"], pos_rot, g["edge_index"], g["edge_type"], batch, g["is_ligand"])

    # Node & pooled features must be strictly invariant
    assert torch.allclose(h1, h2, atol=1e-4)
    assert torch.allclose(p1, p2, atol=1e-4)

    # Updated coordinates must transform equivariantly: f(R x + t) == R f(x) + t
    x1_transformed = x1 @ rot.T + trans.unsqueeze(0)
    assert torch.allclose(x2, x1_transformed, atol=1e-4)


def test_multitask_3d_net_se3_invariance() -> None:
    torch.manual_seed(7)
    rec = standardize_and_embed_3d("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC", num_conformers=2, seed=7)
    assert rec is not None
    g = build_complex_graph(rec.mol_3d, pocket=None, cutoff_angstrom=8.0)

    model = MultiTask3DNet(
        hidden_dim=32, pair_dim=16, num_egnn_layers=2, num_transformer_layers=2, num_heads=4, dropout=0.0
    )
    model.eval()

    rot = _random_so3_rotation(321)
    trans = torch.tensor([-12.0, 4.5, 1.8], dtype=torch.float32)
    pos_rot = g["pos"] @ rot.T + trans.unsqueeze(0)
    batch = torch.zeros(g["x"].shape[0], dtype=torch.long)

    with torch.no_grad():
        o1 = model(
            g["x"], g["pos"], g["edge_index"], g["edge_type"], batch, g["is_ligand"],
            num_graphs=1, global_feat=g["global_feat"]
        )
        o2 = model(
            g["x"], pos_rot, g["edge_index"], g["edge_type"], batch, g["is_ligand"],
            num_graphs=1, global_feat=g["global_feat"]
        )

    assert torch.allclose(o1["potency_pred"], o2["potency_pred"], atol=1e-4)
    assert torch.allclose(o1["prop_pred"], o2["prop_pred"], atol=1e-4)
    assert torch.allclose(o1["interface_pred"], o2["interface_pred"], atol=1e-4)
    assert torch.allclose(o1["embedding"], o2["embedding"], atol=1e-4)


def test_diffusion_score_network_se3_equivariance() -> None:
    torch.manual_seed(11)
    rec = standardize_and_embed_3d("c1ccc(Nc2ncnc3ccccc23)cc1", num_conformers=2, seed=11)
    assert rec is not None
    g = build_complex_graph(rec.mol_3d, pocket=None, cutoff_angstrom=8.0)

    diff = SE3DiffusionModel(in_dim=24, hidden_dim=32, num_layers=2, timesteps=10)
    diff.eval()

    rot = _random_so3_rotation(77)
    trans = torch.tensor([3.0, -7.0, 2.5], dtype=torch.float32)
    pos_rot = g["pos"] @ rot.T + trans.unsqueeze(0)
    batch = torch.zeros(g["x"].shape[0], dtype=torch.long)
    t_node = torch.full((g["x"].shape[0],), 3, dtype=torch.long)

    with torch.no_grad():
        eps1 = diff.predict_noise(
            g["x"], g["pos"], t_node, g["edge_index"], g["edge_type"], batch, g["is_ligand"], 1
        )
        eps2 = diff.predict_noise(
            g["x"], pos_rot, t_node, g["edge_index"], g["edge_type"], batch, g["is_ligand"], 1
        )

    assert torch.allclose(eps2, eps1 @ rot.T, atol=1e-4)
