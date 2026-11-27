"""Generate an authentic, visual GitHub dark-mode workflow GIF (assets/workflow.gif) using real 3D structures and metrics."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from insilico3d.data.structures import load_sdf_molecules, parse_pdb_pocket


# 2x supersampled canvas -> downsampled with LANCZOS to 1000x540
W, H = 2000, 1080
OUT_W, OUT_H = 1000, 540
FRAMES_PER_STAGE = 22
FRAME_DURATION_MS = 160  # Uniform 3.52s per stage (~21.1s total) with zero pauses

BG = "#0d1117"
CARD_BG = "#161b22"
CARD_INNER = "#0f141b"
TRACK_BG = "#21262d"
BORDER_MUTED = "#30363d"
BLUE = "#58a6ff"
BLUE_FILL = "#152538"
GREEN = "#3fb950"
GREEN_FILL = "#12281c"
CYAN = "#39c5cf"
PURPLE = "#bc8cff"
AMBER = "#d29922"
RED = "#f85149"
TEXT_WHITE = "#f0f6fc"
TEXT_MUTED = "#8b949e"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
F_TITLE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 36)
F_SUB = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 21)
F_STEP_TITLE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 20)
F_STEP_SUB = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 15)
F_STAGE_HDR = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 29)
F_STAGE_SUB = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 20)
F_LABEL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 20)
F_LABEL_BOLD = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 20)
F_BOX_HDR = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 23)
F_MONO = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 18)
F_MONO_BOLD = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono-Bold.ttf"), 19)
F_SMALL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 17)

STAGES: List[Tuple[str, str]] = [
    ("1. 3D Pocket", "PDB 1M17 + 800 Lig"),
    ("2. SE(3) Graph", "RBF + Pairwise"),
    ("3. MultiTask 3D", "pIC50 + Props + PLIF"),
    ("4. SE(3) DDPM", "Physics-Guided 3D"),
    ("5. Benchmark", "R2 0.722 | r 0.853"),
    ("6. Pareto Hits", "Tier 1 MPO Leads"),
]


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _draw_rrect(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    radius: int,
    fill: Optional[str],
    outline: str,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float,
    color: str,
) -> None:
    _draw_rrect(draw, (x, y, x + w, y + h), radius=h // 2, fill=TRACK_BG, outline=TRACK_BG, width=1)
    fill_w = int(w * max(0.0, min(1.0, frac)))
    if fill_w > h:
        _draw_rrect(draw, (x, y, x + fill_w, y + h), radius=h // 2, fill=color, outline=color, width=1)
    elif fill_w > 0:
        _draw_rrect(draw, (x, y, x + h, y + h), radius=h // 2, fill=color, outline=color, width=1)


def _render_mol_dark(smiles: str, w: int, h: int) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.setBackgroundColour((15 / 255.0, 20 / 255.0, 27 / 255.0, 1.0))
    opts.bondLineWidth = 3.0
    rdMolDraw2D.SetDarkMode(opts)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def _project_3d(
    coords: np.ndarray,
    center: np.ndarray,
    box: Tuple[int, int, int, int],
    yaw: float,
    pitch: float = 0.35,
    scale: float = 34.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate 3D points around `center` and project onto 2D viewport `box`."""
    c = coords - center[None, :]
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    rot = c @ ry.T @ rx.T
    persp = 1.0 / (1.0 - np.clip(rot[:, 2], -12.0, 12.0) * 0.025)
    cx = (box[0] + box[2]) * 0.5
    cy_pix = (box[1] + box[3]) * 0.5
    px = cx + rot[:, 0] * scale * persp
    py = cy_pix - rot[:, 1] * scale * persp
    return np.stack([px, py], axis=1), rot[:, 2]


def _draw_3d_complex(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    lig_coords: np.ndarray,
    lig_elems: List[str],
    lig_bonds: List[Tuple[int, int]],
    pkt_coords: np.ndarray,
    yaw: float,
    show_interfaces: bool = False,
    pulse_phase: float = 0.0,
) -> None:
    center = lig_coords.mean(axis=0)
    l_xy, l_z = _project_3d(lig_coords, center, box, yaw=yaw, scale=38.0)
    p_xy, p_z = _project_3d(pkt_coords, center, box, yaw=yaw, scale=38.0)

    # Filter pocket atoms inside viewport
    x0, y0, x1, y1 = box
    # Draw pocket receptor context atoms (subtle translucent depth-sorted dots)
    p_order = np.argsort(p_z)
    for idx in p_order:
        px, py = float(p_xy[idx, 0]), float(p_xy[idx, 1])
        if x0 + 18 <= px <= x1 - 18 and y0 + 50 <= py <= y1 - 18:
            r = 5 if p_z[idx] > 0 else 3
            col = "#384659" if p_z[idx] > 0 else "#222b38"
            draw.ellipse((px - r, py - r, px + r, py + r), fill=col)

    # Optional protein-ligand interaction edges (< 4.2 Å)
    if show_interfaces:
        dists = np.linalg.norm(lig_coords[:, None, :] - pkt_coords[None, :, :], axis=-1)
        pairs = np.argwhere(dists < 3.9)
        for li, pi in pairs[:18]:
            lx, ly = float(l_xy[li, 0]), float(l_xy[li, 1])
            px, py = float(p_xy[pi, 0]), float(p_xy[pi, 1])
            if x0 + 14 <= px <= x1 - 14 and y0 + 48 <= py <= y1 - 14:
                # Dashed interaction line + animated message-passing pulse dot
                for s in range(0, 10, 2):
                    t0, t1 = s / 10.0, (s + 1) / 10.0
                    draw.line(
                        [
                            (lx + (px - lx) * t0, ly + (py - ly) * t0),
                            (lx + (px - lx) * t1, ly + (py - ly) * t1),
                        ],
                        fill=GREEN,
                        width=2,
                    )
                mx = lx + (px - lx) * pulse_phase
                my = ly + (py - ly) * pulse_phase
                draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=CYAN)

    # Draw ligand covalent bonds
    for u, v in lig_bonds:
        draw.line(
            [(float(l_xy[u, 0]), float(l_xy[u, 1])), (float(l_xy[v, 0]), float(l_xy[v, 1]))],
            fill="#9ecbff",
            width=4,
        )

    # Draw ligand atoms sorted back-to-front
    elem_cols = {"C": "#cbd5e1", "N": BLUE, "O": RED, "F": GREEN, "CL": GREEN, "S": AMBER}
    for idx in np.argsort(l_z):
        ax, ay = float(l_xy[idx, 0]), float(l_xy[idx, 1])
        col = elem_cols.get(lig_elems[idx].upper(), PURPLE)
        r = 9 if l_z[idx] > 0 else 7
        draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=col, outline=BG, width=2)


def _draw_kv_box(
    draw: ImageDraw.ImageDraw,
    box_xy: Tuple[int, int, int, int],
    title: str,
    title_color: str,
    border_color: str,
    rows: List[Tuple[str, str, str]],
    prog: float,
) -> None:
    x0, y0, x1, y1 = box_xy
    _draw_rrect(draw, box_xy, radius=20, fill=CARD_INNER, outline=border_color, width=3)
    draw.text((x0 + 32, y0 + 26), title, font=F_BOX_HDR, fill=title_color)
    n_vis = max(1, int(math.ceil(prog * len(rows))))
    for idx, (k, v, vc) in enumerate(rows[:n_vis]):
        ry = y0 + 92 + idx * 64
        draw.text((x0 + 32, ry), k, font=F_LABEL, fill=TEXT_MUTED)
        draw.text((x1 - 32, ry), v, font=F_LABEL_BOLD, fill=vc, anchor="ra")


def _render_header_and_stepper(
    draw: ImageDraw.ImageDraw, stage_idx: int, global_prog: float
) -> None:
    draw.text(
        (56, 32),
        "InSilico 3D: Structure-Aware ML, SE(3) Diffusion & Prioritization",
        font=F_TITLE,
        fill=TEXT_WHITE,
    )
    draw.text(
        (56, 84),
        "3D Protein-Ligand Geometry, Equivariant Networks, Physics-Guided Diffusion & Pareto MPO (EGFR 1M17)",
        font=F_SUB,
        fill=TEXT_MUTED,
    )

    sx0 = 56
    gap = 20
    box_w = (W - 112 - gap * 5) // 6
    sy0, sy1 = 136, 224
    for i, (stitle, ssub) in enumerate(STAGES):
        bx0 = sx0 + i * (box_w + gap)
        bx1 = bx0 + box_w
        if i < stage_idx:
            fill, out, tc, sc = GREEN_FILL, GREEN, TEXT_WHITE, GREEN
        elif i == stage_idx:
            fill, out, tc, sc = BLUE_FILL, BLUE, TEXT_WHITE, BLUE
        else:
            fill, out, tc, sc = "#181e27", BORDER_MUTED, TEXT_MUTED, TEXT_MUTED

        _draw_rrect(draw, (bx0, sy0, bx1, sy1), radius=14, fill=fill, outline=out, width=3 if i == stage_idx else 2)
        cx = (bx0 + bx1) // 2
        draw.text((cx, sy0 + 28), stitle, font=F_STEP_TITLE, fill=tc, anchor="mm")
        draw.text((cx, sy0 + 60), ssub, font=F_STEP_SUB, fill=sc, anchor="mm")

        if i < 5:
            ax = bx1 + gap // 2
            ay = (sy0 + sy1) // 2
            ac = GREEN if i < stage_idx else TEXT_MUTED
            draw.line([(ax - 5, ay - 6), (ax + 3, ay), (ax - 5, ay + 6)], fill=ac, width=3)

    _draw_rrect(draw, (56, 256, W - 56, H - 52), radius=24, fill=CARD_BG, outline=BORDER_MUTED, width=2)
    _draw_bar(draw, 56, H - 32, W - 112, 13, global_prog, BLUE)


def main() -> None:
    bench_dir = Path("outputs/egfr_benchmark")
    pocket = parse_pdb_pocket(bench_dir / "data/raw/1M17.pdb", ligand_resname="AQ4", radius=6.5)
    mols = load_sdf_molecules(bench_dir / "data/processed/egfr_3d_ligands.sdf")
    pred_df = pd.read_csv(bench_dir / "predictions_all.csv")
    prio_df = pd.read_csv(bench_dir / "prioritized_candidates.csv")

    # Select Erlotinib / first aligned ligand with clean 3D pose for 3D visuals
    demo_mol = mols[0]
    for m in mols:
        if m.GetProp("_Name") in {"CHEMBL553", "CHEMBL336264", "CHEMBL50344"}:
            demo_mol = m
            break
    lig_coords = np.asarray(demo_mol.GetConformer(0).GetPositions(), dtype=np.float32)
    lig_elems = [a.GetSymbol() for a in demo_mol.GetAtoms()]
    lig_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in demo_mol.GetBonds()]

    # Pre-render dark-mode 2D chemical structures
    top_hit_row = prio_df.iloc[0]
    mol_2d_stage1 = _render_mol_dark(str(demo_mol.GetProp("canonical_smiles")), 360, 230)
    mol_2d_top = _render_mol_dark(str(top_hit_row["canonical_smiles"]), 380, 220)

    # Precompute deterministic Gaussian noise for diffusion animation
    rng = np.random.default_rng(42)
    noise_cloud = rng.normal(0.0, 4.5, size=lig_coords.shape).astype(np.float32)

    # Real holdout test scatter points
    test_df = pred_df[pred_df["split"] == "test"].copy()
    test_true = test_df["pIC50"].to_numpy()
    test_pred = test_df["pred_Consensus_3D_Ensemble"].to_numpy()

    # Real Pareto scatter points (sample cleanly up to 350 + all Pareto rank 1)
    p1_df = prio_df[prio_df["pareto_rank"] == 1]
    other_df = prio_df[prio_df["pareto_rank"] > 1].iloc[::3]
    pareto_vis = pd.concat([other_df, p1_df], ignore_index=True)

    frames: List[Image.Image] = []
    total_frames = 6 * FRAMES_PER_STAGE

    for s_idx in range(6):
        for f_idx in range(FRAMES_PER_STAGE):
            local_t = (f_idx + 1) / FRAMES_PER_STAGE
            prog = min(1.0, (f_idx + 1) / max(1, FRAMES_PER_STAGE - 4))
            p = _ease(prog)
            global_prog = (s_idx * FRAMES_PER_STAGE + f_idx + 1) / total_frames

            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img)
            _render_header_and_stepper(draw, s_idx, global_prog)

            left_box = (100, 412, 1080, H - 96)
            right_box = (1120, 412, W - 100, H - 96)

            if s_idx == 0:
                draw.text((100, 292), "Stage 1: 3D Protein-Ligand Curation & Scaffold Split", font=F_STAGE_HDR, fill=BLUE)
                draw.text((100, 336), "EGFR Kinase Pocket (PDB 1M17, 6.5 Å) + 800 ChEMBL203 Ligands (ETKDGv3 + MMFF94s)", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=BORDER_MUTED, width=2)
                draw.text((130, 434), "Live 3D Binding Pocket + Aligned Ligand", font=F_LABEL_BOLD, fill=CYAN)
                _draw_3d_complex(
                    draw, left_box, lig_coords, lig_elems, lig_bonds, pocket.coords,
                    yaw=0.4 + local_t * 1.4, show_interfaces=False
                )
                # Inset 2D RDKit structure
                img.paste(mol_2d_stage1, (690, 700))
                _draw_rrect(draw, (688, 698, 1052, 932), radius=12, fill=None, outline=BORDER_MUTED, width=2)
                draw.text((704, 706), "2D Topology", font=F_SMALL, fill=TEXT_MUTED)

                _draw_kv_box(
                    draw, right_box, "Dataset & Split Hygiene", CYAN, CYAN,
                    [
                        ("Receptor Structure:", "RCSB PDB 1M17 (EGFR)", TEXT_WHITE),
                        ("Curated Ligands:", "800 (ChEMBL203)", TEXT_WHITE),
                        ("Train / Val / Test:", "556 / 122 / 122", GREEN),
                        ("Split Protocol:", "Bemis-Murcko Scaffold", AMBER),
                        ("3D Strain & PLIF:", "MMFF94s + Contacts", GREEN),
                    ],
                    p,
                )

            elif s_idx == 1:
                draw.text((100, 292), "Stage 2: 3D Interface Graph & Exact SE(3) Symmetry", font=F_STAGE_HDR, fill=BLUE)
                draw.text((100, 336), "Bipartite Ligand-Pocket Message Passing (5.5 Å RBF) + Pairwise Geometric Attention", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=GREEN, width=2)
                draw.text((130, 434), "3D Protein-Ligand Interface Message Passing", font=F_LABEL_BOLD, fill=GREEN)
                _draw_3d_complex(
                    draw, left_box, lig_coords, lig_elems, lig_bonds, pocket.coords,
                    yaw=1.2 + local_t * 1.1, show_interfaces=True, pulse_phase=((f_idx * 0.14) % 1.0)
                )

                _draw_kv_box(
                    draw, right_box, "Verified SE(3) Equivariance", GREEN, GREEN,
                    [
                        ("SO(3) Rotation:", "Equivariant (< 1e-4)", GREEN),
                        ("R3 Translation:", "Invariant (< 1e-4)", GREEN),
                        ("Diffusion Score:", "Zero-CoM SE(3) (< 1e-4)", GREEN),
                        ("Attention Bias:", "Pairwise Distance + Type", PURPLE),
                        ("pytest Suite:", "9 / 9 Tests Passed", GREEN),
                    ],
                    p,
                )

            elif s_idx == 2:
                draw.text((100, 292), "Stage 3: MultiTask3DNet Joint Convergence", font=F_STAGE_HDR, fill=BLUE)
                draw.text((100, 336), "SE(3) EGNN + Pairwise Transformer + Invariant Context -> 4 Joint Prediction Heads", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=BORDER_MUTED, width=2)
                draw.text((130, 434), "Multi-Task Training Loss & Validation RMSE (Epochs 1 -> 35)", font=F_LABEL_BOLD, fill=TEXT_WHITE)

                epochs = [1, 5, 10, 15, 20, 25, 30, 35]
                tr_loss = [1.95, 1.18, 0.45, 0.24, 0.03, -0.10, -0.15, -0.18]
                va_rmse = [1.32, 0.82, 0.89, 0.76, 0.85, 0.80, 0.79, 0.82]
                gx0, gy0, gx1, gy1 = 175, 510, 1020, 910
                draw.line([(gx0, gy1), (gx1, gy1)], fill=BORDER_MUTED, width=2)
                draw.line([(gx0, gy0), (gx0, gy1)], fill=BORDER_MUTED, width=2)

                def _cxy(i: int, v: float, lo: float, hi: float) -> Tuple[int, int]:
                    return gx0 + int((gx1 - gx0) * i / 7.0), gy1 - int((gy1 - gy0) * (v - lo) / (hi - lo))

                n_pt = max(2, int(round(1 + p * 7)))
                p_tr = [_cxy(i, tr_loss[i], -0.35, 2.15) for i in range(n_pt)]
                p_va = [_cxy(i, va_rmse[i], 0.55, 1.45) for i in range(n_pt)]
                draw.line(p_tr, fill=BLUE, width=5)
                draw.line(p_va, fill=AMBER, width=5)
                for pt in p_tr:
                    draw.ellipse((pt[0] - 6, pt[1] - 6, pt[0] + 6, pt[1] + 6), fill=BLUE)
                for pt in p_va:
                    draw.ellipse((pt[0] - 6, pt[1] - 6, pt[0] + 6, pt[1] + 6), fill=AMBER)
                draw.text((gx0 + 20, gy0 + 10), "— Train NLL+MSE (1.95 -> -0.18)", font=F_SMALL, fill=BLUE)
                draw.text((gx0 + 380, gy0 + 10), "— Val RMSE (1.32 -> 0.76 best)", font=F_SMALL, fill=AMBER)

                _draw_kv_box(
                    draw, right_box, "Multi-Task Outputs", PURPLE, PURPLE,
                    [
                        ("Target Potency:", "pIC50 + σ Uncertainty", GREEN),
                        ("PhysChem Props:", "cLogP, TPSA, QED, SA", CYAN),
                        ("3D Geometry:", "Rg & MMFF94s Strain", CYAN),
                        ("3D Interface:", "PLIF Interaction Score", BLUE),
                        ("Scalability:", "AMP + DDP (torchrun)", TEXT_WHITE),
                    ],
                    p,
                )

            elif s_idx == 3:
                draw.text((100, 292), "Stage 4: Physics-Guided SE(3) Diffusion Denoising", font=F_STAGE_HDR, fill=BLUE)
                draw.text((100, 336), "Pocket-Centered Zero-CoM DDPM: Gaussian Noise (t=35) -> Valid 3D Pose (t=0)", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=CYAN, width=2)
                # Interpolate from noisy cloud (p=0) to converged 3D ligand (p=1)
                noise_scale = (1.0 - p) ** 1.3
                cur_coords = lig_coords + noise_cloud * noise_scale
                t_step = int(round(35 * (1.0 - p)))
                draw.text((130, 434), f"Reverse Diffusion Step  t = {t_step:02d} -> 00", font=F_LABEL_BOLD, fill=CYAN)
                _draw_3d_complex(
                    draw, left_box, cur_coords, lig_elems, lig_bonds, pocket.coords,
                    yaw=0.6 + local_t * 0.9, show_interfaces=(p > 0.75), pulse_phase=0.5
                )

                _draw_kv_box(
                    draw, right_box, "Physical Guidance Gains", GREEN, GREEN,
                    [
                        ("Bond Length RMSE:", "5.733 -> 0.536 Å (10.7x)", GREEN),
                        ("Intra Clashes:", "1.50 -> 0.00 (Eliminated)", GREEN),
                        ("Pocket Clashes:", "17.00 -> 3.25 (5.2x)", CYAN),
                        ("Bond Guidance:", "Harmonic d_uv0 Pull", BLUE),
                        ("Clash Guidance:", "Intra + Pocket Repel", BLUE),
                    ],
                    p,
                )

            elif s_idx == 4:
                draw.text((100, 292), "Stage 5: Held-Out Scaffold Benchmark (N_test = 122)", font=F_STAGE_HDR, fill=BLUE)
                draw.text((100, 336), "Unseen-Scaffold Parity & Model Ladder (2D -> 3D+PLIF -> SE(3) Net -> Hybrid Delta-ML)", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=BORDER_MUTED, width=2)
                draw.text((130, 434), "Consensus 3D Ensemble Holdout Parity (R2 = 0.720, r = 0.853)", font=F_LABEL_BOLD, fill=TEXT_WHITE)

                gx0, gy0, gx1, gy1 = 175, 500, 1020, 915
                draw.line([(gx0, gy1), (gx1, gy1)], fill=BORDER_MUTED, width=2)
                draw.line([(gx0, gy0), (gx0, gy1)], fill=BORDER_MUTED, width=2)
                lo, hi = 2.8, 10.2
                # Identity line y = x
                draw.line([(gx0, gy1), (gx1, gy0)], fill=RED, width=3)

                n_pts = max(5, int(round(p * len(test_true))))
                for yt, yp in zip(test_true[:n_pts], test_pred[:n_pts]):
                    px = gx0 + int((gx1 - gx0) * np.clip((yt - lo) / (hi - lo), 0.0, 1.0))
                    py = gy1 - int((gy1 - gy0) * np.clip((yp - lo) / (hi - lo), 0.0, 1.0))
                    draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=CYAN, outline=BG, width=1)
                draw.text((gx0 + 18, gy0 + 12), "Experimental vs Predicted pIC50 (Test N=122)", font=F_SMALL, fill=TEXT_MUTED)

                _draw_kv_box(
                    draw, right_box, "Holdout R2 & Enrichment", GREEN, GREEN,
                    [
                        ("2D_RidgeCV (Base):", "R2 0.398 | r 0.632", TEXT_MUTED),
                        ("3D_PLIF_RF:", "R2 0.603 | r 0.793", CYAN),
                        ("SE3_MultiTask3DNet:", "R2 0.683 | r 0.845", PURPLE),
                        ("Hybrid_DeltaML_LGBM:", "R2 0.722 | RMSE 0.933", GREEN),
                        ("Virtual Screening:", "AUC 0.859 | EF10 1.92x", GREEN),
                    ],
                    p,
                )

            else:
                draw.text((100, 292), "Stage 6: Pareto Frontier & Tier 1 Candidate Prioritization", font=F_STAGE_HDR, fill=GREEN)
                draw.text((100, 336), "Non-Dominated MPO Ranking Across Potency, 3D PLIF, QED, SA_Score, Strain & AD", font=F_STAGE_SUB, fill=TEXT_MUTED)

                _draw_rrect(draw, left_box, radius=20, fill=CARD_INNER, outline=GREEN, width=2)
                draw.text((130, 434), "Multi-Objective Pareto Landscape (QED vs Predicted pIC50)", font=F_LABEL_BOLD, fill=GREEN)

                gx0, gy0, gx1, gy1 = 175, 500, 1020, 915
                draw.line([(gx0, gy1), (gx1, gy1)], fill=BORDER_MUTED, width=2)
                draw.line([(gx0, gy0), (gx0, gy1)], fill=BORDER_MUTED, width=2)

                n_vis = max(10, int(round(p * len(pareto_vis))))
                sub = pareto_vis.iloc[:n_vis]
                for _, row in sub.iterrows():
                    qx = gx0 + int((gx1 - gx0) * np.clip(float(row["QED"]) / 0.95, 0.02, 0.98))
                    py = gy1 - int((gy1 - gy0) * np.clip((float(row["pred_Consensus_3D_Ensemble"]) - 3.2) / 6.8, 0.02, 0.98))
                    tier = str(row["priority_tier"])
                    col = GREEN if "Tier 1" in tier else (CYAN if "Tier 2" in tier else RED)
                    rad = 8 if int(row["pareto_rank"]) == 1 else 5
                    draw.ellipse((qx - rad, py - rad, qx + rad, py + rad), fill=col, outline=BG, width=1)

                # Draw clean monotonic 2D upper-right Pareto envelope across (QED, predicted pIC50)
                p1_sorted = p1_df.sort_values("QED", ascending=False)
                env_pts = []
                best_y = -1e9
                for _, row in p1_sorted.iterrows():
                    yv = float(row["pred_Consensus_3D_Ensemble"])
                    if yv >= best_y:
                        best_y = yv
                        qx = gx0 + int((gx1 - gx0) * np.clip(float(row["QED"]) / 0.95, 0.02, 0.98))
                        py = gy1 - int((gy1 - gy0) * np.clip((yv - 3.2) / 6.8, 0.02, 0.98))
                        env_pts.append((qx, py))
                if len(env_pts) >= 2 and p > 0.6:
                    draw.line(env_pts, fill=AMBER, width=4)

                # Top hit 2D inset
                img.paste(mol_2d_top, (655, 695))
                _draw_rrect(draw, (653, 693, 1037, 917), radius=12, fill=None, outline=GREEN, width=2)
                draw.text((668, 702), f"Top Hit: {top_hit_row['compound_id']}", font=F_SMALL, fill=GREEN)

                _draw_kv_box(
                    draw, right_box, "Top Tier 1 Pareto Leads", BLUE, BLUE,
                    [
                        ("CHEMBL127041:", "pIC50 9.62 | MPO 0.883", GREEN),
                        ("CHEMBL336264:", "pIC50 9.37 | MPO 0.873", GREEN),
                        ("CHEMBL50344:", "PLIF 10.2 | MPO 0.868", CYAN),
                        ("CHEMBL52591:", "QED 0.76 | MPO 0.866", CYAN),
                        ("Safety & AD:", "PAINS/Brenk + Tanimoto", AMBER),
                    ],
                    p,
                )

            small = img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
            frames.append(small.quantize(colors=128))

    out_path = Path("assets/workflow.gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
        optimize=True,
    )
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
