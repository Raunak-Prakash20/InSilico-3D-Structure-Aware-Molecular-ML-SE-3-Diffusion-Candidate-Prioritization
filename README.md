# InSilico 3D — Structure-Aware Molecular ML, SE(3) Diffusion & Candidate Prioritization

> **SE(3)-Equivariant Deep Learning, Pairwise Geometric Transformer, Physics-Guided 3D Diffusion & Pareto MPO Candidate Prioritization**

<p align="center">
  <img src="assets/workflow.gif" alt="InSilico 3D Molecular ML & Prioritization Pipeline" width="100%" />
</p>

A modular PyTorch + RDKit research framework for modeling three-dimensional molecular structures, protein-ligand interactions, physical/geometric constraints, and multi-parameter candidate prioritization.

## Alignment with Structure-Aware AI for Chemistry

- **SE(3)-Equivariant Representation Learning (`insilico3d.models.egnn`)**: Message-passing encoder (`SE3EquivariantEncoder`) using Gaussian radial basis functions with smooth cosine cutoffs and fixed-pocket coordinate masking. Verified invariant/equivariant under arbitrary $SO(3)$ rotations and $\mathbb{R}^3$ translations.
- **Pairwise Geometric Graph Transformer (`insilico3d.models.geometric_transformer`)**: Distance-biased multi-head self-attention paired with symmetric outer-product pair updates (`GeometricGraphTransformer`), modeling intra-ligand and cross-interface spatial relationships.
- **Multi-Task Structure & Interaction Architecture (`insilico3d.models.multitask_3d`)**: `MultiTask3DNet` fuses SE(3)-equivariant 3D geometry, pairwise attention embeddings, and SE(3)-invariant chemical context to jointly predict target potency ($\text{pIC}_{50}$) with calibrated aleatoric uncertainty ($\sigma$), 6 structural/physicochemical endpoints (`cLogP`, `TPSA`, `QED`, `SA_Score`, $R_g$, $\Delta E_{\text{strain}}$), and 3D interaction interface scores (`PLIF_score`).
- **Constraint-Aware SE(3) Generative Diffusion (`insilico3d.models.diffusion_3d`)**: Zero-CoM / pocket-centered DDPM (`SE3DiffusionModel`) with differentiable physics guidance minimizing covalent bond-length deviations, intramolecular clashes, and receptor-ligand steric clashes during reverse sampling.
- **Computational Candidate Prioritization (`insilico3d.workflows.prioritizer`)**: Non-dominated Pareto frontier ranking, composite MPO desirability, separated RDKit PAINS (assay interference) and Brenk (reactive motif) screening, Tanimoto Applicability Domain checks, and objective Priority Tiers (Tier 1 / 2 / 3).
- **Scalable Training & Co-Folding Interoperability (`insilico3d.training`, `insilico3d.data`)**: Paginated ChEMBL REST + multi-process 3D conformer curation, disk-cached PyTorch graph datasets, Bemis-Murcko scaffold & strict temporal splitting, AMP + PyTorch `DistributedDataParallel` (`torchrun`) support, `.pdb`/`.cif`/`.sdf` parsers, and Boltz-2 YAML / AlphaFold 3 JSON I/O.

## System Design & Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Structural Curation and 3D Complex Graphs"]
        A["PDB / mmCIF Pocket + ChEMBL Bioactivities"] --> B["RDKit Standardization + ETKDGv3 + MMFF94s Strain"]
        B --> C["Pocket Alignment + 3D PLIF Contacts"]
        C --> D["3D Complex Graph (24-d Nodes, 5.5 A RBF Edges, 136-d Context) + Scaffold Split"]
    end

    subgraph Models["2. SE(3)-Equivariant Multi-Task & Diffusion Models"]
        D --> E["SE3EquivariantEncoder (Fixed-Pocket Masking)"]
        E --> F["GeometricGraphTransformer (Pairwise Attention + Outer-Product Updates)"]
        F --> G["MultiTask3DNet (pIC50 + Sigma, 6 PhysChem/3D Props, PLIF Score)"]
        D --> H["SE3DiffusionModel (Pocket-Centered Zero-CoM DDPM)"]
        H --> I["Physics Guidance (Covalent Bond + Intra Repulsion + Clash Avoidance)"]
    end

    subgraph Screening["3. Hybrid Delta-ML & Candidate Prioritization"]
        G --> J["3D Embeddings + 2D/3D/PLIF + Morgan FP"]
        J --> K["Hybrid Delta-ML LightGBM / RidgeCV + Consensus 3D Ensemble"]
        K --> L["Pareto Frontier + MPO + PAINS/Brenk + Tanimoto AD"]
        L --> M["Tier 1 / Tier 2 / Tier 3 Prioritized Candidates"]
    end

    style Ingestion fill:#161b22,stroke:#58a6ff,color:#f0f6fc
    style Models fill:#161b22,stroke:#3fb950,color:#f0f6fc
    style Screening fill:#161b22,stroke:#bc8cff,color:#f0f6fc
```

| Layer | Tensor / Feature Contract | Design Role |
| :--- | :--- | :--- |
| **Complex Graph** | Nodes `(N, 24)`, Edges `(2, E)` across `7` bond/interface types, `136-d` invariant Morgan+phys vector | Encodes ligand topology, nearest `48` pocket heavy atoms (`5.5 Å` cutoff), and equilibrium covalent lengths |
| **SE(3) Encoder** | `24`-basis Gaussian RBF with cosine cutoff; normalized equivariant coordinate updates | Preserves $SO(3)$ rotation & $\mathbb{R}^3$ translation symmetry (`< 1e-4` verified) while keeping pocket fixed |
| **Pairwise Transformer** | Dense `(B, N, N, 32)` pair representation + `4`-head distance-biased attention | Captures non-local intra-ligand and cross-interface protein-ligand interactions |
| **Multi-Task Heads** | Kendall homoscedastic uncertainty loss across potency (`0.7*MSE + 0.3*NLL`), `6` props, & `PLIF` | Prevents variance collapse while learning calibrated $\sigma$ uncertainty and shared 3D embeddings |
| **Constraint Diffusion** | `35`-step cosine DDPM in pocket-centered zero-CoM frame with analytical energy gradients | Enforces covalent bond geometry (`0.536 Å` RMSE), `0.00` intra clashes, and `5.2x` fewer pocket clashes |
| **Prioritization Engine** | `4`-objective non-dominated Pareto front + composite MPO + PAINS/Brenk + Tanimoto AD | Ranks candidates objectively into Tier 1 / 2 / 3 with zero train/test scaffold leakage |

## Repository Structure

```text
InSilico/
├── configs/
│   └── egfr_benchmark.json          # Reproducible experiment & prioritization config
├── src/insilico3d/
│   ├── cli.py                       # CLI (`run-benchmark`, `prioritize`)
│   ├── data/
│   │   ├── structures.py            # PDB/mmCIF/SDF parsing, ETKDGv3+MMFF94s, Boltz/AF3 I/O
│   │   ├── interactions.py          # 3D PLIF (H-bonds, pi-stacking, clashes) & constraint metrics
│   │   ├── graph_builder.py         # Unified ligand+pocket 3D spatial graph tensors
│   │   ├── dataset.py               # Cached PyTorch Dataset, collation, scaffold/temporal splits
│   │   └── benchmark_curator.py     # Paginated ChEMBL + RCSB PDB parallel 3D curation
│   ├── models/
│   │   ├── egnn.py                  # SE(3)-equivariant encoder & Gaussian RBF layers
│   │   ├── geometric_transformer.py # Pairwise geometric attention & pair updates
│   │   ├── multitask_3d.py          # Multi-task potency + property + interface architecture
│   │   └── diffusion_3d.py          # Zero-CoM SE(3) DDPM with bond/intra/pocket guidance
│   ├── training/
│   │   ├── trainer.py               # Homoscedastic multi-task & diffusion trainers (AMP/DDP-ready)
│   │   └── ensemble.py              # Hybrid Delta-ML & classical 2D/3D/PLIF + ROC-AUC/EF@10%
│   └── workflows/
│       ├── prioritizer.py           # Pareto frontier, MPO scoring, PAINS/Brenk alerts, Tiers
│       └── reporting.py             # Publication plots & GFM technical report builder
└── tests/
    ├── test_se3_equivariance.py     # Exact SO(3)/R3 equivariance & invariance verification
    ├── test_structures_and_interactions.py
    └── test_training_and_prioritization.py
```

## Quickstart & Testing

Install in editable mode and run the verification suite (`pytest`, **9/9 passing**):

```bash
pip install -e .[dev]
pytest
```

Run the end-to-end 3D EGFR kinase (`PDB: 1M17` + `ChEMBL: CHEMBL203`, $N=800$) benchmark:

```bash
python -m insilico3d.cli run-benchmark --config configs/egfr_benchmark.json --output-dir outputs/egfr_benchmark
```

For multi-GPU / distributed training environments, `insilico3d.training.trainer.init_distributed_if_needed()` automatically initializes `DistributedDataParallel` when launched via `torchrun`:

```bash
torchrun --nproc_per_node=4 -m insilico3d.cli run-benchmark --config configs/egfr_benchmark.json --output-dir outputs/egfr_benchmark
```

## Verified Benchmark Summary (EGFR `PDB: 1M17` + `CHEMBL203`, $N=800$)

Evaluated strictly on the held-out **Bemis-Murcko scaffold test split** ($N_{\text{test}} = 122$, zero scaffold overlap with Train = 556 / Val = 122). Virtual screening enrichment (`ROC_AUC` and `EF_10pct`) is measured for identifying potent binders ($\text{pIC}_{50} \ge 7.0$, i.e., $\text{IC}_{50} \le 100\text{ nM}$):

| Model | $R^2$ | RMSE | MAE | Pearson $r$ | Spearman $\rho$ | ROC-AUC | EF@10% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hybrid_DeltaML_LightGBM` | **0.722** | **0.933** | **0.743** | 0.852 | 0.757 | 0.841 | **1.918** |
| `Consensus_3D_Ensemble` | 0.720 | 0.936 | 0.745 | **0.853** | 0.762 | 0.849 | **1.918** |
| `Hybrid_DeltaML_RidgeCV` | 0.713 | 0.948 | 0.746 | 0.850 | **0.769** | **0.859** | **1.918** |
| `SE3_MultiTask3DNet` | 0.683 | 0.996 | 0.795 | 0.845 | 0.757 | 0.850 | **1.918** |
| `3D_PLIF_RandomForest` | 0.603 | 1.114 | 0.907 | 0.793 | 0.685 | 0.812 | 1.726 |
| `3D_PLIF_ElasticNetCV` | 0.575 | 1.153 | 0.945 | 0.765 | 0.666 | 0.821 | 1.726 |
| `3D_PLIF_LightGBM` | 0.573 | 1.155 | 0.912 | 0.765 | 0.654 | 0.804 | 1.151 |
| `2D_RidgeCV` | 0.398 | 1.372 | 1.090 | 0.632 | 0.587 | 0.762 | 1.343 |

### Physics-Guided vs. Unconstrained SE(3) Diffusion (Validation Split)

| Sampling Mode | Bond Length RMSE (Å) | Bond Violation Rate | Intra Clashes | Pocket Clashes |
| :--- | ---: | ---: | ---: | ---: |
| Unconstrained SE(3) DDPM | 5.733 | **0.748** | 1.50 | 17.00 |
| Physics-Guided SE(3) DDPM | **0.536** | 0.821 | **0.00** | **3.25** |
