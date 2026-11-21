"""Unified CLI entrypoint for InSilico 3D modeling and candidate prioritization workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import torch

from .data.benchmark_curator import curate_egfr_benchmark
from .data.dataset import InSilico3DDataset
from .data.structures import load_sdf_molecules, parse_pdb_pocket
from .models.diffusion_3d import SE3DiffusionModel
from .models.multitask_3d import MultiTask3DNet
from .training.ensemble import HybridEnsembleComparator
from .training.trainer import predict_multitask, set_seed, train_diffusion_model, train_multitask_model
from .workflows.prioritizer import CandidatePrioritizer
from .workflows.reporting import build_markdown_report, generate_benchmark_plots


def run_benchmark(config_path: str | Path, output_dir: str | Path) -> Dict[str, Any]:
    """Execute the full end-to-end 3D modeling, diffusion, and prioritization benchmark."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"

    bcfg = cfg["benchmark"]
    df, pocket, sdf_path, source_note = curate_egfr_benchmark(
        data_dir=data_dir,
        pdb_id=bcfg["pdb_id"],
        ligand_resname=bcfg["ligand_resname"],
        chembl_target_id=bcfg["chembl_target_id"],
        max_compounds=int(bcfg["max_compounds"]),
        pocket_radius=float(bcfg["pocket_radius_angstrom"]),
        num_conformers=int(bcfg["num_conformers"]),
        seed=seed,
    )
    mols = load_sdf_molecules(sdf_path)

    mcfg = cfg["model"]
    full_ds = InSilico3DDataset.from_records(
        df,
        mols,
        pocket=pocket,
        cutoff_angstrom=float(mcfg["cutoff_angstrom"]),
        cache_path=data_dir / "cache" / "egfr_graphs.pt",
    )

    train_idx = [i for i, s in enumerate(df["split"]) if s == "train"]
    val_idx = [i for i, s in enumerate(df["split"]) if s == "val"]
    test_idx = [i for i, s in enumerate(df["split"]) if s == "test"]

    def _subset(indices: list[int]) -> InSilico3DDataset:
        return InSilico3DDataset(
            graphs=[full_ds.graphs[i] for i in indices],
            potency=full_ds.potency[indices].numpy(),
            properties=full_ds.properties[indices].numpy(),
            interface_scores=full_ds.interface_scores[indices].numpy(),
            compound_ids=[full_ds.compound_ids[i] for i in indices],
        )

    train_ds = _subset(train_idx)
    val_ds = _subset(val_idx)
    test_ds = _subset(test_idx)

    # 1. Train MultiTask3DNet (SE(3) EGNN + Pairwise Geometric Transformer)
    mt_model = MultiTask3DNet(
        hidden_dim=int(mcfg["hidden_dim"]),
        num_egnn_layers=int(mcfg["num_egnn_layers"]),
        num_transformer_layers=int(mcfg["num_transformer_layers"]),
        num_heads=int(mcfg["num_heads"]),
        num_rbf=int(mcfg["num_rbf"]),
        cutoff=float(mcfg["cutoff_angstrom"]),
        dropout=float(mcfg["dropout"]),
    )
    tcfg = cfg["training"]
    mt_res = train_multitask_model(
        mt_model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=int(tcfg["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        grad_clip=float(tcfg["grad_clip"]),
        use_amp=bool(tcfg["use_amp"]),
        checkpoint_path=out_dir / "checkpoints" / "multitask_3d.pt",
        seed=seed,
    )

    # Predict across full dataset with strictly isolated trained weights
    preds = predict_multitask(
        mt_model, full_ds, mt_res["pot_scaler"], mt_res["prop_scaler"], mt_res["inter_scaler"]
    )

    # 2. Hybrid Delta-ML & Classical 2D/3D/PLIF Ensemble Comparison on Holdout Test
    comp = HybridEnsembleComparator(seed=seed)
    bench_df, pred_df, _ = comp.fit_and_benchmark(
        df=df,
        neural_potency=preds["pred_potency"],
        neural_interface=preds["pred_interface"],
        neural_embeddings=preds["embeddings"],
        bundle_path=str(out_dir / "checkpoints" / "hybrid_ensemble.joblib"),
    )
    pred_df["uncertainty_sigma"] = preds["uncertainty_sigma"]
    bench_df.to_csv(out_dir / "benchmark_metrics.csv", index=False)
    pred_df.to_csv(out_dir / "predictions_all.csv", index=False)

    # 3. Train Constraint-Aware SE(3) Diffusion Model & Benchmark Physical Constraints
    dcfg = cfg["diffusion"]
    diff_model = SE3DiffusionModel(
        hidden_dim=int(dcfg["hidden_dim"]),
        num_layers=int(dcfg["num_layers"]),
        timesteps=int(dcfg["timesteps"]),
        cutoff=float(mcfg["cutoff_angstrom"]),
    )
    diff_res = train_diffusion_model(
        diff_model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=int(dcfg["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        lr=float(dcfg["lr"]),
        bond_guidance_weight=float(dcfg["bond_guidance_weight"]),
        clash_guidance_weight=float(dcfg["clash_guidance_weight"]),
        checkpoint_path=out_dir / "checkpoints" / "se3_diffusion.pt",
        seed=seed,
    )

    # 4. Candidate Prioritization via Pareto Frontier + MPO + Structural Alerts
    pcfg = cfg["prioritization"]
    prioritizer = CandidatePrioritizer(
        potency_weight=float(pcfg["potency_weight"]),
        interaction_weight=float(pcfg["interaction_weight"]),
        mpo_weight=float(pcfg["mpo_weight"]),
        strain_weight=float(pcfg["strain_weight"]),
        ad_similarity_threshold=float(pcfg["ad_similarity_threshold"]),
    )
    prioritized_df = prioritizer.prioritize(pred_df)
    prioritized_df.to_csv(out_dir / "prioritized_candidates.csv", index=False)

    # 5. Publication Figures & GFM Report
    plot_paths = generate_benchmark_plots(
        history_mt=mt_res["history"],
        diffusion_eval=diff_res,
        pred_df=pred_df,
        prioritized_df=prioritized_df,
        out_dir=out_dir,
    )
    split_counts = {
        "train": len(train_idx),
        "val": len(val_idx),
        "test": len(test_idx),
    }
    report_path = build_markdown_report(
        out_path=out_dir / "benchmark_report.md",
        source_note=source_note,
        n_total=len(df),
        split_counts=split_counts,
        benchmark_df=bench_df,
        diffusion_eval=diff_res,
        prioritized_df=prioritized_df,
        plot_paths=plot_paths,
    )

    return {
        "report_path": str(report_path),
        "benchmark_df": bench_df,
        "diffusion_eval": diff_res,
        "prioritized_df": prioritized_df,
        "pdb_path": str(data_dir / "raw" / f"{bcfg['pdb_id']}.pdb"),
        "sdf_path": str(sdf_path),
        "plot_paths": {k: str(v) for k, v in plot_paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="InSilico 3D Molecular ML & Prioritization CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("run-benchmark", help="Run full EGFR 3D ML + diffusion + prioritization benchmark")
    p_bench.add_argument("--config", default="configs/egfr_benchmark.json")
    p_bench.add_argument("--output-dir", default="outputs/egfr_benchmark")

    p_prio = sub.add_parser("prioritize", help="Prioritize an existing scored candidate CSV")
    p_prio.add_argument("--input-csv", required=True)
    p_prio.add_argument("--output-csv", required=True)
    p_prio.add_argument("--potency-col", default="pred_Consensus_3D_Ensemble")

    args = parser.parse_args()
    if args.command == "run-benchmark":
        res = run_benchmark(args.config, args.output_dir)
        print(f"Benchmark complete. Report written to: {res['report_path']}")
        print(res["benchmark_df"].to_string(index=False))
    elif args.command == "prioritize":
        df = pd.read_csv(args.input_csv)
        prio = CandidatePrioritizer().prioritize(df, potency_col=args.potency_col)
        prio.to_csv(args.output_csv, index=False)
        print(f"Prioritized {len(prio)} candidates -> {args.output_csv}")


if __name__ == "__main__":
    main()
