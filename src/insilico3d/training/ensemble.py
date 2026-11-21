"""Hybrid 3D+2D ensemble benchmarking, Delta-ML calibration, virtual screening metrics, and AD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DESC_2D_COLS = [
    "MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "Fsp3",
    "HeavyAtoms", "Rings", "AromaticRings", "AliphaticRings", "QED", "SA_Score", "CNS_MPO",
]
DESC_3D_COLS = [
    "Rg", "Asphericity", "Spherocity", "InertialShapeFactor", "NPR1", "NPR2", "strain_energy",
]
PLIF_COLS = [
    "PLIF_hbonds", "PLIF_hydrophobic", "PLIF_pi_stacking",
    "PLIF_salt_bridges", "PLIF_halogen_bonds", "PLIF_clashes",
    "PLIF_interface_density", "PLIF_score",
]


def compute_morgan_matrix(smiles_list: Sequence[str], radius: int = 2, fp_size: int = 256) -> np.ndarray:
    """Compute dense Morgan count/bit matrix (N, fp_size) for hybrid multi-modal modeling."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    arr = np.zeros((len(smiles_list), fp_size), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            arr[i] = gen.GetFingerprintAsNumPy(m)
    return arr


def compute_tanimoto_ad(
    train_smiles: Sequence[str],
    query_smiles: Sequence[str],
    radius: int = 2,
    fp_size: int = 2048,
) -> np.ndarray:
    """Compute max Morgan Tanimoto similarity of each query compound to the training set."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    train_fps = []
    for smi in train_smiles:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            train_fps.append(gen.GetFingerprint(m))

    sims = np.zeros(len(query_smiles), dtype=np.float32)
    for i, smi in enumerate(query_smiles):
        m = Chem.MolFromSmiles(smi)
        if m is None or not train_fps:
            continue
        qfp = gen.GetFingerprint(m)
        sims[i] = max(DataStructs.BulkTanimotoSimilarity(qfp, train_fps))
    return sims


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    active_threshold: float = 7.0,
) -> Dict[str, float]:
    """Compute R2, RMSE, MAE, Pearson r, Spearman rho, ROC-AUC (pIC50 >= 7), and EF@10%."""
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 else 0.0

    y_bin = (y_true >= active_threshold).astype(int)
    if 0 < y_bin.sum() < len(y_bin):
        roc = float(roc_auc_score(y_bin, y_pred))
        n = len(y_bin)
        k = max(2, int(round(0.10 * n)))
        top_idx = np.argsort(y_pred)[::-1][:k]
        base_rate = y_bin.mean()
        ef10 = float((y_bin[top_idx].mean()) / max(base_rate, 1e-8))
    else:
        roc = float("nan")
        ef10 = float("nan")

    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "Pearson_r": pr,
        "Spearman_rho": sr,
        "ROC_AUC": roc,
        "EF_10pct": ef10,
    }


@dataclass
class HybridEnsembleComparator:
    """Benchmarks 3D neural, 2D/3D descriptor, PLIF, and Delta-ML hybrid ensembles on holdout test."""

    seed: int = 42

    def fit_and_benchmark(
        self,
        df: pd.DataFrame,
        neural_potency: np.ndarray,
        neural_interface: np.ndarray,
        neural_embeddings: np.ndarray,
        target_col: str = "pIC50",
        split_col: str = "split",
        bundle_path: str | None = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
        """Fit models on train+val and evaluate strictly on held-out test split."""
        train_mask = df[split_col].isin(["train", "val"]).to_numpy()
        test_mask = (df[split_col] == "test").to_numpy()

        y_all = df[target_col].to_numpy(dtype=np.float32)
        y_train, y_test = y_all[train_mask], y_all[test_mask]

        x_2d = df[DESC_2D_COLS].to_numpy(dtype=np.float32)
        x_3d = df[DESC_2D_COLS + DESC_3D_COLS + PLIF_COLS].to_numpy(dtype=np.float32)
        x_fp = compute_morgan_matrix(df["canonical_smiles"].tolist(), fp_size=256)
        x_hybrid = np.column_stack([
            x_3d,
            x_fp,
            neural_potency[:, None],
            neural_interface[:, None],
            neural_embeddings[:, :16],
        ])

        models = {
            "2D_RidgeCV": (
                Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-2, 3, 20)))]),
                x_2d,
            ),
            "3D_PLIF_ElasticNetCV": (
                Pipeline([("scaler", StandardScaler()), ("reg", ElasticNetCV(cv=5, random_state=self.seed, max_iter=5000))]),
                x_3d,
            ),
            "3D_PLIF_RandomForest": (
                RandomForestRegressor(n_estimators=250, max_depth=10, min_samples_leaf=3, random_state=self.seed, n_jobs=-1),
                x_3d,
            ),
            "3D_PLIF_LightGBM": (
                LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=23,
                    min_child_samples=8,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.seed,
                    verbose=-1,
                ),
                x_3d,
            ),
            "Hybrid_DeltaML_RidgeCV": (
                Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-1, 4, 25)))]),
                x_hybrid,
            ),
            "Hybrid_DeltaML_LightGBM": (
                LGBMRegressor(
                    n_estimators=250,
                    learning_rate=0.04,
                    num_leaves=31,
                    min_child_samples=8,
                    subsample=0.8,
                    colsample_bytree=0.6,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    random_state=self.seed,
                    verbose=-1,
                ),
                x_hybrid,
            ),
        }

        benchmark_rows: List[Dict[str, object]] = []
        nn_metrics = compute_regression_metrics(y_test, neural_potency[test_mask])
        benchmark_rows.append({"Model": "SE3_MultiTask3DNet", "Split": "test", "N": int(test_mask.sum()), **nn_metrics})

        fitted_models: Dict[str, object] = {}
        pred_dict: Dict[str, np.ndarray] = {"pred_SE3_MultiTask3DNet": neural_potency}

        for name, (est, x_mat) in models.items():
            est.fit(x_mat[train_mask], y_train)
            all_pred = est.predict(x_mat)
            test_metrics = compute_regression_metrics(y_test, all_pred[test_mask])
            benchmark_rows.append({"Model": name, "Split": "test", "N": int(test_mask.sum()), **test_metrics})
            fitted_models[name] = est
            pred_dict[f"pred_{name}"] = all_pred

        # Consensus 3D Ensemble blending SE(3) neural predictions with Hybrid Delta-ML LightGBM + RidgeCV
        consensus = (
            0.30 * neural_potency
            + 0.45 * pred_dict["pred_Hybrid_DeltaML_LightGBM"]
            + 0.25 * pred_dict["pred_Hybrid_DeltaML_RidgeCV"]
        )
        cons_metrics = compute_regression_metrics(y_test, consensus[test_mask])
        benchmark_rows.append({"Model": "Consensus_3D_Ensemble", "Split": "test", "N": int(test_mask.sum()), **cons_metrics})
        pred_dict["pred_Consensus_3D_Ensemble"] = consensus

        metrics_df = pd.DataFrame(benchmark_rows).sort_values(by="RMSE", ascending=True).reset_index(drop=True)

        out_df = df.copy()
        for col, arr in pred_dict.items():
            out_df[col] = arr
        out_df["ad_max_tanimoto"] = compute_tanimoto_ad(
            df.loc[train_mask, "canonical_smiles"].tolist(),
            df["canonical_smiles"].tolist(),
        )

        if bundle_path is not None:
            joblib.dump({"models": fitted_models, "desc_2d": DESC_2D_COLS, "desc_3d": DESC_3D_COLS, "plif": PLIF_COLS}, bundle_path)

        return metrics_df, out_df, fitted_models
