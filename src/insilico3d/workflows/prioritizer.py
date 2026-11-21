"""Multi-parameter optimization (MPO), PAINS/Brenk alerts, and Pareto candidate prioritization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import FilterCatalog


def screen_structural_alerts(smiles_list: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Screen SMILES separately against RDKit PAINS (interference) and Brenk (reactive) catalogs."""
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    pains_flags: List[str] = []
    brenk_flags: List[str] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            pains_flags.append("INVALID_SMILES")
            brenk_flags.append("INVALID_SMILES")
            continue
        pm = pains_cat.GetMatches(mol)
        bm = brenk_cat.GetMatches(mol)
        pains_flags.append("; ".join(sorted({m.GetDescription() for m in pm})[:3]) if pm else "PASS")
        brenk_flags.append("; ".join(sorted({m.GetDescription() for m in bm})[:3]) if bm else "PASS")
    return pains_flags, brenk_flags


def compute_pareto_ranks(objectives: np.ndarray) -> np.ndarray:
    """Assign 1-based non-dominated Pareto front ranks (higher is better on every column)."""
    n = objectives.shape[0]
    ranks = np.zeros(n, dtype=int)
    remaining = np.arange(n)
    current_rank = 1

    while len(remaining) > 0:
        sub = objectives[remaining]
        # i is dominated if any j is >= i on all objectives and > i on at least one
        ge = sub[None, :, :] >= sub[:, None, :]  # (m, m, k) j >= i
        gt = sub[None, :, :] > sub[:, None, :]   # (m, m, k) j > i
        dominated = np.any(np.all(ge, axis=2) & np.any(gt, axis=2), axis=1)
        front_local = np.where(~dominated)[0]
        front_global = remaining[front_local]
        ranks[front_global] = current_rank
        remaining = remaining[dominated]
        current_rank += 1
    return ranks


@dataclass
class CandidatePrioritizer:
    """Ranks candidate structures using Pareto dominance, MPO desirability, alerts, and AD."""

    potency_weight: float = 0.40
    interaction_weight: float = 0.25
    mpo_weight: float = 0.20
    strain_weight: float = 0.15
    ad_similarity_threshold: float = 0.30

    @staticmethod
    def _minmax(arr: np.ndarray, invert: bool = False) -> np.ndarray:
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi - lo < 1e-8:
            norm = np.ones_like(arr, dtype=np.float32) * 0.5
        else:
            norm = (arr - lo) / (hi - lo)
        return (1.0 - norm) if invert else norm

    def prioritize(
        self,
        df: pd.DataFrame,
        potency_col: str = "pred_Consensus_3D_Ensemble",
        interface_col: str = "PLIF_score",
        uncertainty_col: str = "uncertainty_sigma",
        ad_col: str = "ad_max_tanimoto",
    ) -> pd.DataFrame:
        """Compute composite MPO score, Pareto rank, structural alerts, and Priority Tiers."""
        out = df.copy()
        pains_flags, brenk_flags = screen_structural_alerts(out["canonical_smiles"].tolist())
        out["pains_alert"] = pains_flags
        out["brenk_alert"] = brenk_flags
        out["has_pains_alert"] = out["pains_alert"] != "PASS"
        out["has_alert"] = out["has_pains_alert"]

        pot_vals = out[potency_col].to_numpy(dtype=np.float32)
        int_vals = out[interface_col].to_numpy(dtype=np.float32)
        qed_vals = out["QED"].to_numpy(dtype=np.float32)
        sa_vals = out["SA_Score"].to_numpy(dtype=np.float32)
        strain_vals = out["strain_energy"].to_numpy(dtype=np.float32)
        clash_vals = out["PLIF_clashes"].to_numpy(dtype=np.float32)

        s_pot = self._minmax(pot_vals, invert=False)
        s_int = self._minmax(int_vals, invert=False)
        s_mpo = 0.65 * np.clip(qed_vals, 0.0, 1.0) + 0.35 * np.clip((10.0 - sa_vals) / 9.0, 0.0, 1.0)
        s_strain = self._minmax(strain_vals + 2.0 * clash_vals, invert=True)

        composite = (
            self.potency_weight * s_pot
            + self.interaction_weight * s_int
            + self.mpo_weight * s_mpo
            + self.strain_weight * s_strain
        )
        # Penalize compounds with PAINS interference alerts, reactive Brenk flags, or pocket clashes
        brenk_pen = np.where(out["brenk_alert"].to_numpy() != "PASS", 0.04, 0.0)
        penalty = (
            np.where(out["has_pains_alert"].to_numpy(), 0.22, 0.0)
            + brenk_pen
            + np.where(clash_vals > 0, 0.15, 0.0)
        )
        out["mpo_priority_score"] = np.clip(composite - penalty, 0.0, 1.0)

        # Pareto objectives: [maximize potency, maximize interaction, maximize QED, minimize strain+clash]
        pareto_obj = np.column_stack([pot_vals, int_vals, qed_vals, -(strain_vals + 2.0 * clash_vals)])
        out["pareto_rank"] = compute_pareto_ranks(pareto_obj)

        if ad_col in out.columns:
            out["in_applicability_domain"] = out[ad_col] >= self.ad_similarity_threshold
        else:
            out["in_applicability_domain"] = True

        if uncertainty_col not in out.columns:
            out[uncertainty_col] = 0.0

        # Assign objective Priority Tiers
        tiers: List[str] = []
        q70 = float(np.quantile(out["mpo_priority_score"], 0.70))
        q35 = float(np.quantile(out["mpo_priority_score"], 0.35))
        for _, row in out.iterrows():
            if row["has_alert"] or row["PLIF_clashes"] > 1:
                tiers.append("Tier 3 (Low / Alert-Flagged)")
            elif (row["pareto_rank"] <= 2 or row["mpo_priority_score"] >= q70) and row["in_applicability_domain"]:
                tiers.append("Tier 1 (High Priority)")
            elif row["mpo_priority_score"] >= q35:
                tiers.append("Tier 2 (Moderate)")
            else:
                tiers.append("Tier 3 (Low / Alert-Flagged)")
        out["priority_tier"] = tiers

        return out.sort_values(
            by=["pareto_rank", "mpo_priority_score"], ascending=[True, False]
        ).reset_index(drop=True)
