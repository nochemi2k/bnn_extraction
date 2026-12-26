"""Rebuild fold-local RDKit selections, feature matrices, and train-only scalers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_schema
from uq_remake.data import descriptor_audit as da
from uq_remake.data.feature_schema import DS1_CONTINUOUS_COLS, METAL_PROP_COLS
from uq_remake.data.metal_props import metal_props_matrix
from uq_remake.data.rdkit_features import fit_fold_preprocessor


def select_descriptors(train_ligands: pd.Series) -> dict:
    """Apply the original target-free filter to repeated outer-training rows."""
    audit = da.audit_rdkit_descriptors(
        train_ligands.astype(str).reset_index(drop=True), dataset="DS2_fold_local"
    )
    return da.select_rdkit_descriptors(audit)


def build_feature_matrix(ds2: pd.DataFrame, selected_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Assemble selected RDKit descriptors followed by the canonical 27 columns."""
    smiles = ds2["ligand_smiles"].astype(str)
    unique_smiles = sorted(smiles.unique())
    full = da.raw_rdkit_matrix(pd.Series(unique_smiles))
    full_position = {name: index for index, name in enumerate(da.RDKIT_FULL_DESCRIPTOR_NAMES)}
    row_position = {name: index for index, name in enumerate(unique_smiles)}
    rows = np.fromiter((row_position[value] for value in smiles), dtype=int, count=len(ds2))
    columns = [full_position[name] for name in selected_names]
    ligand = full[np.ix_(rows, columns)].copy()
    if not np.isfinite(ligand).all() or np.any(np.abs(ligand) > da.FEATURE_ABS_MAX):
        raise ValueError("Selected RDKit features contain non-finite or extreme values")

    work = ds2.copy()
    work["metal_el"] = work["metal_x"].astype(str)
    work["metal_oxidation_state"] = work["metal_oxidation_state_x"]
    work["complex_charge"] = work["complex_charge_x"]
    for column in METAL_PROP_COLS:
        work[column] = work[f"{column}_x"]
    metal_x = metal_props_matrix(work, metal_el_col="metal_el")
    continuous = work[DS1_CONTINUOUS_COLS].to_numpy(dtype=float)
    metal_y = metal_props_matrix(
        work,
        metal_el_col="metal_y",
        ox_col="metal_oxidation_state_y",
        source_cols={column: f"{column}_y" for column in METAL_PROP_COLS},
        reset_report=False,
    )
    extra = work[["metal_oxidation_state_y", "complex_charge_y"]].to_numpy(dtype=float)
    matrix = np.hstack([ligand, metal_x, continuous, metal_y, extra]).astype(np.float64)
    names = (
        [f"rdkit_{name}" for name in selected_names]
        + list(METAL_PROP_COLS)
        + list(DS1_CONTINUOUS_COLS)
        + [f"{column}_y" for column in METAL_PROP_COLS]
        + ["metal_oxidation_state_y", "complex_charge_y"]
    )
    if matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        raise ValueError("Invalid fold-local feature matrix")
    return matrix, names


def rebuild_fold(ds2: pd.DataFrame, split: dict, fold: str, *, selection: bool = False) -> dict:
    """Reconstruct one fold and compare it with its packaged schema and scaler."""
    schema = load_schema(fold)
    train_idx = np.asarray(split["train_idx"], dtype=int)
    if selection:
        selected = select_descriptors(ds2.iloc[train_idx]["ligand_smiles"])["selected_names"]
        if selected != list(schema["selected_names"]):
            raise ValueError(f"{fold}: rebuilt descriptor selection differs")
    matrix, names = build_feature_matrix(ds2, list(schema["selected_names"]))
    if names != list(schema["feature_columns"]):
        raise ValueError(f"{fold}: rebuilt feature names differ")
    rebuilt = fit_fold_preprocessor(matrix[train_idx])
    from common import load_preprocessor
    packaged = load_preprocessor(fold)
    mean_difference = float(np.max(np.abs(
        np.asarray(rebuilt["scaler_mean"]) - np.asarray(packaged["scaler_mean"])
    )))
    scale_difference = float(np.max(np.abs(
        np.asarray(rebuilt["scaler_scale"]) - np.asarray(packaged["scaler_scale"])
    )))
    if not np.allclose(rebuilt["scaler_mean"], packaged["scaler_mean"], rtol=0, atol=1e-10):
        raise ValueError(f"{fold}: rebuilt scaler mean differs")
    if not np.allclose(rebuilt["scaler_scale"], packaged["scaler_scale"], rtol=0, atol=1e-10):
        raise ValueError(f"{fold}: rebuilt scaler scale differs")
    return {
        "feature_shape": list(matrix.shape),
        "selection_rebuilt": bool(selection),
        "scaler_mean_max_abs_difference": mean_difference,
        "scaler_scale_max_abs_difference": scale_difference,
        "absolute_tolerance": 1e-10,
    }
