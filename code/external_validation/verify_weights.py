"""Verify that packaged external checkpoints reproduce the fixed ensemble predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import FOLDS, REPOSITORY_ROOT, dataset_root, predictions_root, public_name, read_json

sys.path.insert(0, str(REPOSITORY_ROOT / "code"))

import torch  # before other numerical libraries on Windows

from dataset_io import ensure_checkpoints, ensure_dataset
from uq_remake.models.uq_tabular import aggregate_members, predict_hetero_mc
from weight_io import FORMAT_VERSION, load_weight_checkpoint

ENSEMBLE_FIELDS = [
    "y_pred", "var_aleatoric", "var_epistemic_within", "var_epistemic_between",
    "var_epistemic_total", "var_total", "sigma_aleatoric", "sigma_epistemic_total", "sigma_total",
]


def verify_dataset(dataset: str, work_dir: Path, weights_root: Path, device: str, atol: float) -> dict:
    feature_names = read_json(dataset_root(dataset) / "metadata" / "feature_names.json")["feature_names"]
    maxima = {field: 0.0 for field in ENSEMBLE_FIELDS}
    rows = 0
    for fold in FOLDS:
        arrays = np.load(work_dir / fold / "arrays.npz")
        expected = pd.read_csv(predictions_root(dataset) / f"{fold}.csv.gz")
        if len(expected) != len(arrays["X_test"]):
            raise ValueError(f"{dataset}/{fold}: test-array and packaged-prediction lengths differ")
        manifest = read_json(work_dir / fold / "manifest.json")
        member_outputs = []
        for member in range(5):
            path = weights_root / public_name(dataset) / fold / f"member_{member}.pt"
            model, checkpoint = load_weight_checkpoint(path, device=device)
            if checkpoint["fold"] != fold or checkpoint["member"] != member:
                raise ValueError(f"{path}: fold/member metadata mismatch")
            if checkpoint["format_version"] != FORMAT_VERSION or checkpoint["mc_test_passes"] != 30:
                raise ValueError(f"{path}: inference-protocol metadata mismatch")
            if checkpoint["feature_names"] != feature_names or checkpoint["in_dim"] != arrays["X_test"].shape[1]:
                raise ValueError(f"{path}: feature schema mismatch")
            for key in ("scaler_mean", "scaler_scale"):
                saved = checkpoint[key].detach().cpu().numpy()
                reference = np.asarray(manifest[key], dtype=np.float32)
                if not np.array_equal(saved, reference):
                    raise ValueError(f"{path}: {key} differs from the fold manifest")
            output = predict_hetero_mc(model, arrays["X_test"], n_mc=checkpoint["mc_test_passes"], device=device, seed=checkpoint["seed"] + 11)
            member_outputs.append(output)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        aggregated = aggregate_members(member_outputs)
        for field in ENSEMBLE_FIELDS:
            output_field = "mu" if field == "y_pred" else field
            observed = np.asarray(aggregated[output_field], dtype=float)
            reference = expected[field].to_numpy(dtype=float)
            maximum = float(np.max(np.abs(observed - reference), initial=0.0))
            maxima[field] = max(maxima[field], maximum)
            if not np.isfinite(maximum) or maximum > atol:
                raise ValueError(f"{dataset}/{fold}/{field}: inference differs by {maximum:.3e}")
        rows += len(expected)
        print(f"[verified] {dataset}/{fold}: {len(expected)} rows", flush=True)
    return {"members": 25, "rows": rows, "max_absolute_difference": maxima, "tolerance": atol}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda"], help="canonical MC-dropout inference device")
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute inference tolerance")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Numerical checkpoint verification requires the original CUDA inference protocol")
    result = {}
    for dataset in ("bigsoldb", "lanthanide"):
        public = public_name(dataset)
        work = ensure_dataset(public) / "processed"
        weights = REPOSITORY_ROOT / "checkpoints"
        ensure_checkpoints(public)
        result[public] = verify_dataset(dataset, work, weights, args.device, args.atol)
    print(json.dumps({"status": "passed", "checkpoints": 50, "device": args.device, "datasets": result}, indent=2))


if __name__ == "__main__":
    main()
