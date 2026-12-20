"""Train the fixed scientific models without overwriting canonical predictions."""
from __future__ import annotations
import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dataset_io import DATASETS, ensure_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--retrain", action="store_true", help="force retraining of external models")
    args, extra = parser.parse_known_args()
    ensure_dataset(args.dataset)
    if args.dataset == "stability_constants":
        target = ROOT / "code" / "uq_remake" / "training" / "run_active_grid.py"
        sys.argv = [str(target), "--dataset", "DS2", "--families", "HETERO_MLPENS5", *extra]
    else:
        name = "bigsoldb.py" if args.dataset == "bigsoldb_v2_2" else "lanthanide.py"
        target = ROOT / "code" / "external_validation" / name
        sys.argv = [str(target), "train", *(["--retrain"] if args.retrain else []), *extra]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
