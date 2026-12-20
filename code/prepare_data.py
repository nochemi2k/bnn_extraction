"""Extract a dataset snapshot, verify it, or rebuild it from original sources."""
from __future__ import annotations
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dataset_io import DATASETS, ensure_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--verify", action="store_true", help="verify processed stability-constant features")
    parser.add_argument("--rebuild", action="store_true", help="rebuild from raw data instead of only extracting")
    args, extra = parser.parse_known_args()
    dataset = ensure_dataset(args.dataset)
    if args.dataset == "stability_constants":
        target = ROOT / "code" / "uq_remake" / "data" / "prepare_data.py"
        sys.argv = [str(target), *(["--verify"] if args.verify else []), *extra]
        if args.verify or args.rebuild:
            runpy.run_path(str(target), run_name="__main__")
        else:
            print(f"Dataset ready: {dataset}")
    elif args.rebuild:
        name = "bigsoldb.py" if args.dataset == "bigsoldb_v2_2" else "lanthanide.py"
        target = ROOT / "code" / "external_validation" / name
        sys.argv = [str(target), "prepare", *extra]
        runpy.run_path(str(target), run_name="__main__")
    else:
        print(f"Dataset ready: {dataset}")


if __name__ == "__main__":
    main()
