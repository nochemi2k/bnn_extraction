"""Numerical comparison helpers and fixed-prediction verification entry point."""
from __future__ import annotations

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]


def assert_json_close(observed, expected, path: str = "root") -> None:
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or observed.keys() != expected.keys():
            raise ValueError(f"JSON structure mismatch at {path}")
        for key in expected:
            assert_json_close(observed[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(observed, list) or len(observed) != len(expected):
            raise ValueError(f"JSON list mismatch at {path}")
        for index, (left, right) in enumerate(zip(observed, expected)):
            assert_json_close(left, right, f"{path}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(observed, (int, float)) or not np.isclose(observed, expected, rtol=0, atol=1e-12):
            raise ValueError(f"JSON numeric mismatch at {path}: {observed} != {expected}")
    elif observed != expected:
        raise ValueError(f"JSON value mismatch at {path}: {observed} != {expected}")


def compare_file(candidate: Path, reference: Path) -> None:
    if candidate.suffix == ".json":
        assert_json_close(json.loads(candidate.read_text(encoding="utf-8")), json.loads(reference.read_text(encoding="utf-8")))
    elif candidate.suffix in {".csv", ".gz"}:
        observed = pd.read_csv(candidate)
        expected = pd.read_csv(reference)
        try:
            pd.testing.assert_frame_equal(observed, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
        except AssertionError as exc:
            raise ValueError(f"Table mismatch beyond 1e-12 absolute tolerance: {candidate}") from exc
    elif candidate.read_bytes() != reference.read_bytes():
        raise ValueError(f"File mismatch: {candidate}")


def main() -> None:
    runpy.run_path(str(REPOSITORY_ROOT / "code" / "evaluate.py"), run_name="__main__")


if __name__ == "__main__":
    main()
