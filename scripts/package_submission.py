"""Create the clean Overleaf upload archive from an explicit allowlist."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "JCIM_tex"
OUTPUT = ROOT / "JCIM_submission.zip"
MAIN_FIGURES = [
    "fig1.pdf",
    "figure2_error_ordering.pdf",
    "figure3_external_validation.pdf",
    "fig4.pdf",
    "figure5_groupwise_retention.pdf",
]
SI_FIGURES = [
    "figS1_dataset_breakdown.pdf",
    "figS2_model_predictions.pdf",
    "figS3_uncertainty_by_regime.pdf",
    "figS4_selectivity_construction.pdf",
    "figS5_raw_versus_normalized.pdf",
    "figS6_pooled_score_inventory.pdf",
    "figS7_aggregation_decomposition.pdf",
    "figS8_embedding_retention.pdf",
    "figS9_robustness.pdf",
    "figS10_acquisition_threshold_sensitivity.pdf",
]
files = [
    SOURCE / "README.md",
    SOURCE / "main" / "main.tex",
    SOURCE / "main" / "references.bib",
    SOURCE / "si" / "si.tex",
]
files += [SOURCE / "main" / "figures" / name for name in MAIN_FIGURES]
files += [SOURCE / "si" / "figures" / name for name in SI_FIGURES]

missing = [str(path) for path in files if not path.is_file()]
if missing:
    raise SystemExit("Missing submission files:\n" + "\n".join(missing))

with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in files:
        archive.write(path, path.relative_to(SOURCE).as_posix())

with zipfile.ZipFile(OUTPUT) as archive:
    if archive.testzip() is not None:
        raise SystemExit("ZIP integrity check failed")
    names = archive.namelist()
    if len(names) != len(files):
        raise SystemExit("ZIP file-count mismatch")
print(f"Created {OUTPUT.name}: {len(files)} files, {OUTPUT.stat().st_size:,} bytes")
print("Included two TeX documents, one bibliography, five main figures, and ten SI figures")
