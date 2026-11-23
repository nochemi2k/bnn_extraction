"""Audit staged release files for scratch content and GitHub size limits."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 100 * 1024 * 1024
errors = []
result = subprocess.run(
    ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
    cwd=ROOT, check=True, capture_output=True,
)
names = [name.decode("utf-8") for name in result.stdout.split(b"\0") if name]
prohibited_parts = {
    "__pycache__", ".kimi-latex", "build", "revision_draft", "submission_candidate",
    "work_reference", "work_target", "external_smoke", "external_weighted", "smoke_a",
}
prohibited_text = [
    b"C:\\Users\\", b"C:/Users/", b"/Users/", b"results/external_smoke",
    b"submission_candidate", b"work_reference", b"work_target",
]
for name in names:
    path = ROOT / name
    if prohibited_parts.intersection(Path(name).parts):
        errors.append(f"Scratch path staged: {name}")
    if name.startswith("data/external/"):
        errors.append(f"Raw external data staged: {name}")
    if path.suffix.lower() in {".docx", ".zip", ".pyc"}:
        errors.append(f"Non-release artifact staged: {name}")
    if not path.is_file():
        errors.append(f"Staged file missing locally: {name}")
        continue
    size = path.stat().st_size
    if size > LIMIT:
        attr = subprocess.run(
            ["git", "check-attr", "filter", "--", name],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
        if not attr.endswith(": lfs"):
            errors.append(f"Non-LFS file exceeds 100 MiB: {name} ({size:,} bytes)")
    if name != "scripts/audit_staged_release.py" and path.suffix.lower() in {".py", ".md", ".tex", ".bib", ".json", ".yaml", ".yml", ".cff", ".csv"}:
        content = path.read_bytes()
        for marker in prohibited_text:
            if marker in content:
                errors.append(f"Local or superseded path in {name}: {marker.decode()}")

weights = [name for name in names if name.startswith("external_validation/weights/") and name.endswith(".pt")]
print(f"Audited {len(names)} staged additions or modifications")
print(f"Staged external checkpoints: {len(weights)} (existing tracked checkpoints need not be restaged)")
for error in errors:
    print(f"ERROR: {error}")
print(f"STAGED RELEASE AUDIT: {len(errors)} error(s)")
raise SystemExit(bool(errors))
