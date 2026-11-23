"""Verify the committed release from an automatically cleaned fresh local clone."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)

with tempfile.TemporaryDirectory(prefix="_tmp_release_clone_", dir=ROOT) as temporary:
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        ["git", "clone", "--quiet", "--no-hardlinks", str(ROOT), temporary],
        check=True, env=env,
    )
    subprocess.run(
        [str(PYTHON), "external_validation/verify.py"],
        cwd=temporary, check=True, env=env,
    )
    print("Fresh-clone release verification passed; temporary clone removed")
