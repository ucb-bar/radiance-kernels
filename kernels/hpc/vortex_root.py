"""The pinned Vortex checkout that some generators read their inputs from.

Code that reproduces a Vortex test input (the spmv_jds test reads Parboil's 1138_bus matrix from
vortexgpgpu/vortex) reads it from a local clone at a pinned commit, named by VORTEX_ROOT:

    git clone https://github.com/vortexgpgpu/vortex
    export VORTEX_ROOT=$PWD/vortex      # must contain commit REVISION below

The files are read with `git show REVISION:<path>`, so the clone may have any branch checked out.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

REPOSITORY = "https://github.com/vortexgpgpu/vortex"
#: The commit every pinned input hash below and in the generators was taken from.
REVISION = "b447578d9f3bb116d658c614cf3407153f0536da"
ENV_VAR = "VORTEX_ROOT"


def root() -> Path:
    """The checkout named by VORTEX_ROOT, or a SystemExit saying how to provide one."""
    value = os.environ.get(ENV_VAR)
    if not value:
        raise SystemExit(
            f"{ENV_VAR} is not set.  This generator reads its inputs from Vortex:\n"
            f"  git clone {REPOSITORY}\n  export {ENV_VAR}=/path/to/vortex   "
            f"# must contain commit {REVISION}")
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"{ENV_VAR}={value} is not a directory")
    return path


def read(path: str, sha256: str | None = None) -> bytes:
    """`path` at REVISION, checked against its pinned SHA-256 when one is given."""
    repo = root()
    try:
        data = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{REVISION}:{path}"], stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"cannot read {path} at {REVISION} from {repo}: "
            f"{error.stderr.decode(errors='replace').strip()}") from None
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{path} at {REVISION} does not match its pinned SHA-256")
    return data
