import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest


def find_h5nav_bin() -> str:
    env_bin = os.environ.get("H5NAV_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin

    repo_root = Path(__file__).resolve().parent.parent
    for candidate in (
        repo_root / "target" / "release" / "h5nav",
        repo_root / "target" / "debug" / "h5nav",
    ):
        if candidate.exists():
            return str(candidate)

    which = shutil.which("h5nav")
    if which:
        return which

    raise FileNotFoundError(
        "Could not find h5nav binary. Build it with `cargo build` or set H5NAV_BIN."
    )


def run_h5nav(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = find_h5nav_bin()
    return subprocess.run(
        [exe, *args],
        capture_output=True,
        text=True,
        check=check,
    )


@pytest.fixture(scope="function")
def sample_h5(tmp_path: Path) -> Path:
    """Create a fresh HDF5 fixture via h5py mirroring legacy tests plus modern features."""
    path = tmp_path / "dummy.h5"
    with h5py.File(path, "w") as dum:
        dum.attrs["title"] = "h5py fixture"
        dum.attrs["step"] = 42

        g1 = dum.create_group("Group1")
        g1.attrs["note"] = "group attr"
        g2 = dum.create_group(" Group2")
        sub = g1.create_group("Subgroup1")

        g1["field1"] = "information"
        g2["field1"] = np.zeros(10, dtype=np.float64)

        ds1 = sub.create_dataset("field1", data=np.arange(100, dtype=np.int64))
        ds1.attrs["units"] = "m/s"

        sub.create_dataset(" field2", data=(2 * np.arange(100)).astype(np.int64))

        mat = np.arange(24, dtype=np.float32).reshape(4, 6)
        sub.create_dataset("matrix_gzip", data=mat, compression="gzip", compression_opts=6)

        sub.create_dataset(
            "arr3d",
            data=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
            chunks=(1, 4, 5),
        )

        dum["soft_link"] = h5py.SoftLink("/Group1/Subgroup1/field1")
        dum["dangling_link"] = h5py.SoftLink("/does/not/exist")

    return path
