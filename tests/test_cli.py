import json
import os
from pathlib import Path

import h5py
import numpy as np

from .context import run_h5nav, sample_h5


def test_info_human_and_json(sample_h5: Path):
    res = run_h5nav("info", str(sample_h5))
    assert "3 groups, 6 datasets" in res.stdout
    assert "h5py fixture" in res.stdout
    assert "gzip" in res.stdout

    res_json = run_h5nav("info", str(sample_h5), "--json")
    info = json.loads(res_json.stdout)
    assert info["num_groups"] == 3
    assert info["num_datasets"] == 6
    assert info["num_soft_links"] == 2
    assert info["filters"].get("gzip") == 1
    assert any(a["name"] == "title" for a in info["root_attrs"])


def test_tree_and_ls(sample_h5: Path):
    res = run_h5nav("tree", str(sample_h5), "--ascii")
    assert "Group1/" in res.stdout
    assert " Group2/" in res.stdout
    assert "Subgroup1/" in res.stdout
    assert "soft_link -> /Group1/Subgroup1/field1" in res.stdout

    ls_out = run_h5nav("ls", str(sample_h5)).stdout.rstrip("\n")
    assert ls_out == " Group2/ Group1/ dangling_link soft_link"

    ls_long = run_h5nav("ls", str(sample_h5), "/Group1/Subgroup1", "-l").stdout
    assert "matrix_gzip" in ls_long
    assert "(4, 6)" in ls_long


def test_attrs(sample_h5: Path):
    res = run_h5nav("attrs", str(sample_h5), "/Group1/Subgroup1/field1", "--json")
    attrs = json.loads(res.stdout)
    assert len(attrs) == 1
    assert attrs[0]["name"] == "units"
    assert "m/s" in attrs[0]["value"]


def test_stats_matches_numpy(sample_h5: Path):
    res = run_h5nav("stats", str(sample_h5), "/Group1/Subgroup1/field1", "--json")
    payload = json.loads(res.stdout)
    stats = payload["stats"]
    arr = np.arange(100, dtype=np.int64)
    assert stats["min"] == float(arr.min())
    assert stats["max"] == float(arr.max())
    assert np.isclose(stats["mean"], float(arr.mean()))
    assert np.isclose(stats["std"], float(arr.std()))
    assert np.isclose(stats["std2"], float(arr.std() * 2.0))


def test_stats_leading_whitespace_fallback(sample_h5: Path):
    res = run_h5nav("stats", str(sample_h5), "/Group1/Subgroup1/field2", "--json")
    stats = json.loads(res.stdout)["stats"]
    assert stats["max"] == 198.0


def test_pdf_matches_numpy_histogram(sample_h5: Path):
    res = run_h5nav("pdf", str(sample_h5), "/Group1/Subgroup1/field1", "--bins", "10", "--json")
    hist = json.loads(res.stdout)
    expected_counts, expected_edges = np.histogram(np.arange(100), bins=10)
    assert hist["counts"] == expected_counts.tolist()
    assert np.allclose(hist["edges"], expected_edges)


def test_cat_string_and_head(sample_h5: Path):
    assert run_h5nav("cat", str(sample_h5), "/Group1/field1").stdout.strip() == "information"
    head_out = run_h5nav("cat", str(sample_h5), "/Group1/Subgroup1/field1", "--head", "5").stdout
    assert "[0 1 2 3 4]" in head_out


def test_dump_npy_and_txt_roundtrip(sample_h5: Path, tmp_path: Path):
    npy_1d = tmp_path / "f1.npy"
    run_h5nav("dump", str(sample_h5), "/Group1/Subgroup1/field1", "-o", str(npy_1d), "--format", "npy")
    assert np.array_equal(np.load(npy_1d), np.arange(100, dtype=np.int64))

    npy_3d = tmp_path / "arr3d.npy"
    run_h5nav("dump", str(sample_h5), "/Group1/Subgroup1/arr3d", "-o", str(npy_3d), "--format", "npy")
    assert np.allclose(np.load(npy_3d), np.arange(60, dtype=np.float64).reshape(3, 4, 5))

    txt_2d = tmp_path / "mat.txt"
    run_h5nav("dump", str(sample_h5), "/Group1/Subgroup1/matrix_gzip", "-o", str(txt_2d), "--format", "txt")
    assert np.allclose(np.loadtxt(txt_2d), np.arange(24, dtype=np.float32).reshape(4, 6))


def test_readonly_file_works_with_info_and_stats(sample_h5: Path):
    os.chmod(sample_h5, 0o444)
    try:
        res = run_h5nav("info", str(sample_h5))
        assert "3 groups, 6 datasets" in res.stdout
        res2 = run_h5nav("stats", str(sample_h5), "/ Group2/field1")
        assert "0.0000e" in res2.stdout
    finally:
        os.chmod(sample_h5, 0o644)


def test_rm_deletes_object(sample_h5: Path):
    run_h5nav("rm", str(sample_h5), "/Group1/field1", "-y")
    with h5py.File(sample_h5, "r") as f:
        assert "field1" not in f["Group1"]
