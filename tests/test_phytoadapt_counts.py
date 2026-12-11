import gzip

import pytest

from research.phytoadapt.audit_counts import aggregate_matrix


def write_matrix(path, entries):
    with gzip.open(path, "wt") as handle:
        handle.write(entries)


def test_counts_integrity(tmp_path):
    path = tmp_path / "matrix.gz"
    write_matrix(path, "%%MatrixMarket matrix coordinate integer general\n% sample\n2 3 3\n1 1 2\n1 3 4\n2 2 1\n")
    counts, report = aggregate_matrix(path, 2, 3)
    assert counts.tolist() == [6, 1] and report["total_counts"] == 7
    with pytest.raises(ValueError, match="dimensions"):
        aggregate_matrix(path, 2, 4)


def test_not_raw_counts_rejected(tmp_path):
    path = tmp_path / "matrix.gz"
    write_matrix(path, "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 -0.2\n")
    with pytest.raises(ValueError, match="non-integer"):
        aggregate_matrix(path, 1, 1)
