import gzip

import pytest

from research.fetch_data import validate, verify_expected


def test_compressed_rds_integrity(tmp_path):
    path = tmp_path / "object.rds"
    content = gzip.compress(b"serialized object" * 100)
    path.write_bytes(content)
    validate(path)
    path.write_bytes(content[:-8])
    with pytest.raises((EOFError, OSError)):
        validate(path)


def test_expected_byte_count(tmp_path):
    path = tmp_path / "object.bin"
    path.write_bytes(b"1234")
    verify_expected(path, {"bytes": 4})
    with pytest.raises(ValueError):
        verify_expected(path, {"bytes": 5})
