import pytest

from research.range_download import validate_range


def test_exact_range_and_identity():
    validate_range(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": "a"}, 0, 9, 100, {"ETag": "a"})


@pytest.mark.parametrize("status,headers", [
    (200, {"Content-Range": "bytes 0-9/100", "ETag": "a"}),
    (206, {"Content-Range": "bytes 1-10/100", "ETag": "a"}),
    (206, {"Content-Range": "bytes 0-9/101", "ETag": "a"}),
    (206, {"Content-Range": "bytes 0-9/100", "ETag": "b"}),
    (206, {"Content-Range": "bytes 0-9/100", "Content-Length": "9", "ETag": "a"}),
])
def test_rejects_wrong_object_or_range(status, headers):
    with pytest.raises(ValueError):
        validate_range(status, headers, 0, 9, 100, {"ETag": "a"})
