import io
import tarfile

from research.phytoadapt.archive_inventory import inspect_archive


def test_inventory_does_not_extract_unsafe_paths(tmp_path):
    path = tmp_path / "data.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name in ("../bad.txt", "data.csv"):
            value = b"gene,condition\ng1,salt\n"
            member = tarfile.TarInfo(name)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    report = inspect_archive(path)
    assert report["unsafe_members"] == ["../bad.txt"]
    assert report["members"][1]["header_columns"] == 2
    assert not report["archive_extracted"]
    assert not (tmp_path / "bad.txt").exists()
