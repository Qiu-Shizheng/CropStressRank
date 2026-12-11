import pytest

from research.phytoadapt.audit_homology import read_clusters, summarize


def test_similarity_cross_split_is_diagnostic_not_orthology(tmp_path):
    table = tmp_path / "cluster.tsv"
    table.write_text("a\ta\na\tb\n")
    assignment = read_clusters(table, {"a", "b"})
    rows = [{"record_id": "one", "protein_sha256": "a", "split": "train"}, {"record_id": "two", "protein_sha256": "b", "split": "val"}, {"record_id": "three", "protein_sha256": None, "split": "train"}]
    result = summarize(rows, assignment)
    assert result["clusters_crossing_current_split"] == 1
    assert result["records_without_protein"] == 1
    assert not result["biological_orthology_established"]


@pytest.mark.parametrize("content", ["a\ta\n", "a\ta\na\ta\na\tb\n", "a\ta\na\tc\n", "b\ta\na\tb\n"])
def test_similarity_output_must_partition_input(tmp_path, content):
    table = tmp_path / "cluster.tsv"
    table.write_text(content)
    with pytest.raises(ValueError):
        read_clusters(table, {"a", "b"})
