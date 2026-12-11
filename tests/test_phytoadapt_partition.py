import hashlib

import pytest

from research.phytoadapt.partition_similarity import partition


def fixture():
    rows = [{"record_id": str(i), "gene_key": f"rice|{i}", "species": "rice", "split": "train",
             "sequence": "", "protein_sequence": "A" * (i + 32), "family_ids": []} for i in range(100)]
    assignments = {hashlib.sha256(r["protein_sequence"].encode()).hexdigest(): str(i) for i, r in enumerate(rows)}
    return rows, assignments


def test_similarity_connections_are_transitive_and_order_invariant():
    rows, assignments = fixture()
    assignments[hashlib.sha256(rows[1]["protein_sequence"].encode()).hexdigest()] = "0"
    rows[1]["sequence"], rows[2]["sequence"] = "AAAAC", "GTTTT"
    rows[2]["family_ids"], rows[3]["family_id"] = ["known"], "known"
    output, report = partition(rows, assignments)
    assert len({r["partition_component"] for r in output[:4]}) == 1
    assert len({r["split"] for r in output[:4]}) == 1
    reverse, _ = partition(rows[::-1], assignments)
    assert {r["record_id"]: r["split"] for r in output} == {r["record_id"]: r["split"] for r in reverse}
    assert report["strict_complete_family_claim"] is False
    assert report["cross_partition_component_count"] == 0


@pytest.mark.parametrize("change", ["duplicate", "missing", "test", "species", "label"])
def test_rejects_invalid_partition(change):
    rows, assignments = fixture()
    if change == "duplicate":
        rows[1]["record_id"] = rows[0]["record_id"]
    elif change == "missing":
        assignments.pop(next(iter(assignments)))
    elif change == "test":
        rows[0]["split"] = "test"
    elif change == "species":
        rows[0]["species"] = "maize"
    else:
        rows[0]["functional_mask"] = True
    with pytest.raises(ValueError):
        partition(rows, assignments)


def test_missing_protein_not_promoted_to_biological_family():
    rows, assignments = fixture()
    rows[0]["protein_sequence"], rows[0]["sequence"] = "", "AAAAC"
    output, report = partition(rows, assignments)
    assert output[0]["protein_similarity_cluster"] is None
    assert report["records_without_protein_similarity_coverage"] == 1
    assert report["model_trained_on_new_partition"] is False
