import pytest
import torch

from research.phytoadapt.objectives import audit_contrast, group_balanced_regression, reviewed_functional_targets
from research.phytoadapt.quality_corpus import quality_filter


def test_molecular_response_never_becomes_functional_target():
    records = [{"evidence": {"tier": "T3", "review_status": "verified_primary", "outcome": "stress_phenotype_changed"}}]
    target, mask, weight = reviewed_functional_targets(records)
    assert not mask.any() and weight.sum() == 0


def test_replicates_not_cells():
    record = dict(source="GSE", gene_key="rice|gene", assembly="IRGSP1", tissue="leaf", stage="seedling", genotype="WT", endpoint="expression", units="log2CPM", control_condition="watered", treatment_condition="drought", control_samples=["a", "b"], treatment_samples=["c", "d"], replicate_unit="biological_sample", matching_review="verified", delta=1.)
    assert audit_contrast(record)
    with pytest.raises(ValueError, match="Cells"):
        audit_contrast({**record, "replicate_unit": "cell"})
    with pytest.raises(ValueError, match="disjoint"):
        audit_contrast({**record, "treatment_samples": ["a", "d"]})


def test_group_weighting_missing_targets_and_gradient():
    predictions = torch.tensor([[1.], [1.], [3.], [float("nan")]], requires_grad=True)
    target = torch.zeros(4, 1)
    mask = torch.tensor([[True], [True], [True], [False]])
    loss = group_balanced_regression(predictions, target, mask, torch.ones(4, 1), ["a", "a", "b", "b"])
    torch.testing.assert_close(loss, torch.tensor(1.5))
    loss.backward()
    assert torch.isfinite(predictions.grad).all()


def test_quality_removal_is_modality_specific():
    rows = [{"record_id": "x", "sequence": "A", "protein_sequence": "A" * 40}, {"record_id": "y", "sequence": "ACGT", "protein_sequence": ""}]
    accepted, exclusions = quality_filter(rows)
    assert len(accepted) == 1 and len(exclusions) == 2
    assert accepted[0]["sequence"] == "" and accepted[0]["protein_present"]
