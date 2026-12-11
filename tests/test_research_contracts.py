import pytest
import torch
import gzip

from research.contracts import audit_partitions, functional_target, group_split, sequence_hash
from research.data import mask_dna
from research.losses import masked_bce, nnpu_risk, weighted_ranking_loss
from research.model import CropStressFoundation, FoundationConfig
from research.evaluation import budget_recall, classification_metrics, regression_metrics
from research.prepare_atlas import read_matrix
from research.fetch_data import verify_expected


def row(identifier, sequence, split="train", family="f1"):
    return {"record_id": identifier, "gene_key": identifier, "species": "rice", "source": "paper1", "sequence": sequence, "split": split, "family_id": family}


def test_curated_or_deg_is_not_automatically_functional():
    evidence = {"tier": "T1", "assay": "IDA", "review_status": "verified_primary", "source": "paper", "same_species": True, "outcome": "stress_phenotype_changed"}
    assert functional_target(evidence) == (0.0, False)
    evidence["assay"] = "knockout"
    assert functional_target(evidence) == (1.0, True)
    evidence["outcome"] = "tested_no_effect"
    assert functional_target(evidence) == (0.0, False)
    evidence["adequate_power"] = True
    assert functional_target(evidence) == (0.0, True)


def test_global_family_and_reverse_complement_audit():
    rows = [row("a", "AAAACG", "train"), row("b", "CGTTTT", "test")]
    assert sequence_hash(rows[0]["sequence"]) == sequence_hash(rows[1]["sequence"])
    audit = audit_partitions(rows)
    assert not audit["passed"]
    assert audit["cross_split_counts"]["family_id"] == 1
    assert audit["cross_split_counts"]["sequence_hash"] == 1


def test_group_assignment_prevents_sequence_and_family_crossing():
    rows = [row("a", "AAAACG"), row("b", "CCGGAT"), row("c", "ATCCGG", family="f2")]
    result = group_split(rows)
    assert len({r["split"] for r in result}) == 1
    assert audit_partitions(result)["passed"]


def test_missing_family_and_heldout_species_fail_closed():
    rows = [row("a", "AAAACG", family="")]
    assert not audit_partitions(rows)["passed"]
    assert not audit_partitions(rows, strict_family=False, heldout_species=("rice",))["passed"]


def test_unknown_labels_have_zero_supervised_gradient():
    scores = torch.tensor([0.4, -0.2], requires_grad=True)
    loss = masked_bce(scores, torch.tensor([1., 0.]), torch.tensor([True, False]))
    loss.backward()
    assert scores.grad[0] != 0
    assert scores.grad[1] == 0


def test_zero_evidence_weight_removes_ranking_gradient():
    scores = torch.tensor([0.4, -0.2], requires_grad=True)
    loss = weighted_ranking_loss(scores, torch.tensor([1., 0.]), torch.ones(2, dtype=torch.bool), torch.zeros(2), torch.zeros(2, dtype=torch.long))
    loss.backward()
    assert torch.equal(scores.grad, torch.zeros(2))


def test_pu_prior_and_empty_groups_are_rejected():
    with pytest.raises(ValueError):
        nnpu_risk(torch.zeros(2), torch.tensor([True, False]), torch.tensor([False, True]), 0)
    with pytest.raises(ValueError):
        nnpu_risk(torch.zeros(2), torch.tensor([False, False]), torch.tensor([True, True]), 0.1)


def test_top20_recall_is_tie_aware():
    assert budget_recall([1, 1, 0, 0, 0], [0.5] * 5) == pytest.approx(0.2)
    assert budget_recall([1, 1, 0, 0, 0], [0.9, 0.8, 0.2, 0.1, 0]) == pytest.approx(0.5)


def test_masked_reconstruction_does_not_learn_padding_or_unknown():
    dna = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 5]])
    masked, targets = mask_dna(dna, torch.Generator().manual_seed(42), 4, 1)
    assert targets.tolist() == [[-100, -100, 0, 1, 2, 3, -100, -100]]
    assert masked.tolist() == [[0, 0, 6, 6, 6, 6, 5, 5]]


def test_missing_modalities_do_not_influence_predictions():
    torch.set_num_threads(1)
    cfg = FoundationConfig(max_bp=32, patch_bp=8, d_model=32, n_heads=4, n_layers=1, protein_dim=8, context_dim=3, dropout=0)
    net = CropStressFoundation(cfg).eval()
    dna = torch.ones(2, 32, dtype=torch.long)
    missing = torch.zeros(2, dtype=torch.bool)
    a = net(dna, torch.ones(2, 8), missing, torch.ones(2, 3), missing)
    b = net(dna, torch.randn(2, 8) * 99, missing, torch.randn(2, 3) * 99, missing)
    torch.testing.assert_close(a["embedding"], b["embedding"])
    assert a["base_logits"].shape == (2, 32, 4)
    assert a["stress_logits"].shape == (2, 6)


def test_atlas_omitted_rownames_and_signed_values(tmp_path):
    path = tmp_path / "matrix.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("root\tleaf\ngene1\t-1.5\t2.0\ngene2\t0\t3\n")
    ids, columns, values = read_matrix(path)
    assert ids == ["gene1", "gene2"]
    assert columns == ["root", "leaf"]
    assert values[0, 0] == -1.5
    with pytest.raises(ValueError, match="count-scale"):
        read_matrix(path, require_nonnegative=True)


@pytest.mark.parametrize("text", ["id\troot\na\tnan\n", "id\troot\na\t1\na\t2\n", "root\tleaf\na\t1\t2\nb\t3\n"])
def test_atlas_invalid_values_and_headers(tmp_path, text):
    path = tmp_path / "matrix.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    with pytest.raises(ValueError):
        read_matrix(path)


def test_contextual_dna_requires_exact_alignment():
    torch.set_num_threads(1)
    cfg = FoundationConfig(max_bp=32, patch_bp=8, d_model=32, n_heads=4, n_layers=1, protein_dim=8, context_dim=3, dna_feature_dim=12)
    model = CropStressFoundation(cfg)
    dna = torch.ones(2, 32, dtype=torch.long)
    with pytest.raises(ValueError, match="Aligned"):
        model(dna)
    output = model(dna, dna_features=torch.randn(2, 32, 12))
    output["base_logits"].square().mean().backward()
    assert model.patch.weight.grad is not None


def test_publisher_checksum_is_enforced(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"wrong artifact")
    with pytest.raises(ValueError, match="publisher sha256"):
        verify_expected(path, {"sha256": "0" * 64})


def test_small_cohort_budget_uses_actual_selected_count():
    metrics = classification_metrics([1, 1, 0, 0, 0, 0], [0.5] * 6, 0.5)
    assert metrics["top20_budget"] == 2
    assert metrics["top20_random_recall"] == pytest.approx(1 / 3)
    assert metrics["top20_recall_lift"] == pytest.approx(1)


def test_regression_constant_targets_do_not_claim_perfect_r2():
    metrics = regression_metrics([1, 1], [1, 1])
    assert metrics["mse"] == 0
    assert metrics["r2"] is None
    assert metrics["pearson"] is None


def test_pu_masks_cannot_overlap():
    with pytest.raises(ValueError, match="disjoint"):
        nnpu_risk(torch.zeros(2), torch.tensor([True, False]), torch.tensor([True, True]), 0.1)


def test_functional_profile_cannot_read_condition_tokens():
    torch.set_num_threads(1)
    cfg = FoundationConfig(max_bp=32, patch_bp=8, d_model=32, n_heads=4, n_layers=1, protein_dim=8, context_dim=3, dropout=0)
    model = CropStressFoundation(cfg).eval()
    dna = torch.ones(2, 32, dtype=torch.long)
    present = torch.ones(2, dtype=torch.bool)
    a = model(dna, context=torch.tensor([[1., 0., 0.]]).expand(2, -1), context_present=present)
    b = model(dna, context=torch.tensor([[0., 1., 0.]]).expand(2, -1), context_present=present)
    torch.testing.assert_close(a["functional_logits"], b["functional_logits"])
    torch.testing.assert_close(a["stress_logits"], b["stress_logits"])
    assert not torch.allclose(a["conditional_embedding"], b["conditional_embedding"])
