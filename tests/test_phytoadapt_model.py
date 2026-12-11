import json
import torch
import pytest

from research.phytoadapt.model import PhytoAdaptConfig, PhytoAdaptFM
from research.phytoadapt.data import collate_raw, mask_sequence, read_and_audit


def fixture_model():
    torch.manual_seed(42)
    return PhytoAdaptFM(PhytoAdaptConfig(width=32, heads=4, layers=1, slots=4, dropout=0.)).eval()


def inputs():
    return torch.randint(1, 5, (2, 64)), torch.randint(1, 21, (2, 16))


def test_model_shapes_and_gradients():
    model = fixture_model()
    output = model(*inputs())
    assert output["base_logits"].shape == (2, 64, 4)
    assert output["residue_logits"].shape == (2, 16, 20)
    (output["base_logits"].square().mean() + output["residue_logits"].square().mean()).backward()
    assert model.dna_stem.embedding.weight.grad.abs().sum() > 0
    assert model.protein_stem.embedding.weight.grad.abs().sum() > 0


def test_condition_identity_reversal_and_function_invariance():
    model = fixture_model()
    dna, protein = inputs()
    control, stress = torch.randn(2, 16), torch.randn(2, 16)
    forward = model(dna, protein, control, stress)
    reverse = model(dna, protein, stress, control)
    identity = model(dna, protein, control, control)
    torch.testing.assert_close(forward["regulatory_delta"], -reverse["regulatory_delta"], rtol=0, atol=0)
    assert torch.count_nonzero(identity["regulatory_delta"]) == 0
    torch.testing.assert_close(forward["functional_logits"], reverse["functional_logits"], rtol=0, atol=0)


def test_intervention_zero_reference_and_zero_stress():
    model = fixture_model()
    dna, protein = inputs()
    control, stress = torch.randn(2, 16), torch.randn(2, 16)
    output = model(dna, protein, control, stress, torch.zeros(2, 4))
    assert torch.count_nonzero(output["intervention_stress_interaction"]) == 0
    output = model(dna, protein, control, control, torch.randn(2, 4))
    assert torch.count_nonzero(output["intervention_stress_interaction"]) == 0


def test_missing_modality_routes_and_all_missing_rejection():
    model = fixture_model()
    dna, protein = inputs()
    protein[0] = 0
    dna[1] = 0
    output = model(dna, protein)
    assert torch.isfinite(output["embedding"]).all()
    assert torch.count_nonzero(output["modality_routes"][:, 0, :, 1]) == 0
    assert torch.count_nonzero(output["modality_routes"][:, 1, :, 0]) == 0
    with pytest.raises(ValueError, match="observed modality"):
        model(torch.zeros_like(dna), torch.zeros_like(protein))


def test_metadata_not_accepted_as_model_input():
    with pytest.raises(TypeError):
        fixture_model()(*inputs(), species="rice")


def test_masking_and_padding():
    rows = [{"record_id": "a", "sequence": "ACGTN", "protein_sequence": "ACDX"}, {"record_id": "b", "sequence": "", "protein_sequence": "FGH"}]
    batch = collate_raw(rows, 64, 16, 16, 4)
    assert batch["dna"][0].tolist() == [0] * 11 + [1, 2, 3, 4, 5]
    masked, labels = mask_sequence(batch["dna"], 16, 4, 6, torch.Generator().manual_seed(42))
    assert labels.ne(-100).sum() == 4
    assert masked[0, -1] == 5
    assert torch.count_nonzero(masked[1]) == 0


def test_configuration_validation():
    with pytest.raises(ValueError):
        PhytoAdaptConfig(width=33)
    with pytest.raises(ValueError):
        PhytoAdaptConfig(layers=0)


def test_allele_interaction_identity_and_reversal():
    model = fixture_model()
    dna, protein = inputs()
    alt = dna.clone()
    alt[:, -10] = 1 + alt[:, -10] % 4
    control, stress = torch.randn(2, 16), torch.randn(2, 16)
    identity = model.allele_interaction(dna, dna, protein, control, stress)
    assert torch.count_nonzero(identity) == 0
    direct = model.allele_interaction(dna, alt, protein, control, stress)
    reverse = model.allele_interaction(alt, dna, protein, control, stress)
    torch.testing.assert_close(direct, -reverse, rtol=0, atol=0)


def test_condition_readback_has_gradient():
    model = fixture_model()
    output = model(*inputs(), torch.zeros(2, 16), torch.randn(2, 16))
    output["regulatory_delta"].square().sum().backward()
    assert model.conditions.readback.in_proj_weight.grad.abs().sum() > 0


def test_cropped_overlap_is_rejected(tmp_path):
    rows = [{"record_id": "a", "gene_key": "a", "species": "rice", "source": "s", "split": "train", "sequence": "AAAACGT", "protein_sequence": ""}, {"record_id": "b", "gene_key": "b", "species": "rice", "source": "s", "split": "val", "sequence": "CCCACGT", "protein_sequence": ""}]
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="Cross-partition"):
        read_and_audit(path, max_bp=4)


def test_secondary_family_overlap_is_rejected(tmp_path):
    rows = [{"record_id": "a", "gene_key": "a", "species": "rice", "source": "s", "split": "train", "sequence": "AAAA", "family_ids": ["same"]}, {"record_id": "b", "gene_key": "b", "species": "rice", "source": "s", "split": "val", "sequence": "CCCC", "family_ids": ["same"]}]
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="Cross-partition"):
        read_and_audit(path)
