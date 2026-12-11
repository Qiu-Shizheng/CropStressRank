import numpy as np
import pytest

from research.phytoadapt.reporter_transfer import audit_records, gene_weights, metrics, sequence_features


def row(variant=1, split="train", ref="ACGTACGT", alt="ACGTTCGT"):
    return {"variant_id": variant, "parent_id": variant, "source_gene": f"gene{variant}", "split": split, "ref_sequence": ref, "alt_sequence": alt, "delta_35S": .2, "delta_pTRP1": -.3}


def test_reporter_cross_role_sequence_leakage_rejected():
    with pytest.raises(ValueError, match="sequence crosses"):
        audit_records([row(), row(2, "val", "TTTTCCCC", "ACGTACGT")])


def test_reporter_exact_features_and_zero_delta():
    values = sequence_features([row(alt="ACGTACGT")])
    assert values.shape == (1, 512)
    assert np.isclose(values[0, :256].sum(), 1)
    assert np.all(values[0, 256:] == 0)


def test_reporter_constant_score_metrics_are_finite():
    truth = np.array([[1., -1.], [2., -2.], [3., -3.]])
    result = metrics(truth, np.zeros_like(truth))
    assert result["delta_35S"]["pooled_spearman"] is None
    assert result["delta_35S"]["mse"] > 0
    assert result["delta_pTRP1"]["n_variants"] == 3
    truth = np.tile(truth, (100, 1))
    result = metrics(truth, np.full_like(truth, .1234567))
    assert result["delta_35S"]["pooled_spearman"] is None


def test_reporter_gene_weights_sum_equally():
    weights = gene_weights([row(), row(), row(2)])
    assert np.isclose(weights[0] + weights[1], weights[2])
    assert np.isclose(weights.mean(), 1)
