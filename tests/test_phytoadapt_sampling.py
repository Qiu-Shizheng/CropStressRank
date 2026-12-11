import pytest
import torch

from research.phytoadapt.sampling import CoverageBalancedSampler, coverage_diagnostics, mixture_probabilities


def test_uniform_limit_and_coverage():
    probabilities = mixture_probabilities(["a"] * 100 + ["b"], balanced_fraction=0)
    torch.testing.assert_close(probabilities, torch.full((101,), 1 / 101, dtype=torch.float64))
    report = coverage_diagnostics(probabilities, 101)
    assert .63 < report["expected_unique_fraction"] < .64


def test_mixture_protects_large_source_and_caps_tiny_group():
    groups = ["large"] * 10000 + [f"tiny{i}" for i in range(100)]
    mixed = mixture_probabilities(groups)
    extreme = mixture_probabilities(groups, balanced_fraction=1., max_ratio=100000)
    assert coverage_diagnostics(mixed, len(groups))["expected_unique_records"] > coverage_diagnostics(extreme, len(groups))["expected_unique_records"]
    assert mixed[:10000].sum() > .2
    assert float(mixed.max() * len(groups)) <= 20. + 1e-10
    torch.testing.assert_close(mixture_probabilities(groups, max_ratio=1), torch.full((len(groups),), 1 / len(groups), dtype=torch.float64))


def test_invalid_sampling_arguments():
    with pytest.raises(ValueError):
        mixture_probabilities([])


def test_complete_coverage_and_reproducible_sampler_state():
    groups = ["a"] * 100 + ["b"] * 10
    rng = torch.Generator().manual_seed(42)
    sampler = CoverageBalancedSampler(groups, rng)
    first = list(sampler)
    assert set(first) == set(range(110)) and len(first) == len(sampler)
    state = rng.get_state()
    expected = list(sampler)
    rng.set_state(state)
    assert list(sampler) == expected
