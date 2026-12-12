"""Small in-memory checks for the field diagnostic. No field data or model needed."""

import numpy as np
import pytest

from research.phytoadapt import field_transfer as field


def sample(year, condition, plot, time="21", tissue="Leaf", genotype="BTx642"):
    return {"Year": year, "Genotype": genotype, "Tissue": tissue, "Plot": str(plot),
            "Time.Point": time, "Condition": condition,
            "Drought_Status": "Watered" if condition == "Control" else "Drought"}


def panel():
    return [sample(year, condition, plot) for year in field.YEARS
            for plot, condition in enumerate(("Preflowering", "Control"), 1)]


def test_author_column_binding_uses_library_not_barcode_or_row_order():
    rows, records = {}, []
    for col, library in enumerate(("L1", "L2"), 2):
        row = dict(sample("Year1", "Control", col), Library=library, Barcode=f"B{col}")
        rows[library] = (col - 1, row)
        records.append(dict(count_file="counts_raw_btx642.csv", csv_column_1based=col,
                            metadata_record_1based=col - 1, raw_header=library, Library=library,
                            Barcode=row["Barcode"], metadata=row, author_condition_scope_member=True))
    filename = "counts_raw_btx642.csv"
    result = field.align_columns(filename, ["L1", "L2"], records[::-1], rows)
    assert [r["Barcode"] for r in result] == ["B2", "B3"]
    for key, value in (("raw_header", "B2"), ("Library", "l1"), ("csv_column_1based", 3),
                       ("Barcode", "B3"), ("count_file", "counts_raw_rtx430.csv")):
        bad = [dict(records[0], **{key: value}), records[1]]
        with pytest.raises(ValueError):
            field.align_columns(filename, ["L1", "L2"], bad, rows)


@pytest.mark.parametrize("field_name,wrong", [
    ("Time.Point", "22"), ("Tissue", "Root"), ("Genotype", "RTx430"),
])
def test_control_must_match_within_each_year(field_name, wrong):
    rows = panel()
    rows[3][field_name] = wrong
    info, arms = next(field.design(rows))
    assert info["missing"] == ["Year2:control"]
    assert arms[1] == ([2], [])


def test_cannot_substitute_other_treatment_or_rewatering():
    rows = panel()
    rows[0]["Condition"] = "Postflowering"
    rows.append(sample("Year3", "Postrewater", 3))
    plans = {info["condition"]: info["missing"] for info, _ in field.design(rows)}
    assert plans == {"Postflowering": ["Year2:treatment", "Year3:treatment"],
                     "Preflowering": ["Year1:treatment"]}


def test_plots_can_repeat_across_dates_but_not_within_a_cell_or_across_arms():
    rows = panel()
    rows.append(sample("Year1", "Preflowering", 1, "28"))
    assert len(list(field.design(rows))) == 2
    with pytest.raises(ValueError, match="Duplicate plot"):
        list(field.design(rows + [rows[0]]))
    with pytest.raises(ValueError, match="multiple arms"):
        list(field.design(rows + [sample("Year1", "Control", 1, "28")]))


def test_singletons_retained_and_held_out_counts_cannot_change_priors():
    info, arms = next(field.design(panel()))
    assert not info["missing"]
    counts = np.array([[1, 3, 0], [1, 1, 0], [6, 2, 0], [1, 3, 0], [0, 2, 0], [1, 1, 0]])

    def evaluate():
        x, _ = field.log_cpm(counts)
        contrasts = [field.contrast(x, *pair) for pair in arms]
        assert all(np.isnan(se).all() for _, se in contrasts)
        y1, y2, y3 = (delta for delta, _ in contrasts)
        return field.predictors(y1, y2), y3

    predictions, target = evaluate()
    assert predictions["year1"][0] == pytest.approx(np.log2(250001) - np.log2(500001))
    np.testing.assert_allclose(predictions["mean_prior"],
                               (predictions["year1"] + predictions["year2"]) / 2)
    counts[4] = [2, 0, 0]
    updated, new_target = evaluate()
    assert not np.array_equal(target, new_target)
    for method in field.METHODS:
        np.testing.assert_array_equal(updated[method], predictions[method])
        assert updated[method][-1] == 0


@pytest.mark.parametrize("bad", [-1, 0.5, np.inf, np.nan, 0])
def test_invalid_count_or_zero_depth_blocked(bad):
    with pytest.raises(ValueError):
        field.log_cpm(np.array([[1, 1], [bad, 0]]))


def test_means_and_unpaired_plot_standard_error():
    x = np.array([[2., 1.], [4., 5.], [1., 4.], [3., 4.], [5., 4.]])
    delta, se = field.contrast(x, [0, 1], [2, 3, 4])
    np.testing.assert_allclose(delta, [0, -1])
    np.testing.assert_allclose(se, [np.sqrt(1 + 4 / 3), 2])


def test_weights_follow_plot_across_tissues_dates_and_shared_controls_not_years():
    rows = panel() + [sample("Year1", "Control", 2, time="28", tissue="Root")]
    rows.extend(sample(y, "Postflowering", 3) for y in field.YEARS)
    w = field.plot_weights(rows, np.random.default_rng(123), 25)
    np.testing.assert_array_equal(w[:, 1], w[:, 6])
    assert not np.array_equal(w[:, 1], w[:, 3])
    plans = list(field.design(rows))
    assert len(plans) == 2
    assert all(arms[0][1] == [1] for _, arms in plans)


def test_fast_paired_rmse_matches_direct_reweighted_predictions():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(11, 19))
    arms = [([0], [1, 2]), ([3, 4], [5]), ([6, 7, 8], [9, 10])]
    weights = rng.exponential(size=(8, len(x)))
    weights[0] = 1
    draws = field.rmse_draws(x, arms, weights)
    for i, w in enumerate(weights):
        def mean(indices):
            return np.average(x[indices], weights=w[indices], axis=0)
        a, b, target = [mean(t) - mean(c) for t, c in arms]
        for key, pred in field.predictors(a, b).items():
            expected = np.sqrt(np.mean((pred - target) ** 2))
            assert draws[key][i] == pytest.approx(expected)


def test_constant_predictions_ties_and_equal_context_macro():
    contexts = []
    for target in (np.array([0., 0., 3.]), np.ones(8)):
        scores = {k: field.score(target, p)
                  for k, p in field.predictors(target, target).items()}
        contexts.append({"genes": len(target), "scores": scores})
    summary = field.summarize(contexts)
    assert summary["zero"]["pearson"] is None
    assert summary["zero"]["spearman"] is None
    assert summary["zero"]["rmse"] == pytest.approx((np.sqrt(3) + 1) / 2)
    assert summary["zero"]["sign_agreement"] == pytest.approx(1 / 3)
    assert summary["mean_prior"]["spearman"] == pytest.approx(1)
    assert summary["mean_prior"]["spearman_defined"] == 1
    assert summary["mean_prior"]["lower_rmse_than_zero"] == 2


def test_phase_intervals_use_paired_draws_and_omit_times_as_blocks():
    contexts, draws = [], []
    for time, status, offset in [("42", "Drought", -1), ("42", "Drought", -3),
                                 ("70", "Recovery", 1)]:
        baseline = np.array([5., 10., 6., 7.])
        draws.append(dict(year1=baseline, year2=baseline, mean_prior=baseline + offset,
                          zero=baseline))
        scores = {k: {"spearman": None, "rmse": values[0]} for k, values in draws[-1].items()}
        contexts.append(dict(condition="Preflowering", status=status, time_point=time,
                             genes=10, scores=scores))
    result = field.uncertainty(contexts, draws)
    assert result["paired_macro_rmse_minus_zero"]["mean_prior"] == [-1, -1]
    assert result["mean_prior_minus_zero_rmse_by_phase"]["Preflowering:Drought"] == [-2, -2]
    assert result["leave_one_time_point_out"]["42"]["mean_prior_minus_zero_rmse"] == 1
