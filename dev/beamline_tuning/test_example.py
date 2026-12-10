"""Run from the repository root: python -m pytest dev/beamline_tuning -q."""

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib import pyplot as plt

from dev.beamline_tuning.analysis import (
    fit_gp,
    load_comparison,
    paired_correlation,
    plot_comparison,
    plot_gp_fidelities,
    print_correlations,
)
from dev.beamline_tuning.example import (
    INITIAL_KNOBS,
    KNOBS,
    REFERENCE,
    Fidelity,
    Settings,
    TuningProblem,
    gaussian_source,
    log_run,
    make_xopt,
    make_vocs,
    run_tuning,
    save_summary,
    tuning_section,
)
from dev.beamline_tuning.multifidelity import DiscrepancyKernel, TransverseKLEstimator


@pytest.fixture
def small_problem(tmp_path):
    torch.set_num_threads(2)
    return TuningProblem(
        Settings(
            low=Fidelity(64, 2),
            high=Fidelity(128, 3),
            source_particles=256,
            target_particles=1024,
            scan_points=5,
            pixels=16,
        ),
        tmp_path / "run",
    )


def test_gaussian_target_is_reachable_and_transverse_only(small_problem):
    target = tuning_section(REFERENCE)(gaussian_source(8000, 1))
    source = gaussian_source(6000, 2)
    matched = tuning_section(REFERENCE)(source)
    initial = tuning_section(INITIAL_KNOBS)(source)
    old_initial = tuning_section(dict.fromkeys(KNOBS, 0.0))(source)
    objective = TransverseKLEstimator(target)
    matched_kl = objective._estimate(objective.coordinates(matched))
    initial_kl = objective._estimate(objective.coordinates(initial))
    old_initial_kl = objective._estimate(objective.coordinates(old_initial))
    assert matched_kl < 0.1
    assert initial_kl > 2.0
    assert initial_kl > 10 * old_initial_kl
    lattice = small_problem.diagnostic_lattice()
    lattice.set_lattice_parameters(torch.linspace(-25.0, 25.0, 17)[:, None])
    at_screen = lattice.segment(initial).particles[..., (0, 2)]
    half_extent = (
        torch.tensor(lattice.screen.resolution) * lattice.screen.pixel_size / 2
    )
    contained = (at_screen.abs() < half_extent).all(dim=-1).float().mean(dim=-1)
    assert contained.min().item() > 0.995
    matched.particles[:, 4:6] += 100
    assert objective._estimate(objective.coordinates(matched)) == matched_kl
    # Different particle counts should not introduce a log(M/N) bias.
    smaller = objective.coordinates(matched)[:1000]
    assert objective._estimate(smaller) < 0.15


def test_saved_scan_changes_with_upstream_knobs_and_is_reused(small_problem):
    initial_id = small_problem.acquire(dict.fromkeys(KNOBS, 0.0))
    reference_id = small_problem.acquire(REFERENCE)
    path = small_problem.output / "scans" / f"{reference_id}.pt"
    original_bytes = path.read_bytes()
    initial = torch.load(
        small_problem.output / "scans" / f"{initial_id}.pt", weights_only=True
    )
    reference = torch.load(path, weights_only=True)
    assert reference["images"].shape == (5, 16, 16)
    assert not torch.allclose(initial["images"], reference["images"])
    low = small_problem.reconstruct(reference_id, 0.0)
    high = small_problem.reconstruct(reference_id, 1.0)
    assert low.particles.shape == (64, 7)
    assert high.particles.shape == (128, 7)
    assert path.read_bytes() == original_bytes
    assert small_problem.next_measurement == 2
    with pytest.raises(ValueError, match="exactly"):
        small_problem.reconstruct(reference_id, 0.5)


def test_discrepancy_covariance_and_high_fidelity_incumbent(small_problem):
    kernel = DiscrepancyKernel(knob_dims=[1], fidelity_dim=0).double()
    x = torch.tensor([[0.0, 0.2], [1.0, 0.2]], dtype=torch.double)
    covariance = kernel(x).to_dense()
    assert covariance[0, 0].item() == pytest.approx(covariance[0, 1].item())
    assert covariance[1, 1] > covariance[0, 0]
    torch.testing.assert_close(kernel(x, diag=True), covariance.diag())
    generator = make_xopt(small_problem).generator
    data = pd.DataFrame(
        {**dict.fromkeys(KNOBS, 0.0), "s": [0.0, 1.0], "log_kl": [-100.0, 2.0]}
    )
    best = generator._get_best_f(data, generator._get_objective())
    assert best.item() == -2.0


def test_end_to_end_two_fidelity_xopt(small_problem, capsys):
    log_path = small_problem.output / "tuning.log"
    with log_run(log_path):
        xopt = run_tuning(small_problem, initial_points=2, steps=1)
        summary = save_summary(small_problem, xopt)
    stdout = capsys.readouterr().out
    assert log_path.read_text() == stdout
    for message in (
        "Initial evaluation 1/2",
        "Acquiring scan_0000",
        "epoch 2/2, loss=",
        "s=0 objective:",
        "Promoting",
        "epoch 3/3, loss=",
        "s=1 objective:",
        "Bayesian step 1/1",
        "Tuning complete",
        "Summary:",
    ):
        assert message in stdout
    data = xopt.data
    assert data.iloc[0][list(KNOBS)].to_dict() == INITIAL_KNOBS
    expected_initial_kl = small_problem.objective.evaluate_beam(
        small_problem.beam_at_target(INITIAL_KNOBS)
    )["log_kl"]
    assert summary["initial_truth_log_kl"] == pytest.approx(expected_initial_kl)
    assert data["s"].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]
    assert np.isfinite(data[["log_kl", "log_kl_var"]]).all().all()
    assert (data["log_kl_var"] > 0).all()
    for _, high in data[data["s"] == 1.0].iterrows():
        low = data[(data["s"] == 0.0) & (data["meas_id"] == high["meas_id"])].iloc[0]
        assert high[list(KNOBS)].tolist() == low[list(KNOBS)].tolist()
    assert len(list((small_problem.output / "scans").glob("*.pt"))) == 3
    assert xopt.generator.fixed_features == {"s": 1.0}
    assert summary["high_evaluations"] == 2
    assert (small_problem.output / "tuning.png").stat().st_size > 0
    persisted = pd.read_csv(small_problem.output / "history.csv")
    np.testing.assert_allclose(persisted["log_kl"], data["log_kl"])


def test_logging_records_failures_and_releases_handlers(tmp_path, capsys):
    first = tmp_path / "first.log"
    with pytest.raises(ValueError, match="invalid run"):
        with log_run(first):
            raise ValueError("invalid run")
    first_text = first.read_text()
    assert first_text == capsys.readouterr().out
    assert "ERROR Tuning failed" in first_text
    assert "ValueError: invalid run" in first_text
    second = tmp_path / "second.log"
    with pytest.raises(RuntimeError, match="another run"):
        with log_run(second):
            raise RuntimeError("another run")
    assert second.read_text() == capsys.readouterr().out
    assert first.read_text() == first_text


def test_analysis_uses_initial_and_best_high_fidelity_settings(small_problem):
    initial_knobs = {**dict.fromkeys(KNOBS, 0.0), "quad_1": 1.0}
    history = pd.DataFrame(
        [
            {**initial_knobs, "s": 0, "log_kl": -100, "meas_id": "initial"},
            {**REFERENCE, "s": 1, "log_kl": 1, "meas_id": "best"},
            {**initial_knobs, "s": 1, "log_kl": 2, "meas_id": "last"},
        ]
    )
    path = small_problem.output / "history.csv"
    history.to_csv(path, index=False)
    comparison = load_comparison(path)
    assert comparison.initial_measurement == "initial"
    assert comparison.best_measurement == "best"
    for name, expected in (
        ("Pre-optimization", small_problem.beam_at_target(initial_knobs)),
        ("Post-optimization", small_problem.beam_at_target(REFERENCE)),
        ("Target", small_problem.target),
    ):
        torch.testing.assert_close(comparison.beams[name].particles, expected.particles)

    fig = plot_comparison(comparison, bins=20)
    try:
        for joint, position, momentum in (fig.axes[:3], fig.axes[3:]):
            assert joint.get_shared_x_axes().joined(joint, position)
            assert joint.get_shared_y_axes().joined(joint, momentum)
            for ax in (position, momentum):
                assert len(ax.patches) == 3
                histograms = [patch.get_data() for patch in ax.patches]
                for histogram in histograms:
                    # All three densities must integrate to one despite unequal counts.
                    assert np.sum(
                        histogram.values * np.diff(histogram.edges)
                    ) == pytest.approx(1)
                    np.testing.assert_array_equal(histogram.edges, histograms[0].edges)
        assert "simulation truth" in fig.get_suptitle()
    finally:
        plt.close(fig)


def test_analysis_rejects_history_without_high_fidelity(small_problem):
    pd.DataFrame([{**REFERENCE, "s": 0, "log_kl": 0, "meas_id": "only_low"}]).to_csv(
        small_problem.output / "history.csv", index=False
    )
    with pytest.raises(ValueError, match="both s=0 and s=1"):
        load_comparison(small_problem.output)


@pytest.fixture
def gp_history():
    rows = [
        {
            **dict.fromkeys(KNOBS, float(index)),
            "s": fidelity,
            "log_kl": float(index + 1 if fidelity == 0 else 4 - index),
            "log_kl_var": 0.01,
            "meas_id": f"paired_{index}",
        }
        for index in range(3)
        for fidelity in (0.0, 1.0)
    ]
    rows.append(
        {
            **dict.fromkeys(KNOBS, -1.0),
            "s": 0.0,
            "log_kl": -10.0,
            "log_kl_var": 0.01,
            "meas_id": "unpaired",
        }
    )
    return pd.DataFrame(rows).sample(frac=1, random_state=42)


def test_paired_correlation_matches_ids_and_reports_undefined(gp_history):
    count, correlation = paired_correlation(gp_history)
    assert count == 3
    assert correlation == pytest.approx(-1)
    assert paired_correlation(gp_history[gp_history["meas_id"] == "paired_0"]) == (
        1,
        None,
    )
    constant = gp_history.copy()
    constant.loc[constant["s"] == 1.0, "log_kl"] = 2.0
    assert paired_correlation(constant) == (3, None)
    mismatched = gp_history.copy()
    mismatched.loc[mismatched["s"] == 1.0, "quad_1"] += 0.1
    with pytest.raises(ValueError, match="different knob settings"):
        paired_correlation(mismatched)


def test_gp_slices_and_distinct_correlation_reports(gp_history, capsys):
    torch.set_num_threads(2)
    model = fit_gp(gp_history)
    fig = plot_gp_fidelities(model, gp_history, n_points=11)
    try:
        names = make_vocs().variable_names
        best = gp_history[gp_history["s"] == 1.0].sort_values("log_kl").iloc[0]
        for knob, ax in zip(KNOBS, fig.axes):
            for fidelity, label in ((0.0, "Low (s=0)"), (1.0, "High (s=1)")):
                curve = next(line for line in ax.lines if line.get_label() == label)
                inputs = model.train_inputs[0].new_tensor(
                    [[float(best[name]) for name in names]] * 11
                )
                inputs[:, names.index(knob)] = torch.as_tensor(curve.get_xdata())
                inputs[:, names.index("s")] = fidelity
                with torch.no_grad():
                    expected = model.posterior(inputs).mean[:, 0].numpy()
                np.testing.assert_allclose(curve.get_ydata(), expected)
    finally:
        plt.close(fig)
    print_correlations(model, gp_history)
    output = capsys.readouterr().out
    base = model.covar_module.base.outputscale.item()
    delta = model.covar_module.delta.outputscale.item()
    expected_prior = np.sqrt(base / (base + delta))
    assert "Pearson correlation (3 pairs): -1.000000" in output
    assert (
        f"GP prior cross-fidelity correlation (same knobs): {expected_prior:.6f}"
        in output
    )
    assert "GP posterior cross-fidelity correlation at paired_2:" in output
