"""Compare pre/post-tuning and target distributions from a saved example run.

Run from the repository root with the example's dependencies installed::

    python -m dev.beamline_tuning.analysis gpsr_tuning
    python -m dev.beamline_tuning.analysis gpsr_tuning/history.csv --bins 60

Reads history.csv and beams.pt; no reconstruction or optimization is rerun.
Pre-optimization means the first s=0 measurement, and post-optimization means
the lowest log_kl among s=1 measurements, matching the example's recommendation.
Both source clouds are tracked to the reconstruction plane using the example's
tuning lattice. These are simulation-truth distributions, NOT GPSR reconstructions
(the run does not save reconstructed particles).

Writes beam_comparison.png in the run directory by default. The x/px and y/py
planes overlay all three distributions with aligned position/momentum marginals.
Marginals are probability densities, using all particles and common bin edges,
so the larger target sample is not given greater weight. Joint contours show
10%, 50%, and 90% of each distribution's peak density after one-bin Gaussian
smoothing, not enclosed-probability levels. Cheetah px/py are normalized momenta,
not physical momenta in eV/c.

Also refits the example's discrepancy GP to all saved observations and writes
gp_fidelities.png: one-dimensional low/high-fidelity posterior slices through the
best high-fidelity setting, with other knobs fixed and 95% latent credible bands.
Only observations actually on each slice are overlaid. The run does not save a GP
checkpoint, so this is a refit, not restoration of the exact online model.

Prints Pearson correlation of log_kl for matched measurement IDs, the learned
same-knob prior cross-fidelity correlation, and posterior correlation at the
best setting. These are different statistics: the discrepancy kernel constrains
prior correlation to be nonnegative, while empirical correlation need not be.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.models import SingleTaskGP
from cheetah import ParticleBeam
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from .example import KNOBS, make_vocs, tuning_section
from .multifidelity import HighFidelityEI, MultiFidelityConstructor


@dataclass(frozen=True)
class BeamComparison:
    beams: dict[str, ParticleBeam]
    initial_measurement: str
    best_measurement: str
    best_log_kl: float


def load_comparison(path: Path) -> BeamComparison:
    history_path = path / "history.csv" if path.is_dir() else path
    history = pd.read_csv(history_path)
    required = [*KNOBS, "s", "log_kl", "meas_id"]
    missing = set(required) - set(history.columns)
    if missing:
        raise ValueError(f"History is missing columns: {sorted(missing)}")
    if not np.isfinite(history[[*KNOBS, "s", "log_kl"]].to_numpy()).all():
        raise ValueError(
            "History must contain finite knob settings, fidelities and KLs"
        )
    low = history[history["s"] == 0.0]
    high = history[history["s"] == 1.0]
    if low.empty or high.empty:
        raise ValueError("History must include both s=0 and s=1 measurements")
    initial = low.iloc[0]
    best = high.loc[high["log_kl"].idxmin()]

    saved = torch.load(
        history_path.parent / "beams.pt", map_location="cpu", weights_only=True
    )
    source = ParticleBeam(
        particles=saved["source"],
        energy=torch.as_tensor(saved["energy"]).to(saved["source"]),
    )
    target = ParticleBeam(
        particles=saved["target"],
        energy=torch.as_tensor(saved["energy"]).to(saved["target"]),
    )
    with torch.no_grad():
        beams = {
            name: tuning_section({knob: float(row[knob]) for knob in KNOBS})(source)
            for name, row in (
                ("Pre-optimization", initial),
                ("Post-optimization", best),
            )
        }
    beams["Target"] = target
    return BeamComparison(
        beams=beams,
        initial_measurement=str(initial["meas_id"]),
        best_measurement=str(best["meas_id"]),
        best_log_kl=float(best["log_kl"]),
    )


def plot_comparison(comparison: BeamComparison, bins: int = 60) -> Figure:
    if bins < 4:
        raise ValueError("Use at least four histogram bins")
    clouds = {
        name: beam.particles[:, :4].detach().cpu().numpy() * 1e3
        for name, beam in comparison.beams.items()
    }
    for name, points in clouds.items():
        if points.ndim != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError(f"{name} must contain a finite, unbatched particle cloud")
    lower = np.min([points.min(axis=0) for points in clouds.values()], axis=0)
    upper = np.max([points.max(axis=0) for points in clouds.values()], axis=0)
    span = upper - lower
    if np.any(span <= 0):
        raise ValueError("Position and momentum coordinates must have nonzero extent")
    edges = [
        np.linspace(lo - 0.05 * width, hi + 0.05 * width, bins + 1)
        for lo, hi, width in zip(lower, upper, span)
    ]
    styles = {
        "Pre-optimization": ("tab:blue", "-"),
        "Post-optimization": ("tab:orange", "-"),
        "Target": ("black", "--"),
    }
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    panels = fig.add_gridspec(1, 2)
    for panel, (position, momentum, label) in enumerate(((0, 1, "x"), (2, 3, "y"))):
        grid = panels[panel].subgridspec(
            2, 2, height_ratios=(1, 3), width_ratios=(3, 1), hspace=0.05, wspace=0.05
        )
        joint = fig.add_subplot(grid[1, 0])
        position_ax = fig.add_subplot(grid[0, 0], sharex=joint)
        momentum_ax = fig.add_subplot(grid[1, 1], sharey=joint)
        x_edges, p_edges = edges[position], edges[momentum]
        for name, points in clouds.items():
            color, linestyle = styles[name]
            position_density, _ = np.histogram(
                points[:, position], bins=x_edges, density=True
            )
            momentum_density, _ = np.histogram(
                points[:, momentum], bins=p_edges, density=True
            )
            position_ax.stairs(
                position_density, x_edges, color=color, linestyle=linestyle
            )
            momentum_ax.stairs(
                momentum_density,
                p_edges,
                orientation="horizontal",
                color=color,
                linestyle=linestyle,
            )
            histogram, _, _ = np.histogram2d(
                points[:, position], points[:, momentum], bins=(x_edges, p_edges)
            )
            smoothed = gaussian_filter(histogram, sigma=1.0)
            joint.contour(
                (x_edges[:-1] + x_edges[1:]) / 2,
                (p_edges[:-1] + p_edges[1:]) / 2,
                smoothed.T / smoothed.max(),
                levels=(0.1, 0.5, 0.9),
                colors=[color],
                linestyles=linestyle,
                linewidths=1.3,
            )
        joint.set(
            xlabel=f"{label} [mm]",
            ylabel=f"$p_{label}$ [$10^{{-3}}$]",
            xlim=(x_edges[0], x_edges[-1]),
            ylim=(p_edges[0], p_edges[-1]),
        )
        position_ax.set(ylabel="Density [mm$^{-1}$]", ylim=(0, None))
        momentum_ax.set(xlabel="Density\nper $10^{-3}$", xlim=(0, None))
        position_ax.tick_params(labelbottom=False)
        momentum_ax.tick_params(labelleft=False)
        joint.grid(alpha=0.2)
    fig.suptitle(
        "Beam distributions at reconstruction plane (simulation truth)\n"
        f"Pre: {comparison.initial_measurement} | "
        f"Post: {comparison.best_measurement} "
        f"(best s=1, log KL={comparison.best_log_kl:.3f})"
    )
    fig.legend(
        handles=[
            Line2D([], [], color=color, linestyle=linestyle, label=name)
            for name, (color, linestyle) in styles.items()
        ],
        loc="outside lower center",
        ncol=3,
    )
    return fig


def fit_gp(history: pd.DataFrame) -> SingleTaskGP:
    vocs = make_vocs()
    columns = [*vocs.variable_names, "log_kl", "log_kl_var", "meas_id"]
    missing = set(columns) - set(history.columns)
    if missing:
        raise ValueError(f"GP history is missing columns: {sorted(missing)}")
    if not np.isfinite(history[columns[:-1]].to_numpy()).all():
        raise ValueError("GP inputs, objectives and variances must be finite")
    if (history["log_kl_var"] <= 0).any():
        raise ValueError("GP observation variances must be positive")
    if set(history["s"]) != {0.0, 1.0}:
        raise ValueError(
            "GP history must contain both s=0 and s=1, and no other fidelities"
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        generator = HighFidelityEI(
            vocs=vocs,
            gp_constructor=MultiFidelityConstructor(),
            fixed_features={"s": 1.0},
        )
        model = generator.train_model(history)
    return model.models[0]


def plot_gp_fidelities(
    model: SingleTaskGP, history: pd.DataFrame, n_points: int = 150
) -> Figure:
    if n_points < 2:
        raise ValueError("GP slices require at least two points")
    vocs = make_vocs()
    names = vocs.variable_names
    best = history[history["s"] == 1.0].sort_values("log_kl").iloc[0]
    anchor = model.train_inputs[0].new_tensor([float(best[name]) for name in names])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True, layout="constrained")
    for knob, ax in zip(KNOBS, axes.flat):
        values = torch.linspace(
            *model.input_transform.bounds[:, names.index(knob)].tolist(),
            n_points,
            dtype=anchor.dtype,
            device=anchor.device,
        )
        inputs = anchor.repeat(n_points, 1)
        inputs[:, names.index(knob)] = values
        other_knobs = [name for name in KNOBS if name != knob]
        on_slice = np.isclose(
            history[other_knobs].to_numpy(),
            best[other_knobs].to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-8,
        ).all(axis=1)
        for fidelity, color, label in (
            (0.0, "tab:blue", "Low (s=0)"),
            (1.0, "tab:orange", "High (s=1)"),
        ):
            inputs[:, names.index("s")] = fidelity
            with torch.no_grad():
                posterior = model.posterior(inputs)
                mean = posterior.mean[:, 0].cpu().numpy()
                interval = 1.96 * posterior.variance[:, 0].sqrt().cpu().numpy()
            ax.plot(values.cpu().numpy(), mean, color=color, label=label)
            ax.fill_between(
                values.cpu().numpy(),
                mean - interval,
                mean + interval,
                color=color,
                alpha=0.2,
            )
            observed = history[on_slice & (history["s"] == fidelity)]
            ax.errorbar(
                observed[knob],
                observed["log_kl"],
                yerr=1.96 * np.sqrt(observed["log_kl_var"]),
                fmt="o",
                color=color,
                capsize=3,
            )
        ax.axvline(float(best[knob]), color="black", linestyle=":", linewidth=1)
        ax.set(xlabel=f"{knob} [m$^{{-2}}$]", ylabel="log(KL + 1e-6)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fixed = ", ".join(f"{name}={best[name]:.3f}" for name in KNOBS)
    fig.suptitle(
        "Refitted low/high-fidelity GP: mean and 95% latent credible bands\n"
        f"Slices through {best['meas_id']}; other knobs fixed at {fixed}"
    )
    return fig


def paired_correlation(history: pd.DataFrame) -> tuple[int, float | None]:
    columns = ["meas_id", *KNOBS, "log_kl"]
    pairs = history.loc[history["s"] == 0.0, columns].merge(
        history.loc[history["s"] == 1.0, columns],
        on="meas_id",
        suffixes=("_low", "_high"),
        validate="one_to_one",
    )
    if not np.allclose(
        pairs[[f"{name}_low" for name in KNOBS]],
        pairs[[f"{name}_high" for name in KNOBS]],
        rtol=1e-8,
        atol=1e-8,
    ):
        raise ValueError("Paired measurement IDs have different knob settings")
    low, high = pairs["log_kl_low"], pairs["log_kl_high"]
    if len(pairs) < 2 or low.nunique() < 2 or high.nunique() < 2:
        return len(pairs), None
    return len(pairs), float(np.corrcoef(low, high)[0, 1])


def print_correlations(model: SingleTaskGP, history: pd.DataFrame) -> None:
    count, empirical = paired_correlation(history)
    if empirical is None:
        print(
            f"Paired log-KL Pearson correlation ({count} pairs): undefined "
            "(requires >=2 matched measurements with nonconstant values)"
        )
    else:
        print(f"Paired log-KL Pearson correlation ({count} pairs): {empirical:.6f}")
    names = make_vocs().variable_names
    best = history[history["s"] == 1.0].sort_values("log_kl").iloc[0]
    inputs = model.train_inputs[0].new_tensor(
        [[float(best[name]) for name in names]] * 2
    )
    inputs[:, names.index("s")] = inputs.new_tensor([0.0, 1.0])
    with torch.no_grad():
        prior_cov = model.covar_module(model.transform_inputs(inputs)).to_dense()
        posterior_cov = model.posterior(inputs).distribution.covariance_matrix
        for label, covariance in (
            ("GP prior cross-fidelity correlation (same knobs)", prior_cov),
            (
                f"GP posterior cross-fidelity correlation at {best['meas_id']}",
                posterior_cov,
            ),
        ):
            correlation = (
                covariance[0, 1] / (covariance[0, 0] * covariance[1, 1]).sqrt()
            )
            print(f"{label}: {correlation.item():.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Run directory or history.csv")
    parser.add_argument("--output", type=Path, help="Output figure path")
    parser.add_argument(
        "--gp-output", type=Path, help="GP figure path (default: run/gp_fidelities.png)"
    )
    parser.add_argument("--bins", type=int, default=60)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    comparison = load_comparison(args.input)
    run_dir = args.input if args.input.is_dir() else args.input.parent
    output = args.output or run_dir / "beam_comparison.png"
    fig = plot_comparison(comparison, bins=args.bins)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(
        f"Pre: {comparison.initial_measurement}; "
        f"post: {comparison.best_measurement} "
        f"(best high-fidelity log KL={comparison.best_log_kl:.6g})"
    )
    print(f"Saved {output.resolve()}")
    history_path = args.input / "history.csv" if args.input.is_dir() else args.input
    history = pd.read_csv(history_path)
    print(f"Refitting the discrepancy GP to {len(history)} observations...")
    model = fit_gp(history)
    print_correlations(model, history)
    gp_output = args.gp_output or run_dir / "gp_fidelities.png"
    gp_fig = plot_gp_fidelities(model, history)
    gp_fig.savefig(gp_output, dpi=180)
    plt.close(gp_fig)
    print(f"Saved {gp_output.resolve()}")


if __name__ == "__main__":
    main()
