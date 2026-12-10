"""Synthetic multi-fidelity tuning using 4D GPSR quadrupole-scan reconstruction.

From the repository root, in an environment with GPSR installed::

    python -m pip install -r dev/beamline_tuning/requirements.txt
    python -m dev.beamline_tuning.example --output /tmp/gpsr-tuning
    python -m dev.beamline_tuning.example --smoke --output /tmp/gpsr-tuning-smoke

Layout (strengths in m^-2; lengths in m)::

    Gaussian source -> [tuning quad (0.15), drift (0.25)] x 4
                    -> reconstruction / target plane
                    -> scan quad (0.1) -> drift (1.0) -> screen

The target is an independent Gaussian source transported through a fixed
reference setting. It therefore has compatible emittances and is reachable by
the tuning section. The reference setting is NOT supplied to the optimizer.
Normal quadrupoles do not Gaussianize non-Gaussian beams.
The first evaluation uses deliberately mismatched tuning strengths
(4, 4, -4, -4) m^-2 instead of an all-zero drift lattice. This changes the
initial beam at the reconstruction plane without changing the source,
target, or reachable optimum.

Like example_reconstruction_4d.ipynb, each reconstruction fits a four-dimensional
NNParticleBeamGenerator to screen images with GPSRQuadScanLattice and LitGPSR.
Only the diagnostic lattice is included in reconstruction: its generated beam
lives at the target plane, not before the tuning section. Both fidelities use
the same saved images; only training epochs and generated particle count differ.
Longitudinal coordinates are not measured and are excluded from the objective.

Xopt uses the discrepancy GP from the prototype, proposing at s=1 but acquiring
new images and evaluating at s=0. The most promising unpromoted measurement is
periodically reconstructed at s=1. This small example deliberately runs those
jobs sequentially (no concurrent Lightning trainers or shared Torch RNG).
At least one high-fidelity seed is collected before Bayesian optimization.

Outputs include history.csv, scans/*.pt, beams.pt, summary.json and tuning.png.
The CLI writes timestamped progress to stdout and <output>/tuning.log, including
reconstruction epochs, objective values, candidate generation and failures.
Use ``python -m dev.beamline_tuning.analysis <output>`` for overlaid pre/post/target
phase-space contours, aligned density projections, and low/high-fidelity GP slices
with cross-fidelity correlation diagnostics.
The truth metrics/plots are validation-only; Xopt sees reconstructed KL only.
The finite-sample k-NN KL is clipped at zero, and its subsampling variance does
not include reconstruction/model error. Low/high budgets are illustrative,
not certified reconstruction accuracies. --smoke checks plumbing, not convergence.
"""

import argparse
import json
import logging
import sys
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import lightning as L
import pandas as pd
import torch
from cheetah import Drift, ParticleBeam, Quadrupole, Screen, Segment
from torch.utils.data import DataLoader
from xopt import VOCS, Evaluator, Xopt
from xopt.vocs import random_inputs

from gpsr.beams import NNParticleBeamGenerator, NNTransform
from gpsr.datasets import QuadScanDataset
from gpsr.modeling import GPSR, GPSRQuadScanLattice
from gpsr.train import LitGPSR

from .multifidelity import (
    HighFidelityEI,
    MultiFidelityConstructor,
    TransverseKLEstimator,
)

ENERGY = 43.36e6
KNOBS = ("quad_1", "quad_2", "quad_3", "quad_4")
INITIAL_KNOBS = dict(zip(KNOBS, (4.0, 4.0, -4.0, -4.0)))
REFERENCE = dict(zip(KNOBS, (2.0, -3.0, 3.0, -2.0)))
LOGGER = logging.getLogger("gpsr.beamline_tuning")


@contextmanager
def log_run(path: Path):
    """Route example progress to stdout and a file without changing root logging."""
    previous_level, previous_propagate = LOGGER.level, LOGGER.propagate
    console = logging.StreamHandler(sys.stdout)
    with closing(logging.FileHandler(path, encoding="utf-8")) as log_file:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        for handler in (console, log_file):
            handler.setFormatter(formatter)
            LOGGER.addHandler(handler)
        LOGGER.setLevel(logging.INFO)
        LOGGER.propagate = False
        try:
            yield
        except Exception:
            LOGGER.exception("Tuning failed")
            raise
        finally:
            for handler in (console, log_file):
                LOGGER.removeHandler(handler)
            console.close()
            LOGGER.setLevel(previous_level)
            LOGGER.propagate = previous_propagate


class ReconstructionProgress(L.Callback):
    def __init__(self, measurement_id: str, fidelity: float, epochs: int):
        self.measurement_id = measurement_id
        self.fidelity = fidelity
        self.epochs = epochs

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch == 1 or epoch == self.epochs or epoch % max(1, self.epochs // 10) == 0:
            LOGGER.info(
                "%s s=%g: epoch %d/%d, loss=%.6g",
                self.measurement_id,
                self.fidelity,
                epoch,
                self.epochs,
                trainer.callback_metrics["loss"].item(),
            )


@dataclass(frozen=True)
class Fidelity:
    particles: int
    epochs: int

    def __post_init__(self):
        if self.particles < 32 or self.epochs < 1:
            raise ValueError("Require at least 32 particles and one training epoch")


@dataclass(frozen=True)
class Settings:
    low: Fidelity = Fidelity(512, 60)
    high: Fidelity = Fidelity(4096, 300)
    source_particles: int = 8192
    target_particles: int = 32768
    scan_points: int = 17
    pixels: int = 64
    seed: int = 42
    accelerator: str = "cpu"

    def __post_init__(self):
        if min(self.source_particles, self.target_particles) < 32:
            raise ValueError("Require at least 32 source and target particles")
        if self.scan_points < 3 or self.pixels < 8:
            raise ValueError("Require at least 3 scan points and 8 pixels per axis")
        if (
            self.high.particles <= self.low.particles
            or self.high.epochs <= self.low.epochs
        ):
            raise ValueError("High fidelity must use more particles and epochs")


def gaussian_source(n_particles: int, seed: int) -> ParticleBeam:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ParticleBeam.from_parameters(
            num_particles=n_particles,
            energy=torch.tensor(ENERGY),
            sigma_x=torch.tensor(3e-4),
            sigma_px=torch.tensor(1.5e-4),
            sigma_y=torch.tensor(2e-4),
            sigma_py=torch.tensor(2e-4),
            sigma_tau=torch.tensor(1e-6),
            sigma_p=torch.tensor(1e-6),
        )


def tuning_section(knobs: dict[str, float]) -> Segment:
    return Segment(
        [
            element
            for name in KNOBS
            for element in (
                Quadrupole(
                    length=torch.tensor(0.15),
                    k1=torch.tensor(float(knobs[name])),
                    name=name,
                ),
                Drift(length=torch.tensor(0.25)),
            )
        ]
    )


class TuningProblem:
    def __init__(self, settings: Settings, output: Path):
        self.settings = settings
        self.output = output
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "scans").mkdir()
        self.source = gaussian_source(settings.source_particles, settings.seed)
        self.target = tuning_section(REFERENCE)(
            gaussian_source(settings.target_particles, settings.seed + 1)
        )
        self.objective = TransverseKLEstimator(self.target)
        self.scan_parameters = torch.linspace(-25.0, 25.0, settings.scan_points)[
            :, None
        ]
        self.screen = Screen(
            resolution=(settings.pixels, settings.pixels),
            pixel_size=torch.full((2,), 0.012 / settings.pixels),
            kde_bandwidth=torch.tensor(0.012 / settings.pixels),
            method="kde",
            is_active=True,
        )
        self.measurements: dict[str, dict[str, float]] = {}
        self.next_measurement = 0
        torch.save(
            {
                "source": self.source.particles,
                "target": self.target.particles,
                "energy": ENERGY,
                "reference_knobs": REFERENCE,
                "settings": asdict(settings),
            },
            self.output / "beams.pt",
        )

    def beam_at_target(self, knobs: dict[str, float]) -> ParticleBeam:
        with torch.no_grad():
            return tuning_section(knobs)(self.source)

    def diagnostic_lattice(self) -> GPSRQuadScanLattice:
        return GPSRQuadScanLattice(0.1, 1.0, screen=deepcopy(self.screen))

    def acquire(self, knobs: dict[str, float]) -> str:
        measurement_id = f"scan_{self.next_measurement:04d}"
        LOGGER.info(
            "Acquiring %s: %d scan points, knobs=%s",
            measurement_id,
            self.settings.scan_points,
            knobs,
        )
        lattice = self.diagnostic_lattice()
        with torch.no_grad():
            lattice.set_lattice_parameters(self.scan_parameters)
            images = lattice.track_and_observe(self.beam_at_target(knobs))[0]
        self.next_measurement += 1
        self.measurements[measurement_id] = dict(knobs)
        torch.save(
            {
                "parameters": self.scan_parameters,
                "images": images.detach().clone(),
                "knobs": knobs,
            },
            self.output / "scans" / f"{measurement_id}.pt",
        )
        LOGGER.info(
            "Saved %s images with shape %s", measurement_id, tuple(images.shape)
        )
        return measurement_id

    def reconstruct(self, measurement_id: str, fidelity: float) -> ParticleBeam:
        if fidelity not in (0.0, 1.0):
            raise ValueError("Fidelity must be exactly 0 or 1")
        budget = self.settings.high if fidelity == 1.0 else self.settings.low
        started = perf_counter()
        LOGGER.info(
            "Reconstructing %s at s=%g: %d particles, %d epochs, accelerator=%s",
            measurement_id,
            fidelity,
            budget.particles,
            budget.epochs,
            self.settings.accelerator,
        )
        scan = torch.load(
            self.output / "scans" / f"{measurement_id}.pt", weights_only=True
        )
        dataset = QuadScanDataset(
            scan["parameters"], (scan["images"],), deepcopy(self.screen)
        )
        L.seed_everything(self.settings.seed, workers=True)
        model = GPSR(
            NNParticleBeamGenerator(
                budget.particles,
                ENERGY,
                n_dim=4,
                transformer=NNTransform(2, 20, output_scale=1e-3, phase_space_dim=4),
            ),
            self.diagnostic_lattice(),
        )
        lit_model = LitGPSR(model)
        trainer = L.Trainer(
            max_epochs=budget.epochs,
            accelerator=self.settings.accelerator,
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            deterministic=True,
            callbacks=[ReconstructionProgress(measurement_id, fidelity, budget.epochs)],
        )
        trainer.fit(
            lit_model,
            DataLoader(dataset, batch_size=min(8, len(dataset)), shuffle=False),
        )
        model.cpu().eval()
        with torch.no_grad():
            beam = model.beam_generator()
        LOGGER.info(
            "Reconstructed %s at s=%g in %.1f seconds",
            measurement_id,
            fidelity,
            perf_counter() - started,
        )
        return beam

    def evaluate(self, inputs: dict) -> dict:
        if inputs["s"] != 0.0:
            raise ValueError("New acquisitions must be evaluated at s=0")
        knobs = {name: float(inputs[name]) for name in KNOBS}
        measurement_id = self.acquire(knobs)
        metrics = self.objective.evaluate_beam(self.reconstruct(measurement_id, 0.0))
        LOGGER.info("%s s=0 objective: %s", measurement_id, metrics)
        return {**metrics, "meas_id": measurement_id}

    def promote(self, measurement_id: str) -> dict:
        LOGGER.info("Promoting %s to s=1 using its saved images", measurement_id)
        metrics = self.objective.evaluate_beam(self.reconstruct(measurement_id, 1.0))
        LOGGER.info("%s s=1 objective: %s", measurement_id, metrics)
        return {
            **self.measurements[measurement_id],
            "s": 1.0,
            **metrics,
            "meas_id": measurement_id,
        }


def make_vocs() -> VOCS:
    return VOCS(
        variables={**{name: [-5.0, 5.0] for name in KNOBS}, "s": [0.0, 1.0]},
        objectives={"log_kl": "MINIMIZE"},
    )


def make_xopt(problem: TuningProblem) -> Xopt:
    vocs = make_vocs()
    return Xopt(
        vocs=vocs,
        evaluator=Evaluator(function=problem.evaluate),
        generator=HighFidelityEI(
            vocs=vocs,
            gp_constructor=MultiFidelityConstructor(),
            fixed_features={"s": 1.0},
        ),
    )


def promote_best(xopt: Xopt, problem: TuningProblem) -> None:
    high_ids = xopt.data.loc[xopt.data["s"] == 1.0, "meas_id"]
    eligible = xopt.data[(xopt.data["s"] == 0.0) & ~xopt.data["meas_id"].isin(high_ids)]
    if eligible.empty:
        raise ValueError("No unpromoted measurement remains")
    measurement_id = eligible.sort_values("log_kl").iloc[0]["meas_id"]
    xopt.add_data(pd.DataFrame([problem.promote(measurement_id)]))


def run_tuning(
    problem: TuningProblem,
    initial_points: int = 5,
    steps: int = 10,
    high_every: int = 2,
) -> Xopt:
    if initial_points < 2 or steps < 0 or high_every < 1:
        raise ValueError("Require initial_points >= 2, steps >= 0 and high_every >= 1")
    LOGGER.info(
        "Starting tuning: %d initial points, %d Bayesian steps, high fidelity every %d steps",
        initial_points,
        steps,
        high_every,
    )
    xopt = make_xopt(problem)
    initial = random_inputs(xopt.vocs, initial_points - 1, seed=problem.settings.seed)
    initial.insert(0, {**INITIAL_KNOBS, "s": 0.0})
    for index, point in enumerate(initial, start=1):
        LOGGER.info("Initial evaluation %d/%d", index, initial_points)
        point["s"] = 0.0
        xopt.evaluate_data([point])
        xopt.data.to_csv(problem.output / "history.csv", index=False)
    promote_best(xopt, problem)
    xopt.data.to_csv(problem.output / "history.csv", index=False)
    for step in range(steps):
        LOGGER.info(
            "Bayesian step %d/%d: fitting GP and generating a candidate at s=1",
            step + 1,
            steps,
        )
        candidate = xopt.generator.generate(1)[0]
        LOGGER.info("Candidate: %s; acquiring at s=0", candidate)
        candidate["s"] = 0.0
        xopt.evaluate_data([candidate])
        if (step + 1) % high_every == 0 or step == steps - 1:
            promote_best(xopt, problem)
        xopt.data.to_csv(problem.output / "history.csv", index=False)
        LOGGER.info("Saved history after Bayesian step %d/%d", step + 1, steps)
    LOGGER.info("Tuning complete: %d evaluations", len(xopt.data))
    return xopt


def save_summary(problem: TuningProblem, xopt: Xopt) -> dict:
    LOGGER.info("Evaluating simulation truth and saving summary and comparison plot")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    best = xopt.data[xopt.data["s"] == 1.0].sort_values("log_kl").iloc[0]
    knobs = {name: float(best[name]) for name in KNOBS}
    first = xopt.data[xopt.data["s"] == 0.0].iloc[0]
    initial = problem.beam_at_target({name: float(first[name]) for name in KNOBS})
    final = problem.beam_at_target(knobs)
    reference = problem.beam_at_target(REFERENCE)
    summary = {
        "best_high_fidelity_knobs": knobs,
        "best_reconstructed_log_kl": float(best["log_kl"]),
        "initial_truth_log_kl": problem.objective.evaluate_beam(initial)["log_kl"],
        "best_truth_log_kl": problem.objective.evaluate_beam(final)["log_kl"],
        "reference_truth_log_kl": problem.objective.evaluate_beam(reference)["log_kl"],
        "low_evaluations": int((xopt.data["s"] == 0).sum()),
        "high_evaluations": int((xopt.data["s"] == 1).sum()),
    }
    (problem.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for fidelity, label in ((0.0, "low"), (1.0, "high")):
        rows = xopt.data[xopt.data["s"] == fidelity]
        axes[0].scatter(rows.index, rows.log_kl, label=label)
    axes[0].set(xlabel="Evaluation", ylabel="Reconstructed log(KL + 1e-6)")
    axes[0].legend()
    for beam, label in (
        (initial, "initial"),
        (final, "selected"),
        (problem.target, "target"),
    ):
        points = problem.objective.coordinates(beam)[:1500] * 1e3
        for ax, (i, j) in zip(axes[1:], ((0, 1), (2, 3))):
            ax.scatter(points[:, i], points[:, j], s=2, alpha=0.2, label=label)
    axes[1].set(xlabel="x [mm]", ylabel="px [1e-3]", title="Simulation truth")
    axes[2].set(xlabel="y [mm]", ylabel="py [1e-3]", title="Simulation truth")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(problem.output / "tuning.png", dpi=150)
    plt.close(fig)
    LOGGER.info("Results saved in %s", problem.output.resolve())
    LOGGER.info("Summary:\n%s", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--initial-points", type=int, default=5)
    parser.add_argument("--high-every", type=int, default=2)
    parser.add_argument("--low-epochs", type=int, default=60)
    parser.add_argument("--high-epochs", type=int, default=300)
    parser.add_argument("--accelerator", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    settings = Settings(
        low=Fidelity(512, args.low_epochs),
        high=Fidelity(4096, args.high_epochs),
        accelerator=args.accelerator,
    )
    if args.smoke:
        settings = Settings(
            low=Fidelity(64, 2),
            high=Fidelity(128, 3),
            source_particles=256,
            target_particles=1024,
            scan_points=5,
            pixels=16,
            accelerator=args.accelerator,
        )
    problem = TuningProblem(settings, args.output)
    with log_run(problem.output / "tuning.log"):
        LOGGER.info("Run directory: %s", problem.output.resolve())
        LOGGER.info("Settings: %s", asdict(settings))
        xopt = run_tuning(
            problem,
            initial_points=2 if args.smoke else args.initial_points,
            steps=1 if args.smoke else args.steps,
            high_every=args.high_every,
        )
        save_summary(problem, xopt)


if __name__ == "__main__":
    main()
