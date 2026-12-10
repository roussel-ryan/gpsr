"""Four-dimensional objective and discrepancy GP adapted from ../optimization.py."""

import numpy as np
import pandas as pd
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from cheetah import ParticleBeam
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.means import Mean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior
from scipy.spatial import cKDTree
from xopt.generators.bayesian import ExpectedImprovementGenerator
from xopt.generators.bayesian.base_model import ModelConstructor


class TransverseKLEstimator:
    """Estimate D_KL(reconstruction || target) in (x, px, y, py).

    Distances are whitened by the target covariance. The source-density radius
    must come from the reconstructed cloud, not a nearby target particle.
    Sampling without replacement avoids duplicate points corrupting k-NN
    density estimates. Its empirical log-KL variance is a noise heuristic,
    not a calibrated reconstruction uncertainty.
    """

    def __init__(self, target: ParticleBeam, k: int = 10):
        points = self.coordinates(target)
        if k < 1 or len(points) <= k:
            raise ValueError("Require 1 <= k < number of target particles")
        self.k = k
        self.mean = points.mean(axis=0)
        self.cholesky = np.linalg.cholesky(np.cov(points, rowvar=False))
        self.target_tree = cKDTree(self.whiten(points))
        self.n_target = len(points)

    @staticmethod
    def coordinates(beam: ParticleBeam) -> np.ndarray:
        points = beam.particles.detach().cpu().numpy()
        if points.ndim != 2 or not np.isfinite(points[:, :4]).all():
            raise ValueError("Expected one finite, unbatched particle cloud")
        return points[:, :4].astype(np.float64)

    def whiten(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.solve(self.cholesky, (points - self.mean).T).T

    def _estimate(self, points: np.ndarray) -> float:
        if len(points) <= self.k:
            raise ValueError("Need more reconstructed particles than k")
        points = self.whiten(points)
        rho = cKDTree(points).query(points, k=[self.k + 1])[0][:, 0]
        nu = self.target_tree.query(points, k=[self.k])[0][:, 0]
        if np.any(rho <= 0):
            raise ValueError("Duplicate reconstructed particles invalidate k-NN KL")
        estimate = 4 * np.mean(np.log(np.maximum(nu, 1e-15) / rho))
        estimate += np.log(self.n_target / (len(points) - 1))
        return float(max(estimate, 0.0))

    def evaluate_beam(
        self, beam: ParticleBeam, n_resamples: int = 8
    ) -> dict[str, float]:
        points = self.coordinates(beam)
        n_subset = int(0.8 * len(points))
        if n_resamples < 2 or n_subset <= self.k:
            raise ValueError("Need >= 2 resamples and 80% of particle count > k")
        rng = np.random.default_rng(42)
        logs = [
            np.log(
                self._estimate(points[rng.choice(len(points), n_subset, replace=False)])
                + 1e-6
            )
            for _ in range(n_resamples)
        ]
        return {
            "log_kl": float(np.log(self._estimate(points) + 1e-6)),
            "log_kl_var": float(max(np.var(logs, ddof=1), 1e-6)),
        }


class FidelityMean(Mean):
    def __init__(self, fidelity_dim: int):
        super().__init__()
        self.fidelity_dim = fidelity_dim
        self.register_parameter("low", torch.nn.Parameter(torch.zeros(1)))
        self.register_parameter("high", torch.nn.Parameter(torch.zeros(1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x[..., self.fidelity_dim] > 0.5, self.high, self.low)


class DiscrepancyKernel(Kernel):
    """Shared Matérn kernel plus a high-fidelity-only discrepancy kernel."""

    def __init__(self, knob_dims: list[int], fidelity_dim: int):
        super().__init__()
        self.fidelity_dim = fidelity_dim
        self.base = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=len(knob_dims),
                active_dims=knob_dims,
                lengthscale_prior=GammaPrior(3.0, 6.0),
            )
        )
        self.delta = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=len(knob_dims),
                active_dims=knob_dims,
                lengthscale_prior=GammaPrior(3.0, 6.0),
            )
        )

    def forward(self, x1, x2, diag=False, **params):
        high1 = (x1[..., self.fidelity_dim] > 0.5).to(x1)
        high2 = (x2[..., self.fidelity_dim] > 0.5).to(x2)
        mask = high1 * high2 if diag else high1.unsqueeze(-1) * high2.unsqueeze(-2)
        return self.base(x1, x2, diag=diag, **params) + mask * self.delta(
            x1, x2, diag=diag, **params
        )


class MultiFidelityConstructor(ModelConstructor):
    name: str = "transverse_mf"

    def build_model(
        self,
        input_names: list[str],
        outcome_names: list[str],
        data: pd.DataFrame,
        input_bounds: dict[str, list] | None = None,
        dtype: torch.dtype = torch.double,
        device: torch.device | str = "cpu",
    ) -> ModelListGP:
        if outcome_names != ["log_kl"] or input_bounds is None:
            raise ValueError("This example requires log_kl and explicit input bounds")
        if not data["s"].isin([0.0, 1.0]).all():
            raise ValueError("Fidelity s must be exactly 0 or 1")
        fidelity_dim = input_names.index("s")
        knob_dims = [i for i, name in enumerate(input_names) if name != "s"]
        # Preserve Xopt's input order for both training and acquisition evaluation.
        train_x = torch.tensor(data[input_names].to_numpy(), dtype=dtype, device=device)
        train_y = torch.tensor(data[["log_kl"]].to_numpy(), dtype=dtype, device=device)
        train_var = torch.tensor(
            data[["log_kl_var"]].to_numpy(), dtype=dtype, device=device
        )
        bounds = torch.tensor(
            [input_bounds[name] for name in input_names], dtype=dtype, device=device
        ).T
        gp = SingleTaskGP(
            train_x,
            train_y,
            train_Yvar=train_var,
            mean_module=FidelityMean(fidelity_dim),
            covar_module=DiscrepancyKernel(knob_dims, fidelity_dim),
            input_transform=Normalize(d=len(input_names), bounds=bounds),
            outcome_transform=Standardize(m=1),
        ).to(dtype=dtype, device=device)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        return ModelListGP(gp)


class HighFidelityEI(ExpectedImprovementGenerator):
    """Use only high-fidelity observations as the improvement incumbent."""

    def _get_best_f(self, data, objective):
        high = data[data["s"] == 1.0]
        if high.empty:
            raise ValueError("Collect a high-fidelity seed before proposing candidates")
        return super()._get_best_f(high, objective)
