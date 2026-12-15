import math
from abc import abstractmethod, ABC
from collections.abc import Sequence
from typing import Any

import torch
from torch import Size, Tensor
from torch.nn import Module
from torch.distributions import MultivariateNormal, Distribution

from cheetah.particles import ParticleBeam

from gpsr._imports import import_from_path, to_import_path


class BeamGenerator(torch.nn.Module, ABC):
    energy: Tensor
    """Reference particle energy [eV] of the generated beam.

    A single scalar that defines the phase-space coordinate system. Consumers
    that pair the beam with an external model (e.g. a tracking simulation) read
    it here without sampling a beam. Only an annotation, so a subclass is free to
    supply it as a buffer, a plain attribute or a property -- a concrete property
    here would break the first two.
    """

    @abstractmethod
    def forward(self) -> ParticleBeam:
        pass

    def get_config(self) -> dict:
        """Return JSON-serializable kwargs that reconstruct this generator.

        The returned dict, passed to ``from_config``, must rebuild an
        architecturally-equivalent (but *untrained*) generator. Trained weights
        are not part of the config -- they are persisted and restored separately
        via ``state_dict`` / ``load_state_dict``. This lets a generator be made
        self-describing (e.g. embedded in a checkpoint) without pickling the
        object or its class internals.

        Optional: generators that cannot describe themselves leave this raising,
        and callers that want a self-contained checkpoint catch the error.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement get_config(), so it cannot "
            "be reconstructed from a config; rebuild it explicitly and restore "
            "weights via load_state_dict."
        )

    @classmethod
    def from_config(cls, config: dict) -> "BeamGenerator":
        """Reconstruct an untrained generator from ``get_config`` output.

        Defaults to ``cls(**config)``; override if construction does not map
        directly onto keyword arguments.
        """
        return cls(**config)


class Transform(Module, ABC):
    """Maps base-distribution samples to phase-space coordinates.

    The trainable part of a ``BeamGenerator``: it takes a batch of samples shaped
    ``(n_particles, phase_space_dim)`` and returns coordinates of the same shape.
    """

    @abstractmethod
    def forward(self, X: Tensor) -> Tensor:
        pass

    def get_config(self) -> dict:
        """Return JSON-serializable kwargs that reconstruct this transform.

        Same contract as ``BeamGenerator.get_config``: the returned dict, passed
        to ``from_config``, rebuilds an architecturally-equivalent but *untrained*
        transform, and weights are restored separately via ``load_state_dict``.

        Optional: transforms that cannot describe themselves leave this raising.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement get_config(), so it cannot "
            "be reconstructed from a config; rebuild it explicitly and restore "
            "weights via load_state_dict."
        )

    @classmethod
    def from_config(cls, config: dict) -> "Transform":
        """Reconstruct an untrained transform from ``get_config`` output.

        Defaults to ``cls(**config)``; override if construction does not map
        directly onto keyword arguments.
        """
        return cls(**config)


def build_transform(transform: dict) -> Transform:
    """Construct a fresh (untrained) ``Transform`` from a config dict.

    Parameters
    ----------
    transform : dict
        ``{"cls": <class or import path>, "config": <get_config kwargs>}``, as
        stored by ``NNParticleBeamGenerator.get_config``.

    Returns
    -------
    Transform
        Untrained transform of the named class/config.
    """
    transform_cls: type[Transform] = import_from_path(to_import_path(transform["cls"]))
    return transform_cls.from_config(transform.get("config") or {})


def _activation_config(activation: Module) -> str:
    """Return an activation's import path, raising if its class alone is not enough.

    Only the class is recorded, so the activation must be rebuildable by calling it
    with no arguments. Non-default constructor arguments (``LeakyReLU(0.2)``) and
    learnable parameters (``PReLU``) both raise.
    """
    name = type(activation).__name__
    if any(True for _ in activation.parameters()):
        raise NotImplementedError(
            f"Activation {name} has learnable parameters, which a config cannot "
            "describe. Use a parameter-free activation, or rebuild the transform "
            "explicitly and restore weights via load_state_dict."
        )
    try:
        defaults_match = activation.extra_repr() == type(activation)().extra_repr()
    except TypeError:
        defaults_match = False
    if not defaults_match:
        raise NotImplementedError(
            f"Activation {activation!r} is not reconstructible from its class "
            "alone, so a config cannot describe it. Use an activation with "
            "default arguments, or rebuild the transform explicitly and restore "
            "weights via load_state_dict."
        )
    return to_import_path(type(activation))


class NNTransform(Transform):
    def __init__(
        self,
        n_hidden: int,
        width: int,
        dropout: float = 0.0,
        activation: Module | str = torch.nn.Tanh(),
        output_scale: float | Sequence[float] = 1e-2,
        phase_space_dim: int = 6,
    ):
        """Nonparametric transformation - NN.

        ``output_scale`` multiplies the network output: one number for every
        coordinate, or one per coordinate (length ``phase_space_dim``) when they
        differ by orders of magnitude. Fixed, not trained.

        ``activation`` may be a module or the dotted import path of one (which is
        instantiated with no arguments), so a config can name it. The same
        instance is reused at every layer.
        """
        super(NNTransform, self).__init__()

        if isinstance(activation, str):
            activation = import_from_path(activation)()

        layer_sequence = [torch.nn.Linear(phase_space_dim, width), activation]

        for i in range(n_hidden):
            layer_sequence.append(torch.nn.Linear(width, width))
            layer_sequence.append(torch.nn.Dropout(dropout))
            layer_sequence.append(activation)

        layer_sequence.append(torch.nn.Linear(width, phase_space_dim))

        self.stack = torch.nn.Sequential(*layer_sequence)
        output_scale = torch.as_tensor(output_scale, dtype=torch.float32)
        if output_scale.ndim > 1 or output_scale.numel() not in (1, phase_space_dim):
            raise ValueError(
                f"output_scale must be a scalar or have length phase_space_dim="
                f"{phase_space_dim}, got shape {tuple(output_scale.shape)}"
            )
        self.register_buffer("output_scale", output_scale)

    def get_config(self) -> dict:
        """Reconstruction kwargs, read back off the built layer stack.

        Raises ``NotImplementedError`` for an activation that cannot be rebuilt
        from its class alone -- see ``_activation_config``.
        """
        first_linear = self.stack[0]
        # One Dropout per hidden layer, so counting them recovers n_hidden.
        dropouts = [
            layer for layer in self.stack if isinstance(layer, torch.nn.Dropout)
        ]
        return {
            "n_hidden": len(dropouts),
            "width": first_linear.out_features,
            "dropout": dropouts[0].p if dropouts else 0.0,
            "activation": _activation_config(self.stack[1]),
            "output_scale": (
                float(self.output_scale)
                if self.output_scale.ndim == 0
                else [float(v) for v in self.output_scale]
            ),
            "phase_space_dim": first_linear.in_features,
        }

    def forward(self, X: Tensor) -> Tensor:
        return self.stack(X) * self.output_scale


class ResNNTransform(torch.nn.Module):
    """
    Residual Neural Network Transform for phase space data.

    This transformer contains a 2-step model, which first aims to learn the
    linear transformation of the input phase space data, followed by a residual
    neural network that captures more complex, non-linear relationships.

    This reduces the complexity that the residual network needs to capture,
    making the overall model more efficient and easier to train.

    """

    def __init__(
        self,
        n_hidden: int = 2,
        width: int = 20,
        activation: Module = torch.nn.LeakyReLU(),
        log_output_scale: float = -2.0,
        phase_space_dim: int = 6,
        use_skip_connection: bool = False,
        track_metrics: bool = False,
    ):
        """
        Initialize the Residual Neural Network Transformer.

        Parameters
        ----------
        n_hidden : int
            Number of hidden layers in the residual network.
        width : int
            Width of each hidden layer.
        activation : Module
            Activation function to use in the residual network.
        log_output_scale : float
            Logarithm of the output scale factor.
        phase_space_dim : int
            Dimensionality of the input phase space data.
        use_skip_connection : bool
            Whether to use a skip connection for the residual network.
        track_metrics : bool
            Whether to track metrics such as residual ratio and norms.

        """
        super().__init__()
        # First layer before the main network
        self.first_layer = torch.nn.Linear(phase_space_dim, phase_space_dim)
        # use a linear activation for the first layer
        self.first_layer_activation = torch.nn.LeakyReLU(negative_slope=1.0)

        # residual network: phase_space_dim -> width -> ... -> width -> phase_space_dim
        if n_hidden < 1:
            raise ValueError("n_hidden must be at least 1")

        layers = [torch.nn.Linear(phase_space_dim, width), activation]
        for _ in range(n_hidden - 1):
            layers += [torch.nn.Linear(width, width), activation]
        layers.append(torch.nn.Linear(width, phase_space_dim))
        self.resnet = torch.nn.Sequential(*layers)

        self.log_output_scale = torch.nn.Parameter(torch.tensor(log_output_scale))

        self.use_skip_connection = use_skip_connection

        # alpha scales the resnet's contribution; only trainable when the
        # skip connection is used, otherwise it's fixed at 1 (full resnet output)
        if use_skip_connection:
            self.alpha = torch.nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("alpha", torch.tensor(1.0))

        self.track_metrics = track_metrics

        if self.track_metrics:
            self.residual_ratio = 0.0
            self.first_layer_norm = 0.0
            self.residual_norm = 0.0

    @property
    def output_scale(self):
        return 10**self.log_output_scale

    @property
    def linear_parameters(self):
        return [
            *self.first_layer.parameters(),
            *self.first_layer_activation.parameters(),
        ] + [self.log_output_scale]

    @property
    def resnet_parameters(self):
        return list(self.resnet.parameters()) + (
            [self.alpha] if hasattr(self, "alpha") else []
        )

    def freeze_and_zero_resnet(self):
        # freeze all parameters in the resnet and set alpha to zero if it exists
        for param in self.resnet_parameters:
            param.requires_grad = False
        if hasattr(self, "alpha"):
            self.alpha.zero_()

    def unfreeze_resnet(self):
        # unfreeze all parameters in the resnet and set alpha to trainable if it exists
        for param in self.resnet_parameters:
            param.requires_grad = True

    def linear_forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the initial linear transformation layer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor representing the phase space data.

        Returns
        -------
        torch.Tensor
            Output of the first layer after applying the activation function.
        """
        x = self.first_layer(x)
        x = self.first_layer_activation(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # always pass through the first layer
        x = self.linear_forward(x)

        # send the output of the first layer through the residual network
        residual = self.resnet(x) * self.alpha

        if self.track_metrics:
            # compute the residual ratio and norms for tracking purposes
            with torch.no_grad():
                res_norm = torch.norm(residual, dim=-1).mean()
                first_layer_norm = torch.norm(x, dim=-1).mean()
                self.residual_ratio = (res_norm / (first_layer_norm + 1e-8)).item()
                self.first_layer_norm = first_layer_norm.item()
                self.residual_norm = res_norm.item()

        if self.use_skip_connection:
            # do the skip connection by adding the residual to the first layer output
            output = x + residual
        else:
            output = residual

        return output * self.output_scale


def _is_standard_normal(distribution: Distribution, n_dim: int) -> bool:
    """Whether ``distribution`` is the default: standard normal over ``n_dim``."""
    if not isinstance(distribution, MultivariateNormal):
        return False
    return bool(
        distribution.mean.shape == (n_dim,)
        and torch.equal(distribution.mean, torch.zeros(n_dim))
        and torch.equal(distribution.covariance_matrix, torch.eye(n_dim))
    )


class NNParticleBeamGenerator(BeamGenerator):
    def __init__(
        self,
        n_particles: int,
        energy: float,
        base_dist: Distribution = None,
        transformer: Transform | dict = None,
        n_dim: int = 6,
    ):
        """Samples a beam by pushing standard-normal samples through ``transformer``.

        ``transformer`` may be a ``Transform`` or a
        ``{"cls": ..., "config": ...}`` dict (as ``get_config`` records it);
        it defaults to ``NNTransform(2, 20, phase_space_dim=n_dim)``. Set its
        ``output_scale`` on the transform itself.
        """
        super(NNParticleBeamGenerator, self).__init__()
        # Retained so get_config() can reconstruct an equivalent generator.
        self.n_particles = n_particles
        self.n_dim = n_dim

        self.base_dist = base_dist or MultivariateNormal(
            torch.zeros(n_dim), torch.eye(n_dim)
        )
        if isinstance(transformer, dict):
            transformer = build_transform(transformer)
        self.transformer = transformer or NNTransform(2, 20, phase_space_dim=n_dim)
        self.register_buffer("beam_energy", torch.tensor(energy))
        self.register_buffer("particle_charges", torch.tensor(1.0))
        self.register_buffer("survival_probabilities", torch.ones(n_particles))

        self.set_base_particles(n_particles)

    @property
    def energy(self) -> Tensor:
        return self.beam_energy

    def get_config(self) -> dict:
        """Reconstruction kwargs: see ``BeamGenerator.get_config``.

        The transformer is recorded as ``{"cls", "config"}``, so a custom one is
        rebuilt with the right architecture and its weights load back. Propagates
        ``NotImplementedError`` from a transform that cannot describe itself.

        ``base_dist`` is not recorded: the samples drawn from it are restored as the
        ``base_particles`` buffer, so only a later ``set_base_particles`` call would
        need it. A custom one raises rather than being silently replaced.
        """
        if not _is_standard_normal(self.base_dist, self.n_dim):
            raise NotImplementedError(
                f"{type(self).__name__} was built with a custom base_dist, which a "
                "config cannot describe. Rebuild the generator explicitly and "
                "restore weights via load_state_dict."
            )
        return {
            "n_particles": self.n_particles,
            "energy": float(self.beam_energy),
            "n_dim": self.n_dim,
            "transformer": {
                "cls": to_import_path(type(self.transformer)),
                "config": self.transformer.get_config(),
            },
        }

    def set_base_particles(self, n_particles: int):
        self.n_particles = n_particles
        self.register_buffer(
            "base_particles", self.base_dist.sample(Size([n_particles]))
        )
        self.register_buffer("survival_probabilities", torch.ones(n_particles))

    def forward(self) -> ParticleBeam:
        transformed_beam = self.transformer(self.base_particles)

        # create near zero coordinates into which we deposit the transformed beam
        # Note: these need to be near zero to maintain finite emittances
        coords = torch.randn(len(transformed_beam), 6).to(transformed_beam) * 1e-7
        coords[:, : transformed_beam.shape[1]] = transformed_beam

        coords = torch.cat(
            (coords, torch.ones_like(coords[:, 0].unsqueeze(dim=-1))), dim=-1
        )

        return ParticleBeam(
            particles=coords,
            energy=self.beam_energy,
            particle_charges=self.particle_charges,
            survival_probabilities=self.survival_probabilities,
        )


class GenModel(torch.nn.Module, ABC):
    """Abstract base class for generative models.

    Subclasses implement the method `_sample` to generate samples {z_i} ~ p(z)
    for "normalized" coordinate vector z. Subclasses may also implement `_log_prob`
    to evaluate the logarithm of the probability density p(z). The actual coordinates
    generated by the `sample` method are obtained by a linear transformation x = Lz,
    where L is defined by the Cholesky decomposition of a covariance matrix S = LL^T.
    The probability densities in the two spaces are related by p(x) = p(z) / |det(L)|.

    The covariance matrix S is chosen by the user and defaults to the identity matrix.
    If the normalized distribution p(z) has identity covariance matrix (<zz^T = I),
    then the transformed distribution p(z) will have covariance matrix <xx^T> = S.
    Thus, the covariance matrix can be chosen to avoid learning the scale and linear
    correlations between variables if these are known beforehand.
    """

    def __init__(self, ndim: int, cov_matrix: torch.Tensor = None) -> None:
        super().__init__()

        self.ndim = ndim

        cov_matrix = torch.clone(cov_matrix)
        if cov_matrix is None:
            cov_matrix = torch.eye(self.ndim)
        self.register_buffer("cov_matrix", cov_matrix)

        unnorm_matrix = torch.linalg.cholesky(cov_matrix)
        unnorm_matrix_log_det = torch.log(torch.abs(torch.linalg.det(unnorm_matrix)))
        norm_matrix = torch.linalg.inv(unnorm_matrix)

        self.register_buffer("unnorm_matrix", unnorm_matrix)
        self.register_buffer("unnorm_matrix_log_det", unnorm_matrix_log_det)
        self.register_buffer("norm_matrix", norm_matrix)

    @abstractmethod
    def _sample(self, n: int) -> torch.Tensor:
        """Generate samples {z_i} in the normalized space."""
        pass

    @abstractmethod
    def _log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate log probabilities {log(p(z_i))} in the normalized space."""
        pass

    @abstractmethod
    def _sample_and_log_prob(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate samples {z_i} and log probabilities {log(p(z_i))} in the normalized space."""
        pass

    def sample(self, n: int) -> torch.Tensor:
        """Generate samples {x_i}."""
        z = self._sample(n)
        x = torch.matmul(z, self.unnorm_matrix.T)
        return x

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate log probabilities {log(p(x_i))}."""
        z = torch.matmul(x, self.norm_matrix.T)
        log_prob = self._log_prob(z)
        log_prob = log_prob - self.unnorm_matrix_log_det
        return log_prob

    def sample_and_log_prob(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate samples {x_i} and log probabilities {log(p(x_i))}."""
        z, log_prob = self._sample_and_log_prob(n)
        x = torch.matmul(z, self.unnorm_matrix.T)
        log_prob = log_prob - self.unnorm_matrix_log_det
        return (x, log_prob)


class NSF(GenModel):
    """Implements a normalizing flow using rational-quadratic splines.

    This class uses the Zuko library: https://github.com/probabilists/zuko/blob/master/zuko/flows/autoregressive.py
    """

    def __init__(
        self,
        transforms: int = 3,
        hidden_layers: int = 3,
        hidden_units: int = 64,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        import zuko

        self._flow = zuko.flows.NSF(
            features=self.ndim,
            transforms=transforms,
            hidden_features=(hidden_layers * [hidden_units]),
        )
        # Reverse for faster sampling
        self._flow = zuko.flows.Flow(self._flow.transform.inv, self._flow.base)

    def _sample(self, n: int) -> torch.Tensor:
        return self._flow().rsample((n,))

    def _log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return self._flow().log_prob(z)

    def _sample_and_log_prob(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._flow().rsample_and_log_prob((n,))

    def sample_base(self, n: int) -> torch.Tensor:
        return self._flow.base().sample((n,))


class EntropyBeamGenerator(BeamGenerator):
    """Generates beam and entropy in forward pass."""

    def __init__(
        self,
        gen_model: GenModel,
        prior: Any,
        n_particles: int,
        energy: float,
        mass: float = 0.511e06,
        particle_charges: float = 1.0,
    ) -> None:
        """Constructor.

        gen_model: Generative model
        prior: Prior distribution over the phase space coordiantes. Must implement
               `prior.log_prob(x: torch.Tensor) -> torch.Tensor`, where `x` is
               a batch of particle coordinates.
        n_particles: Number of macro-particles in the beam
        energy: Reference particle energy [eV].
        mass: Reference particle mass [eV/c^2]. Defaults to electron mass.
        particle_charges: Macro-particle charges [C].
        """
        super(EntropyBeamGenerator, self).__init__()

        self.n_dim = 6
        self.n_particles = n_particles

        self.gen_model = gen_model
        self.prior = prior

        self.register_buffer("energy", torch.tensor(energy))
        self.register_buffer("mass", torch.tensor(mass))
        self.register_buffer("particle_charges", torch.tensor(particle_charges))

    def set_base_particles(self, n_particles: int) -> None:
        self.n_particles = n_particles

    def forward(self) -> tuple[ParticleBeam, torch.Tensor]:
        x, log_p = self.gen_model.sample_and_log_prob(self.n_particles)

        log_q = 0.0
        if self.prior is not None:
            log_q = self.prior.log_prob(x)

        entropy = -torch.mean(log_p - log_q)

        coords = torch.randn(len(x), 6).to(x) * 1e-7
        coords[:, : x.shape[1]] = x
        coords = torch.cat(
            (coords, torch.ones_like(coords[:, 0].unsqueeze(dim=-1))), dim=-1
        )

        beam = ParticleBeam(
            particles=coords, energy=self.energy, particle_charges=self.particle_charges
        )
        return (beam, entropy)


class Prior(torch.nn.Module, ABC):
    @abstractmethod
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def sample(self, n: int) -> torch.Tensor:
        pass


class GaussianPrior(Prior):
    def __init__(self, loc: torch.Tensor, cov: torch.Tensor) -> None:
        super().__init__()

        self.ndim = len(loc)

        self.register_buffer("loc", loc)
        self.register_buffer("cov", cov)
        self.register_buffer("cov_inv", torch.linalg.inv(cov))
        self.register_buffer("log_cov_det", torch.log(torch.linalg.det(cov)))
        self.register_buffer("L", torch.linalg.cholesky(cov))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        _x = x - self.loc
        _log_prob = 0.0
        _log_prob -= 0.5 * torch.sum(_x * torch.matmul(_x, self.cov_inv.T), axis=1)
        _log_prob -= 0.5 * (self.ndim * math.log(2.0 * math.pi) + self.log_cov_det)
        return _log_prob

    def sample(self, n: int) -> torch.Tensor:
        x = torch.randn((n, self.ndim))
        x = torch.matmul(x, self.L.T)
        return x
