"""Plotting for GPSRLUME, driven by plain dicts and beams.

Two independent halves, both re-exported here:
``gpsr.lume.plotting.images`` for screen images, and
``gpsr.lume.plotting.distributions`` for phase-space corner plots.
"""

from gpsr.lume.plotting.distributions import (
    PRETTY_DIMENSION_LABELS,
    SCALED_DIMENSIONS,
    SPATIAL_DIMENSIONS,
    Dimension,
    plot_1d_distribution,
    plot_2d_distribution,
    plot_beam_distribution,
    plot_ensemble_distribution,
)
from gpsr.lume.plotting.images import (
    plot_ensemble_images,
    plot_images,
    plot_multi_source_ensemble_images,
    plot_multi_source_images,
)

__all__ = [
    "PRETTY_DIMENSION_LABELS",
    "SCALED_DIMENSIONS",
    "SPATIAL_DIMENSIONS",
    # phase-space dimension metadata
    "Dimension",
    # phase-space distributions
    "plot_1d_distribution",
    "plot_2d_distribution",
    "plot_beam_distribution",
    "plot_ensemble_distribution",
    "plot_ensemble_images",
    # screen images
    "plot_images",
    "plot_multi_source_ensemble_images",
    "plot_multi_source_images",
]
