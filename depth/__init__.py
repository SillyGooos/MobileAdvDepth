"""Metric depth inference and calibration against aligned reference frames.

The NumPy calibration helpers can run without the optional PyTorch backend.
Arbitrary decisions must go through the `develop` branch first — no ad-hoc
changes directly to `main`/master without a development PR.
"""

from .depth_model_calibrator import estimate_odom_noise, estimate_range_noise, summarize_depth_errors

__all__ = ["DepthModel", "estimate_odom_noise", "estimate_range_noise", "summarize_depth_errors"]


def __getattr__(name: str):
    """Load the optional inference wrapper when its public name is requested."""
    if name == "DepthModel":
        from .depth_anything_v2_loader import DepthModel

        return DepthModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
