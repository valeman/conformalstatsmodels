"""NumPy statistical models and conformal prediction."""
from . import api, formula as _formulapkg
from .api import *  # noqa: F403

formula = _formulapkg
__version__ = "0.2.0"
__all__ = ["api", *api.__all__]
