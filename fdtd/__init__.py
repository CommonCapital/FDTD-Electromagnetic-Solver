"""fdtd: a 2D TMz finite-difference time-domain solver with CPML and a C++ core.

Main entry point: :class:`fdtd.solver.Simulation`.
"""

from .constants import C0, EPS0, ETA0, MU0
from .cpml import CPMLParams
from .solver import HAVE_CPP, Simulation, courant_dt
from .sources import ContinuousWave, GaussianPulse

__version__ = "1.0.0"
__all__ = [
    "C0",
    "EPS0",
    "ETA0",
    "MU0",
    "CPMLParams",
    "ContinuousWave",
    "GaussianPulse",
    "HAVE_CPP",
    "Simulation",
    "courant_dt",
    "__version__",
]
