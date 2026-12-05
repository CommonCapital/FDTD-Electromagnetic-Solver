"""Time-domain source waveforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianPulse:
    """Gaussian-modulated sinusoid ``sin(2 pi f0 (t - t0)) exp(-((t - t0)/tau)^2)``.

    Parameters
    ----------
    f0 : float
        Centre frequency [Hz].
    fwidth : float
        Frequency half-width at which the amplitude spectrum drops to ``1/e``
        of its peak [Hz].  ``tau = 1 / (pi * fwidth)``.
    delay : float
        ``t0`` in units of ``tau`` (default 5, so the turn-on transient is
        ``exp(-25) ~ 1e-11``).
    amplitude : float
        Peak amplitude [A/m^2 for a current density source].
    """

    f0: float
    fwidth: float
    delay: float = 5.0
    amplitude: float = 1.0

    @property
    def tau(self) -> float:
        return 1.0 / (np.pi * self.fwidth)

    @property
    def t0(self) -> float:
        return self.delay * self.tau

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        s = np.asarray(t) - self.t0
        return self.amplitude * np.sin(2 * np.pi * self.f0 * s) * np.exp(-((s / self.tau) ** 2))

    def spectrum_magnitude(self, f: np.ndarray) -> np.ndarray:
        """Analytic ``|S(f)|`` (positive-frequency lobe), up to a constant."""
        return np.exp(-((np.pi * self.tau * (np.asarray(f) - self.f0)) ** 2))

    def duration(self) -> float:
        """Time after which the pulse is negligible (``t0 + 5 tau``)."""
        return self.t0 + 5 * self.tau

    def band(self, level: float = 1e-2) -> tuple[float, float]:
        """Frequency range where the amplitude spectrum exceeds ``level`` x peak."""
        half = np.sqrt(-np.log(level)) / (np.pi * self.tau)
        return self.f0 - half, self.f0 + half


@dataclass(frozen=True)
class ContinuousWave:
    """Sinusoid ``sin(2 pi f0 t)`` ramped on with a smooth ``ramp`` (in periods)."""

    f0: float
    ramp_periods: float = 5.0
    amplitude: float = 1.0

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        t = np.asarray(t)
        T = self.ramp_periods / self.f0
        env = np.where(t < T, 0.5 * (1 - np.cos(np.pi * np.clip(t, 0, None) / T)), 1.0)
        return self.amplitude * env * np.sin(2 * np.pi * self.f0 * t)
