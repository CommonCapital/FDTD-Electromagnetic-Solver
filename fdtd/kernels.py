"""NumPy reference kernels for the 2D TMz Yee update (Ez, Hx, Hy).

Index convention: arrays are indexed ``[i, j]`` = ``(x, y)``.

=========  ==========================  ========================
Field      position                    shape
=========  ==========================  ========================
``Ez``     ``(i dx, j dy)``            ``(nx, ny)``
``Hx``     ``(i dx, (j + 1/2) dy)``    ``(nx, ny - 1)`` or ``(nx, ny)`` if periodic in y
``Hy``     ``((i + 1/2) dx, j dy)``    ``(nx - 1, ny)``
=========  ==========================  ========================

H lives at half time steps.  The update equations (with CPML stretching):

    Hx -= Db_x * ( dEz/dy / kappa_hy + psi_hx_y )
    Hy += Db_y * ( dEz/dx / kappa_hx + psi_hy_x )
    Ez  = Ca Ez + Cb * ( dHy/dx / kappa_ex + psi_ez_x - dHx/dy / kappa_ey - psi_ez_y )

Ez on non-periodic outer edges is never updated (PEC: tangential E = 0).
The C++ backend (``fdtd._core``) implements exactly the same arithmetic.
"""

from __future__ import annotations

import numpy as np


def update_h(
    Ez,
    Hx,
    Hy,
    Da_x,
    Db_x,
    Da_y,
    Db_y,
    psi_hx_y,
    psi_hy_x,
    b_hy,
    c_hy,
    k_hy,
    b_hx,
    c_hx,
    k_hx,
    inv_dx: float,
    inv_dy: float,
    periodic_y: bool,
) -> None:
    """Advance Hx, Hy by one step in place (arrays as documented above)."""
    # ---- Hx: needs dEz/dy at (i, j + 1/2)
    if periodic_y:
        dEy = (np.roll(Ez, -1, axis=1) - Ez) * inv_dy
    else:
        dEy = (Ez[:, 1:] - Ez[:, :-1]) * inv_dy
    psi_hx_y *= b_hy[None, :]
    psi_hx_y += c_hy[None, :] * dEy
    Hx *= Da_x
    Hx -= Db_x * (dEy / k_hy[None, :] + psi_hx_y)
    # ---- Hy: needs dEz/dx at (i + 1/2, j)
    dEx = (Ez[1:, :] - Ez[:-1, :]) * inv_dx
    psi_hy_x *= b_hx[:, None]
    psi_hy_x += c_hx[:, None] * dEx
    Hy *= Da_y
    Hy += Db_y * (dEx / k_hx[:, None] + psi_hy_x)


def update_e(
    Ez,
    Hx,
    Hy,
    Ca,
    Cb,
    psi_ez_x,
    psi_ez_y,
    b_ex,
    c_ex,
    k_ex,
    b_ey,
    c_ey,
    k_ey,
    inv_dx: float,
    inv_dy: float,
    periodic_y: bool,
) -> None:
    """Advance Ez by one step in place (interior nodes only; edges stay PEC)."""
    if periodic_y:
        jy = slice(None)
        dHy = (Hx - np.roll(Hx, 1, axis=1))[1:-1, :] * inv_dy
    else:
        jy = slice(1, -1)
        dHy = (Hx[1:-1, 1:] - Hx[1:-1, :-1]) * inv_dy
    dHx = (Hy[1:, jy] - Hy[:-1, jy]) * inv_dx
    sub = (slice(1, -1), jy)
    px = psi_ez_x[sub]
    px *= b_ex[1:-1, None]
    px += c_ex[1:-1, None] * dHx
    py = psi_ez_y[sub]
    py *= b_ey[None, jy]
    py += c_ey[None, jy] * dHy
    curl = dHx / k_ex[1:-1, None] + px - dHy / k_ey[None, jy] - py
    E = Ez[sub]
    E *= Ca[sub]
    E += Cb[sub] * curl
