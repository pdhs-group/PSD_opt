"""WMCPBE-owned numerical kernels, extracted from pbe_core.func.jit_kernel_agg.

Original author: px2030 (PSD_opt). SPDX-License-Identifier: GPL-3.0-only
The initial extraction preserves formulas, evaluation order and Numba options.
Numerical corrections and optimizations are validated in separate changes.
"""

import math
import numpy as np
from numba import njit


@njit
def calc_beta(COLEVAL, CORR_BETA, G, R, idx1, idx2):
    """
    Calculate beta based on collision model with flexible support for 1D or 2D R arrays.
    
    Parameters
    ----------
    COLEVAL : int
        Collision model evaluation type.
    CORR_BETA : float
        Correction factor for beta.
    G : float
        Shear rate or related parameter.
    R : array
        Particle radius/size array. Can be 1D or 2D.
    idx1 : int
        Index of the first colliding particle.
    idx2 : int
        Index of the second colliding particle.
    
    Returns
    -------
    beta : float
        Collision frequency.
    """
    # Handle 1D case for Monte Carlo: R[idx] directly corresponds to size
    if R.ndim == 1:
        r1, r2 = R[idx1], R[idx2]
    # Handle 2D case for traditional methods: R[a, b] represents grid-based sizes
    elif R.ndim == 2:
        r1, r2 = R[idx1[0], idx1[1]], R[idx2[0], idx2[1]]
    else:
        raise ValueError("R array must be 1D or 2D.")
    if r1 <= 0 or r2 <= 0:
        return 0.0
    # Collision frequency calculation based on COLEVAL
    if COLEVAL == 1:
        beta = CORR_BETA * G * (r1 + r2) ** 3
        ## in opt_study used
        # beta = 2.3 * CORR_BETA * G * (r1 + r2) ** 3
    elif COLEVAL == 2:
        beta = CORR_BETA * 2 * 1.38e-23 * 293 * (r1 + r2) ** 2 / (3e-3 * (r1 * r2))
    elif COLEVAL == 3:
        beta = CORR_BETA
    elif COLEVAL == 4:
        beta = CORR_BETA * 4 * math.pi * (r1 ** 3 + r2 ** 3) / 3
    else:
        beta = 0.0  # Default case if COLEVAL is invalid.
    return beta
