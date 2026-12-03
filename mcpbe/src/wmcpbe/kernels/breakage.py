"""WMCPBE-owned numerical kernels, extracted from pbe_core.func.jit_kernel_break.

Original author: px2030 (PSD_opt). SPDX-License-Identifier: GPL-3.0-only
The initial extraction preserves formulas, evaluation order and Numba options.
Numerical corrections and optimizations are validated in separate changes.
"""

import math
import numpy as np
from numba import njit


@njit
def beta_func(x, y):
    return math.gamma(x) * math.gamma(y) / math.gamma(x + y)

@njit
def breakage_func_1d(x,y,v,q,BREAKFVAL):
    # number of daughters
    # p = 0.0
    # Conservation of Hypervolume, random breakage into four fragments --> See Leong2023 (10)
    # only for validation with analytical results
    # fragments = 4
    if BREAKFVAL == 1:
        theta = 4.0
        # p = 4.0
    # Conservation of First-Order Moments, random breakage into two fragments --> See Leong2023 (10)
    # only for validation with analytical results
    elif BREAKFVAL == 2:
        theta = 2.0
        # p = 2.0
    ## product function of power law. --> See Diemer_Olson (2002)
    elif BREAKFVAL == 3:     
        euler_beta = beta_func(q,q*(v-1))
        z = x/y
        theta = v * z**(q-1) * (1-z)**(q*(v-1)-1) / euler_beta
        # p = v
    ## simple function of power law. --> See Diemer_Olson (2002)
    elif BREAKFVAL == 4:
        z = x/y
        theta = (v+1) * z ** (v-1)
        # p = (v+1) / v
    ## Parabolic --> See Diemer_Olson (2002)
    elif BREAKFVAL == 5:
        z = x/y
        theta = (v+2)*(v+1)*z**(v-1)*(1-z)
        # p = (v+2) / v
    return theta / y

@njit
def breakage_func_2d(x3,x1,y1,y3,v,q,BREAKFVAL):
    if BREAKFVAL == 1:
        theta = 4.0 
        # p = 4.0
    elif BREAKFVAL == 2:
        theta = 2.0 
        # p = 2.0
    elif BREAKFVAL == 3:  
        # euler_beta = beta_func(q,q*(v-1))
        # z = (x1+x3)/(y1+y3)
        # theta = v * z**(q-1) * (1-z)**(q*(v-1)-1) / euler_beta
        # b = theta / (y1+y3)
        raise Exception("Product function of power law not implemented for 2d!")
    elif BREAKFVAL == 4:
        z = x1*x3 / (y1*y3)
        theta = v * (v+1) * z ** (v-1) / (y1*y3)
        # p = (v+1) / v
    elif BREAKFVAL == 5:
        z = x1*x3 / (y1*y3)
        theta = (v+2)*(v+1)*z**(v-1)*(1-z)*v/2 
        # p = (2v+1)*(v+2)/(2*v*(v+1))
        # p should <2 => v should < 1.28!
    return theta / (y1*y3)

def calc_B_R_1d(solver):
    return calc_B_R_1d_jit(
        np.ascontiguousarray(solver.V,  dtype=np.float64),
        np.ascontiguousarray(solver.B_R,  dtype=np.float64),
        float(solver.pl_P1),
        float(solver.pl_P2),
        float(solver.G),
        int(solver.BREAKRVAL),
    )

@njit
def calc_B_R_1d_jit(V, B_R, pl_P1, pl_P2, G, BREAKRVAL):
    num_particles = len(B_R)
    if V[0] == 0:
        for i in range(1, num_particles):
            B_R[i] = calc_break_rate_1d(V, pl_P1, pl_P2, G, BREAKRVAL, i)
    else:
        for i in range(num_particles):
            B_R[i] = calc_break_rate_1d(V, pl_P1, pl_P2, G, BREAKRVAL, i)
    return B_R

@njit
def calc_break_rate_1d(V, pl_P1, pl_P2, G, BREAKRVAL, i):
    if BREAKRVAL == 1:
        # Size independent breakage rate --> See Leong2023 (10)
        # only for validation with analytical results
        B_R = pl_P1
    elif BREAKRVAL == 2:
        # Size dependent breakage rate --> See Leong2023 (10)
        # only for validation with analytical results
        B_R = pl_P1 * V[i]
    elif BREAKRVAL == 3:
        # Power Law Pandy and Spielmann --> See Jeldres2018 (28)
        B_R = pl_P1 * G * V[i] ** pl_P2
    elif BREAKRVAL == 4:
        # Hypothetical formula considering volume fraction
        B_R = pl_P1 * G * V[i] ** pl_P2
    return B_R

def calc_B_R_2d_flat(solver):
    return calc_B_R_2d_flat_jit(
        np.ascontiguousarray(solver.V,  dtype=np.float64),
        np.ascontiguousarray(solver.B_R,  dtype=np.float64),
        np.ascontiguousarray(solver.state.V_flat[0,:],  dtype=np.float64),
        np.ascontiguousarray(solver.state.V_flat[1,:],  dtype=np.float64),
        float(solver.G),
        float(solver.pl_P1),
        float(solver.pl_P2),
        float(solver.pl_P3),
        float(solver.pl_P4),
        int(solver.BREAKRVAL),
        int(solver.BREAKFVAL),
        )

@njit
def calc_B_R_2d_flat_jit(V, B_R, V1, V3, G, pl_P1, pl_P2, pl_P3, pl_P4, BREAKRVAL, BREAKFVAL):
    ## Normally B_R here should be a flat one-dimensional array, for example in MC-PBE
    ## And there is a one-to-one correspondence between V1, 
    # B_R = np.zeros_like(V)
    num_particles = len(B_R)
    for i in range(num_particles):
        if V1[i] == 0:
            if BREAKRVAL == 3:
                B_R[i] = calc_break_rate_1d(V, pl_P1, pl_P2, G, BREAKRVAL, i)
            else:
                B_R[i] = calc_break_rate_1d(V, pl_P3, pl_P4, G, BREAKRVAL, i)
        elif V3[i] == 0:
            B_R[i] = calc_break_rate_1d(V, pl_P1, pl_P2, G, BREAKRVAL, i)
        else:
            B_R[i] = calc_break_rate_2d_flat(V, V1, V3, G, 
                            pl_P1, pl_P2, pl_P3, pl_P4, BREAKRVAL, BREAKFVAL, i)

    return B_R

@njit
def calc_break_rate_2d_flat(V, V1, V3, G, 
                pl_P1, pl_P2, pl_P3, pl_P4, BREAKRVAL, BREAKFVAL, i):
    if BREAKRVAL == 1:
        B_R = (pl_P1 + pl_P3) / 2.0
    elif BREAKRVAL == 2:
        if BREAKFVAL == 1:
            B_R = (pl_P1 + pl_P3) / 2.0 * V1[i]*V3[i]
        else:
            B_R = (pl_P1 + pl_P3) / 2.0 * (V1[i] + V3[i])
    elif BREAKRVAL == 3:
        B_R = pl_P1 * G * (V[i]) ** pl_P2
    elif BREAKRVAL == 4:
        B_R =  pl_P1 * G * (V1[i])**pl_P2 + pl_P3 * G * (V3[i])**pl_P4
    return B_R
