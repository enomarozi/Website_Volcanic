"""Native numerical kernels for particle RK4."""

import numpy as np
from numba import njit


@njit(
    cache=True,
    fastmath=False,
    parallel=False,
    nogil=True,
    boundscheck=True,
    error_model="python"
)
def particle_derivative(
    wind_u,
    wind_v,
    wind_w,
    cos_lat,
    settling_velocity,
    turbulence_velocity
):
    u = wind_u + turbulence_velocity[0]
    v = wind_v + turbulence_velocity[1]

    return np.array([
        v / 111320.0,
        u / (111320.0 * cos_lat),
        wind_w + turbulence_velocity[2] - settling_velocity
    ], dtype=np.float64)


@njit(
    cache=True,
    fastmath=False,
    parallel=False,
    nogil=True,
    boundscheck=True,
    error_model="python"
)
def rk4_intermediate(
    pos,
    factor,
    k
):
    return pos + factor * k


@njit(
    cache=True,
    fastmath=False,
    parallel=False,
    nogil=True,
    boundscheck=True,
    error_model="python"
)
def rk4_final(
    pos,
    dt,
    k1,
    k2,
    k3,
    k4
):
    return pos+(dt/6.0)*(k1+2*k2+2*k3+k4)

