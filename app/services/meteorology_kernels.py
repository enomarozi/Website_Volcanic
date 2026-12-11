"""Native numerical kernels for meteorology."""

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
def grid_bounds(axis, target):

    if axis[0] > axis[-1]:
        ordered = axis[::-1]
        reversed_axis = True
    else:
        ordered = axis
        reversed_axis = False

    if not ordered[0] <= target <= ordered[-1]:
        raise ValueError(
            "Particle position is outside GFS domain."
        )

    index = max(
        0,
        min(
            int(np.searchsorted(ordered, target, side="left")) - 1,
            len(ordered) - 2
        )
    )

    fraction = (
        (target - ordered[index])
        / (ordered[index + 1] - ordered[index])
    )

    if reversed_axis:
        lower = len(axis) - 1 - index
        upper = len(axis) - 2 - index
    else:
        lower = index
        upper = index + 1

    return lower, upper, float(fraction)


@njit(
    cache=True,
    fastmath=False,
    parallel=False,
    nogil=True,
    boundscheck=True,
    error_model="python"
)
def bilinear_values(
    values, time_index, i0, i1, fy, j0, j1, fx
):
    q00 = values[time_index, :, i0, j0]
    q01 = values[time_index, :, i0, j1]
    q10 = values[time_index, :, i1, j0]
    q11 = values[time_index, :, i1, j1]

    return (
        (1 - fy) * (1 - fx) * q00
        + (1 - fy) * fx * q01
        + fy * (1 - fx) * q10
        + fy * fx * q11
    )

