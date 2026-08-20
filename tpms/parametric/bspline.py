"""Minimal clamped B-spline machinery for patch fitting.

Pure numpy implementation of Cox-de Boor basis evaluation and global
interpolation setup (The NURBS Book algorithms A2.1/A2.2). Only what the
patch-fitting pipeline needs: clamped knot vectors, collocation matrices,
and tensor-product evaluation.
"""

import numpy as np


def find_span(knots, degree, n_ctrl, t):
    """Index of the knot span containing parameter t."""
    if t >= knots[n_ctrl]:
        return n_ctrl - 1
    if t <= knots[degree]:
        return degree
    return int(np.searchsorted(knots, t, side="right") - 1)


def basis_funs(knots, degree, span, t):
    """The degree+1 nonzero basis functions at t (NURBS Book A2.2)."""
    left = np.empty(degree + 1)
    right = np.empty(degree + 1)
    N = np.empty(degree + 1)
    N[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            temp = N[r] / (right[r + 1] + left[j - r])
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


def basis_matrix(knots, degree, params):
    """Collocation matrix B[a, i] = N_i(params[a]).

    Shape (len(params), n_ctrl) where n_ctrl = len(knots) - degree - 1.
    """
    knots = np.asarray(knots, dtype=float)
    n_ctrl = len(knots) - degree - 1
    B = np.zeros((len(params), n_ctrl))
    for a, t in enumerate(params):
        span = find_span(knots, degree, n_ctrl, t)
        B[a, span - degree:span + 1] = basis_funs(knots, degree, span, t)
    return B


def interpolation_setup(m, degree=3):
    """Uniform parameters and averaged clamped knots for m-point interpolation.

    Returns (params, knots). The knot vector is symmetric under t -> 1 - t,
    which makes reversed-curve control points exactly the reversed control
    points of the forward fit — required for shared patch boundaries.
    """
    if m < degree + 1:
        raise ValueError(f"Need at least {degree + 1} samples, got {m}")
    params = np.linspace(0.0, 1.0, m)
    knots = np.empty(m + degree + 1)
    knots[:degree + 1] = 0.0
    knots[-(degree + 1):] = 1.0
    for j in range(1, m - degree):
        knots[degree + j] = np.mean(params[j:j + degree])
    return params, knots


def evaluate_curve(ctrl, knots, degree, params):
    """Evaluate a B-spline curve at params. ctrl: (n, 3) -> (len(params), 3)."""
    B = basis_matrix(knots, degree, params)
    return B @ np.asarray(ctrl)


def evaluate_patch(ctrl, knots_u, knots_v, degree, us, vs):
    """Evaluate a tensor-product patch on the grid us x vs.

    ctrl: (nu, nv, 3); S(u, v) = sum_ij Ni(u) Nj(v) ctrl[i, j].
    Returns points of shape (len(us), len(vs), 3).
    """
    Bu = basis_matrix(knots_u, degree, us)
    Bv = basis_matrix(knots_v, degree, vs)
    return np.einsum("ai,bj,ijc->abc", Bu, Bv, np.asarray(ctrl))
