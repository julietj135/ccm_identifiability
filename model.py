#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADNI model with analytical amyloid and numerical tau and neurodegeneration.

Created on Wed Dec 18 14:38:17 2024
@author: julietjiang
Edited/reorganized by ChatGPT
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# True for scaled MCMC coordinates, False for unscaled fitted parameters.
scale = True


def _capacity(value):
    return 10 * value if scale else value


def _initial_amyloid(value):
    return math.exp(33.4 * value - 35) if scale else value


def amyloid(t, para_A):
    """Exact A(t) for a scalar solver time or an array of ages."""
    K = _capacity(para_A[0])
    rate = para_A[1]
    A0 = _initial_amyloid(para_A[2])
    if K == 0:
        return A0 / (1 + rate * A0 * t)
    if A0 == 0:
        return np.zeros_like(t, dtype=float)

    # Equivalent to K / (1 + (K/A0 - 1)*exp(-rate*K*t)).
    z = -rate * K * t
    return K * A0 / (K * np.exp(z) - A0 * np.expm1(z))


def Right_hand_side_A(t, u, x):
    # Retained for callers that use the derivative directly.
    return x[1] * u[0] * (_capacity(x[0]) - u[0])


def Right_hand_side_T(t, u, x, para_A):
    # State: [T]
    ABETA = amyloid(t, para_A)
    PTAU = u[0]
    dT = x[1] * ABETA + x[2] * PTAU * (_capacity(x[0]) - PTAU)
    return np.array([dT])


def Right_hand_side_N(t, u, x, para_AT):
    # State: [T, N]. para_AT contains the fitted A parameters followed by T.
    ABETA = amyloid(t, para_AT[:3])
    PTAU, N = u
    dT = para_AT[4] * ABETA + para_AT[5] * PTAU * (_capacity(para_AT[3]) - PTAU)
    dN = x[1] * PTAU + x[2] * N * (_capacity(x[0]) - N)
    return np.array([dT, dN])


def _solve(rhs, initial, x, upstream):
    t = np.arange(101, dtype=float)
    # For initial optimization
    # results = solve_ivp(rhs, (0, 100), initial, t_eval=t, args=(x, upstream), method="DOP853", rtol=1e-8, atol=1e-18)
    # For re-optimization with constraint, for the subjects that returned None
    results = solve_ivp(rhs, (0, 100), initial, t_eval=t, args=(x, upstream), method="DOP853", rtol=1e-8, atol=1e-18, max_step=1.0)
    if not results.success or not np.isfinite(results.y).all():
        raise RuntimeError(results.message)
    # The last state is T for the tau fit and N for the neurodegeneration fit.
    return t, results.y[-1]

# Numerical solver
# def para_est_obj_A(x, ABETA_data, AGE_dataA, abeta_lambda):
#     TimeA = AGE_dataA
#     initial = [_initial_amyloid(x[2])]
#     t_span = (0,100)
#     t = np.arange(0.0, 101, 1)

#     sigma = 0.004144736842105263

#     try:
#         results = solve_ivp(Right_hand_side_A, t_span, initial, t_eval = t, args=(x,), rtol = 1e-5)
#         TimeA = np.floor(TimeA).astype(int)
#         res = []
#         for i in range(len(TimeA)):
#             res.append(results.y[0][TimeA[i]])
#         ret = sum(np.square(res-ABETA_data)/sigma)+abeta_lambda*(results.y[0][-1]-1)**2
#     except:
#         ret = -1
#     return ret

# Analytic solver
def para_est_obj_A(x, ABETA_data, AGE_dataA, abeta_lambda):
    sigma = 0.043657894736842104
    TimeA = np.floor(AGE_dataA).astype(int)
    res = amyloid(TimeA, x)
    return np.sum(np.square((res - ABETA_data)/sigma)) + abeta_lambda * (amyloid(100., x) - 1)**2


def para_est_obj_T(x, para_A, PTAU_data, AGE_dataP, tau_lambda):
    sigma = 0.03963904840032812
    try:
        _, T = _solve(Right_hand_side_T, [0.0], x, para_A)
    except (RuntimeError, ValueError, FloatingPointError, OverflowError):
        return -1
    TimeP = np.floor(AGE_dataP).astype(int)
    return np.sum(np.square((T[TimeP] - PTAU_data)/sigma)) + tau_lambda * (T[-1] - 1)**2


def para_est_obj_N(x, para_AT, N_data, AGE_dataN, neuro_lambda):
    sigma = 0.06185992047235547
    try:
        _, N = _solve(Right_hand_side_N, [0.0, 0.0], x, para_AT)
    except (RuntimeError, ValueError, FloatingPointError, OverflowError):
        return -1
    TimeN = np.floor(AGE_dataN).astype(int)
    return np.sum(np.square((N[TimeN] - N_data)/sigma)) + neuro_lambda * (N[-1] - 1)**2

# Analytic solver
def plot_para_est_obj_A(x, ABETA_data, AGE_dataA, ct=None):
    t = np.arange(101, dtype=float)
    return t, amyloid(t, x)

# Numerical solver, plotting
# def plot_para_est_obj_A(x, ABETA_data, AGE_dataA):
#     TimeA = AGE_dataA
#     initial = [_initial_amyloid(x[2])]
#     t_span = (0,100)
#     t = np.arange(0.0, 101, 1)
#     results = solve_ivp(Right_hand_side_A, t_span, initial, t_eval = t, args=(x,), rtol = 1e-5)
#     TimeA = np.floor(TimeA).astype(int)
#     return [t, results.y[0]]


def plot_para_est_obj_T(x, para_A, PTAU_data, AGE_dataP):
    return _solve(Right_hand_side_T, [0.0], x, para_A)


def plot_para_est_obj_N(x, para_AT, N_data, AGE_dataN):
    return _solve(Right_hand_side_N, [0.0, 0.0], x, para_AT)


def plot_subject_trajectories(subject, para_A, para_T, para_N):
    """Overlay the three trajectories on visits from load_data()["subjects"][rid].

    Supply parameters in this module's convention. Return the figure and axes.
    """
    para_AT = np.concatenate([para_A, para_T])
    fig, ax = plt.subplots(figsize=(5, 5))
    for values, ages, solve, params, color, label in (
        ("ab", "aab", plot_para_est_obj_A, (para_A,), "r", "abeta"),
        ("pt", "apt", plot_para_est_obj_T, (para_T, para_A), "b", "tau"),
        ("nn", "nnt", plot_para_est_obj_N, (para_N, para_AT), "y", "neurodegen"),
    ):
        t, trajectory = solve(*params, subject[values], subject[ages])
        ax.plot(subject[ages], subject[values], "." + color, label=label)
        ax.plot(t, trajectory, "-" + color)
    ax.set_title(str(subject["PID"]["RID"].iloc[0]))
    return fig, ax


