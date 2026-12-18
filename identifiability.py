#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Identifiability analysis, profile likelihood sweeps.

Created on Wed Dec 18 14:38:17 2024
@author: julietjiang
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
from scipy.stats import chi2

from data import load_data
import model as m

RID_user = [680]
BIO_user = [0, 1, 2]
save = True
training_path = "sheets/Parameters_PET_TRAIN_ICV_analytic.xlsx"
use_overrides = True

figures_dir = Path("figures/profiles")
bnds = np.array([[[0., 10.], [0., 1.], [1e-30, .2]],
                 [[0., 10.], [0., 1.], [0., 1.]],
                 [[0., 10.], [0., 1.], [0., 1.]]])
solver_options = dict(method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=500)
solvers = (m.plot_para_est_obj_A, m.plot_para_est_obj_T, m.plot_para_est_obj_N)
observations = (("ab", "aab"), ("pt", "apt"), ("nn", "nnt"))

# Shared limits and resolution. Optional Excel overrides are in physical units.
steps = np.array([[40, 600, 80], [80, 120, 120], [40, 80, 80]])
scan_bnds = bnds.reshape(9, 2).copy()
param_cols = [f"{b}{i}" for b in "ATN" for i in range(3)]
lambda_cols = ["abeta_lambda", "tau_lambda", "neuro_lambda"]
scan_cols = [f"scan_{b}-{i}-{side}" for b in range(3) for i in range(3) for side in range(2)]
step_cols = [f"n_{i}" for i in range(9)]
log_bools = [[0, 0, 1], [0, 1, 0], [0, 1, 0]]
labels = [[r"$K_{A_\beta}$", r"$\lambda_{A_\beta}$", r"$A_0$"],
          [r"$K_{\tau_\rho}$", r"$\lambda_{\tau_\rho A_\beta}$", r"$\lambda_{\tau_\rho}$"],
          [r"$K_N$", r"$\lambda_{N\tau_\rho}$", r"$\lambda_N$"]]
full_bio_names = ["Amyloid", "Phosphorylated Tau", "Neurodegeneration"]
delta = chi2.ppf(.95, df=1)

m.scale = False
all_data = load_data()
subjects = all_data["subjects"]
# Keep the full legacy data.py workbook in place. Read shorter profile inputs separately.
table = all_data["df5"] if training_path is None else pd.read_excel(training_path)
table = table.rename(columns=lambda c: str(c).strip())
table = table.dropna(how="all").copy()
table["RID"] = pd.to_numeric(table["RID"], errors="raise")
table = table.set_index("RID", verify_integrity=True)
defaults = pd.Series(np.r_[scan_bnds.ravel(), steps.ravel()], index=scan_cols + step_cols)

sigma_A = all_data["sigma_A"] / (all_data["AB_upper"] - all_data["AB_lower"])
sigma_T = all_data["sigma_T"] / (all_data["T_upper"] - all_data["T_lower"])
sigma_N = all_data["sigma_N"] / (all_data["r_upper"] - all_data["r_lower"])
measurement_errs = [sigma_A, sigma_T, sigma_N]

def profile(x, residuals, theta_num, theta_init, lb, ub, amyloid=False):
    """Fix x in physical units. Only a free initial amyloid is optimized in log units."""
    free = np.arange(3) != theta_num
    theta = np.array(theta_init, dtype=float, copy=True)
    theta[theta_num] = x
    start, lower, upper = theta[free], lb[free], ub[free]
    log_A0 = amyloid and theta_num != 2
    if log_A0:  # index 2 is always the last free coordinate here
        start[-1], lower[-1], upper[-1] = np.log([start[-1], lower[-1], upper[-1]])

    def residuals_rest(rest):
        theta[free] = rest
        if log_A0:
            theta[2] = np.exp(rest[-1])
        return residuals(theta)

    try:
        res = opt.least_squares(
            residuals_rest, start, bounds=(lower, upper), **solver_options)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return np.nan, theta, {"warnflag": 1, "task": str(error)}

    theta[free] = res.x
    if log_A0:
        theta[2] = np.exp(res.x[-1])
    return 2 * res.cost, theta, {"warnflag": int(not res.success), "task": res.message}


def get_one_endpoint(opt_param_vals, param_num, scan_bnds, bnds, step_num,
                     loss_crit, residuals, amyloid, log_bools):
    """Sweep outwards, warm-starting from the last conditional optimum."""
    lo, hi = scan_bnds[param_num]
    direction = np.sign(step_num)
    bound = hi if direction > 0 else lo

    x = opt_param_vals[param_num]
    theta = opt_param_vals.copy()

    losses, xs, flags, theta_opts = [], [], [], []

    # Controls growth of loss towards threshold, for smoother profiles
    target = 0.2
    loss = loss_crit - delta

    use_log = log_bools[param_num] and x > 0 and lo > 0

    if use_log:
        step = (np.log(hi) - np.log(lo)) / abs(step_num)
    else:
        step = (hi - lo) / abs(step_num)

    for attempt in range(500):
        if direction * (bound - x) <= 0:
            break
        if use_log:
            trial = x * np.exp(direction * step)
        else:
            trial = x + direction * step

        trial = np.clip(trial, lo, hi)
        if trial == x:
            break

        value, theta_new, info = profile(trial, residuals, param_num, theta, bnds[:, 0], bnds[:, 1], amyloid)

        if info["warnflag"] or not np.isfinite(value):
            print(f"Optimization failed at {trial:g}")
            losses.append(value)
            xs.append(trial)
            flags.append(1)
            theta_opts.append(theta_new)
            break

        change = abs(value - loss)

        # Reject excessively large jumps and retry
        if change > 2 * target:
            step *= np.clip(np.sqrt(target / change), 0.1, 0.8)
            continue

        xs.append(trial)
        losses.append(value)
        flags.append(0)
        theta_opts.append(theta_new)

        if value >= loss_crit:
            return losses, xs, flags, float(trial), theta_opts

        # Increases step on flat regions and decrease on steep regions
        step *= np.clip(np.sqrt(target / max(change, 1e-12)), 0.5, 2.0)
        theta = theta_new
        loss = value
        x = trial

    else:
        flags.append(1)
        losses.append(np.nan)
        xs.append(x)
        theta_opts.append(theta.copy())

    return losses, xs, flags, None, theta_opts


def plot_profile(curves, loss_crit, names, title):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5))
    for ax, curve, name in zip(axs, curves, names):
        ax.plot(curve["x"], curve["loss"], color="#1f77b4", linewidth=3.5)
        ax.axhline(loss_crit, color="black", linestyle="--", linewidth=2)
        ax.axvline(curve["optimized"], color="red", linestyle="--", linewidth=2)
        bad = curve["flags"] != 0
        ax.plot(curve["x"][bad], curve["loss"][bad], "rx", markersize=10, markeredgewidth=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.5)
        ax.spines["bottom"].set_linewidth(1.5)
        ax.set_xlabel(name, fontsize=25)
        ax.tick_params(axis="both", labelsize=18, width=1.5, length=6)
        ax.xaxis.get_offset_text().set_fontsize(16)
        ax.yaxis.get_offset_text().set_fontsize(16)

    axs[0].set_ylabel("Profile loss", fontsize=23)
    fig.suptitle(title, fontsize=24)
    fig.tight_layout(pad=1.5)
    return fig

def sweep(rid, biomarkers=(0, 1, 2), save=False):
    subject = subjects[rid]
    settings = defaults
    if rid in table.index:
        hp = table.loc[rid]
        params = hp[param_cols].to_numpy(dtype=float).reshape(3, 3)
        penalties = hp[lambda_cols].to_numpy(dtype=float)
        if use_overrides:
            overrides = hp.reindex(defaults.index).dropna().astype(float)
            settings = defaults.copy()
            settings.loc[overrides.index] = overrides
    else:
        individual = all_data["individual_params"].get(rid) if training_path is None else None
        if individual is None:
            raise ValueError(f"RID {rid} missing from the selected workbook")
        hp = individual[0]  # Historical single-column per-RID format
        params = hp.iloc[7:16].to_numpy(dtype=float).reshape(3, 3)
        penalties = hp.iloc[4:7].to_numpy(dtype=float)

    ranges = settings[scan_cols].to_numpy(dtype=float).reshape(9, 2)
    counts = settings[step_cols].to_numpy(dtype=float).reshape(3, 3)
    para_A, para_T, para_N = params
    upstream = ((), (para_A,), (np.r_[para_A, para_T],))
    results = {}
    for bio in biomarkers:
        name = full_bio_names[bio]
        title = f"RID {rid} — {name}"
        values, ages = observations[bio]
        data, times = subject[values], subject[ages]
        sigma, penalty = measurement_errs[bio], penalties[bio]
        bounds = bnds[bio]
        scans = ranges[3*bio:3*bio+3]
        fitted = params[bio]
        scans = np.clip(scans, bounds[:, :1], bounds[:, 1:])
        idx = np.floor(times).astype(int)

        def residuals(theta):
            _, y = solvers[bio](theta, *upstream[bio], data, times)
            return np.r_[(y[idx] - data) / sigma, np.sqrt(penalty) * (y[-1] - 1)]

        baseline = np.sum(residuals(fitted)**2)
        critical = baseline + delta
        print(f"{title}: loss {baseline:.6g}, cutoff {critical:.6g}", flush=True)
        curves = []
        for i in range(3):
            if not np.isfinite(counts[bio, i]) or counts[bio, i] <= 0 or counts[bio, i] % 1:
                raise ValueError(f"{title}: invalid step count for parameter {i}")
            if not scans[i, 0] <= fitted[i] <= scans[i, 1]:
                print(f"{title}: parameter {i} outside scan. Extending scan to include fit.")
                scans = scans.copy()
                scans[i] = [min(scans[i, 0], fitted[i]), max(scans[i, 1], fitted[i])]
            sides = [get_one_endpoint(fitted, i, scans, bounds, sign * int(counts[bio, i]),
                                      critical, residuals, bio == 0, log_bools[bio])
                     for sign in (-1, 1)]
            left, right = sides
            curve = {}
            for k, key, center in [(0, "loss", baseline), (1, "x", fitted[i]),
                                   (2, "flags", 0), (4, "theta", fitted)]:
                curve[key] = np.asarray(left[k][::-1] + [center] + right[k])
            curve["scan_bounds"] = scans[i].copy()
            curve["steps"] = int(counts[bio, i])
            curve["endpoints"] = (left[3], right[3])
            curve["identifiable"] = all(v is not None for v in curve["endpoints"])
            # A truncated scan cannot establish that a crossing is absent.
            if any(ep is None and scans[i, side] != bounds[i, side]
                   for side, ep in enumerate(curve["endpoints"])):
                curve["identifiable"] = None
            if curve["flags"].any():
                curve["identifiable"] = None
            if curve["loss"].min() < baseline - 1e-5:
                curve["identifiable"] = None
                print("Warning: lower loss than stored fit. Refit before interpreting endpoints.")
            print(f"  {name}{i}: {curve['endpoints']}  identifiable={curve['identifiable']}",
                  flush=True)
            curve["optimized"] = fitted[i]
            curves.append(curve)
        results[bio] = curves
        fig = plot_profile(curves, critical, labels[bio], title)
        if save:
            figures_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(figures_dir / f"{rid}_{name}.pdf")
            plt.close(fig)
        else:
            plt.show()
    return results

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Profile likelihood sweep")
    parser.add_argument("--RID_user", nargs="+", type=int, default=RID_user)
    parser.add_argument("--BIO_user", nargs="+", type=int, choices=[0, 1, 2], default=BIO_user)
    parser.add_argument("--save", action="store_true", default=save,
                    help="Save PDFs instead of showing plots")
    parser.add_argument("--train_params", type=Path, default=training_path,
                        help="Read the first sheet of this workbook instead of df5")
    parser.add_argument("--shared", action="store_true",
                        help="Ignore all scan and n_ overrides, keeping the same fits and penalties")
    args = parser.parse_args()
    training_path = args.train_params
    use_overrides = use_overrides and not args.shared
    RID_user, BIO_user, save = args.RID_user, args.BIO_user, args.save
    
    results = {}
    for rid in RID_user:
        results[rid] = sweep(rid, BIO_user, save)
