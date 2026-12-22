#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Identifiability analysis, profile likelihood sweeps.

Created on Wed Dec 18 14:38:17 2024
@author: Chatgpt, modified slightly from identifiability.py

When performing profile likelihood sweep, while one parameter is fixed, 
other parameters are now scaled logarithmically. Failures originate from 
very small coupling term, making step sizes during numerical integration too large.
Logarithmic scaling still permits zero as a solution.
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
from scipy.stats import chi2

from data import load_data
import model as m

RID_user = None   # None selects all training RIDs
PARALLELIZE = False
output = Path("sheets/diagnostic_results.xlsx")
id_cols = [f"id_{i}" for i in range(9)]
BIO_user = [0, 1, 2]
save = True
training_path = "sheets/Parameters_PET_TRAIN_ICV_analytic.xlsx"
use_overrides = True
# Set PROFILE_RAW=1 to reproduce the original coordinates for comparison.
raw = os.environ.get("PROFILE_RAW") == "1"
figures_dir = Path("figures/profile_diagnostics") / ("raw" if raw else "scaled")

# Original optimization bounds
bnds = np.array([[[1e-10, 10.], [0., 1.], [1e-30, .2]],
                 [[0., 10.],    [0., 1.], [0., 1.]],
                 [[0., 10.],    [0., 1.], [0., 1.]]])
# Extended profile likelihood scanning bounds
scan_bnds = np.array([[0., 10.], [1e-100, 10.], [1e-100, .2],
                      [0., 10.], [1e-100, 10.], [1e-100, 10.],
                      [0., 10.], [1e-100, 10.], [1e-100, 10.]])

solver_options = dict(method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=500)
# Use the original tolerances first. Only retry unsuccessful fits at 1e-8.
retry_options = dict(solver_options, ftol=1e-7, xtol=1e-7, gtol=1e-7, max_nfev=2000)
solvers = (m.plot_para_est_obj_A, m.plot_para_est_obj_T, m.plot_para_est_obj_N)
observations = (("ab", "aab"), ("pt", "apt"), ("nn", "nnt"))

# Shared limits and resolution. Optional Excel overrides are in physical units.
steps = np.array([[40, 600, 80], [80, 120, 120], [40, 80, 80]])
param_cols = [f"{b}{i}" for b in "ATN" for i in range(3)]
lambda_cols = ["abeta_lambda", "tau_lambda", "neuro_lambda"]
scan_cols = [f"scan_{b}-{i}-{side}" for b in range(3) for i in range(3) for side in range(2)]
step_cols = [f"n_{i}" for i in range(9)]
log_bools = [[0, 1, 1], [0, 1, 1], [0, 1, 1]]
labels = [[r"$K_{A_\beta}$", r"$\lambda_{A_\beta}$", r"$A_0$"],
          [r"$K_{\tau_\rho}$", r"$\lambda_{\tau_\rho A_\beta}$", r"$\lambda_{\tau_\rho}$"],
          [r"$K_N$", r"$\lambda_{N\tau_\rho}$", r"$\lambda_N$"]]
full_bio_names = ["Amyloid", "Phosphorylated Tau", "Neurodegeneration"]
delta = chi2.ppf(.95, df=1)

m.scale = False
defaults = pd.Series(np.r_[scan_bnds.ravel(), steps.ravel()], index=scan_cols + step_cols)


def profile(x, residuals, theta_num, theta_init, lb, ub,
            amyloid=False, options=None):
    """Fix x in physical units. Only a free initial amyloid is optimized in log units."""
    free = np.arange(3) != theta_num
    theta = np.array(theta_init, dtype=float, copy=True)
    theta[theta_num] = x
    start, lower, upper = theta[free], lb[free], ub[free]
    log_A0 = amyloid and theta_num != 2
    if log_A0:  # index 2 is always the last free coordinate here
        start[-1], lower[-1], upper[-1] = np.log([start[-1], lower[-1], upper[-1]])

    # The free upstream coupling may be orders of magnitude below 1.
    # log1p permits zero, including when the original start is exactly zero.
    transform = not raw and not amyloid and theta_num != 1
    if transform:
        j = list(np.flatnonzero(free)).index(1)
        scale_c = 1e-30
        for v in (start, lower, upper):
            v[j] = np.log1p(v[j] / scale_c)

    def unpack(rest):
        theta[free] = rest
        if log_A0:
            theta[2] = np.exp(rest[-1])
        if transform:
            theta[1] = np.clip(scale_c * np.expm1(rest[j]), lb[1], ub[1])

    def residuals_rest(rest):
        unpack(rest)
        return residuals(theta)

    try:
        res = opt.least_squares(residuals_rest, start, bounds=(lower, upper), **(solver_options if options is None else options))
    except (ValueError, RuntimeError, OverflowError,
            FloatingPointError, np.linalg.LinAlgError) as error:
        return np.nan, theta, {"warnflag": 1, "task": str(error)}

    unpack(res.x)
    return 2 * res.cost, theta, dict(warnflag=int(not res.success), task=res.message,
        status=res.status, nfev=res.nfev, optimality=res.optimality,
        active=str(res.active_mask), data_loss=float(res.fun[:-1] @ res.fun[:-1]),
        terminal_loss=float(res.fun[-1]**2))


def get_one_endpoint(opt_param_vals, param_num, scan_bnds, bnds,
                     step_num, loss_crit, residuals, amyloid, log_bools, record):
    """Sweep outwards, warm-starting from the last conditional optimum."""

    lo, hi = scan_bnds[param_num]
    direction = np.sign(step_num)
    bound = hi if direction > 0 else lo

    x = opt_param_vals[param_num]
    theta = opt_param_vals.copy()
    losses, xs, flags, theta_opts = [], [], [], []

    target = 0.3
    loss = loss_crit - delta
    use_log = log_bools[param_num] and x > 0 and lo > 0

    if use_log:
        step = (np.log(hi) - np.log(lo)) / abs(step_num)
    else:
        step = (hi - lo) / abs(step_num)

    min_step = step * 1e-5
    reduced = False
    gap = False

    for attempt in range(2000): 
        if direction * (bound - x) <= 0: 
            break

        if use_log:
            distance = abs(np.log(bound) - np.log(x))
            trial = bound if step >= distance else np.exp(np.log(x) + direction * step)
        else:
            trial = x + direction * step

        trial = np.clip(trial, lo, hi)

        if trial == x:
            if x != bound:
                record(param_num, direction, x, "step stalled", np.nan, theta, {})
                flags.append(1)
                losses.append(np.nan)
                xs.append(x)
                theta_opts.append(theta.copy())
            break

        value, theta_new, info = profile(trial, residuals, param_num, theta, bnds[:, 0], bnds[:, 1], amyloid)

        record(param_num, direction, trial, "first", value, theta_new, info)
        # Retry with relaxed tolerances
        if info["warnflag"] or not np.isfinite(value):

            print(f"Parameter {param_num} at {trial:.9g}: "
                  f"{info['task']} Retrying.", flush=True)

            seed = theta_new if (np.isfinite(value) and np.isfinite(theta_new).all()) else opt_param_vals

            value, theta_new, info = profile(trial, residuals, param_num, seed, bnds[:, 0], bnds[:, 1], amyloid, options=retry_options)

            record(param_num, direction, trial, "retry", value, theta_new, info)
        # If still unsuccessful, halve the step
        if info["warnflag"] or not np.isfinite(value):
            distance = (abs(np.log(trial) - np.log(x)) if use_log else abs(trial - x))
            if not reduced and not gap and distance > 0:
                print(f"{info['task']} Halving the attempted step.", flush=True)
                step = distance / 2
                reduced = True
                continue

            # Skip failed point and continue sweeping
            print(f"Skipping unresolved point {trial:.9g}: "
                  f"{info['task']}", flush=True)

            losses.append(value)
            xs.append(trial)
            flags.append(1)
            theta_opts.append(theta_new)

            x = trial
            gap = True
            step *= 2
            continue

        change = abs(value - loss)

        # Reject excessively large jumps and retry
        if not gap and change > 2 * target and step > min_step:
            step = max(min_step, step * np.clip(
                np.sqrt(target / change), 0.1, 0.8))
            continue

        reduced = gap = False

        xs.append(trial)
        losses.append(value)
        flags.append(0)
        theta_opts.append(theta_new)

        if value >= loss_crit:
            return losses, xs, flags, float(trial), theta_opts

        # Adapt step size
        step = max(min_step, step * np.clip(np.sqrt(target / max(change, 1e-12)), 0.5, 2.0))
        theta = theta_new
        loss = value
        x = trial

    else:
        record(param_num, direction, x, "attempt limit", np.nan, theta, {})
        flags.append(1)
        losses.append(np.nan)
        xs.append(x)
        theta_opts.append(theta.copy())

    return losses, xs, flags, None, theta_opts


def plot_profile(curves, loss_crit, names, title):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5))
    for ax, curve, name in zip(axs, curves, names):
        ax.plot(curve["x"], np.where(curve["flags"] == 0, curve["loss"], np.nan), color="#1f77b4", linewidth=3.5)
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

def sweep(rid, biomarkers=(0, 1, 2), save=False, inputs=None):
    # Explicit inputs also work with workers started by spawn on macOS.
    if inputs is None:
        inputs = (subjects[rid], table.loc[rid], measurement_errs, use_overrides)
    subject, hp, errors, overrides_enabled = inputs
    params = hp[param_cols].to_numpy(dtype=float).reshape(3, 3)
    penalties = hp[lambda_cols].to_numpy(dtype=float)
    settings = defaults.copy()
    if overrides_enabled:
        settings.update(hp.reindex(defaults.index).astype(float))
    if not np.isfinite(params).all():
        raise ValueError(f"RID {rid}: missing or invalid fitted parameters")

    ranges = settings[scan_cols].to_numpy(dtype=float).reshape(9, 2)
    counts = settings[step_cols].to_numpy(dtype=float).reshape(3, 3)
    para_A, para_T, para_N = params
    upstream = ((), (para_A,), (np.r_[para_A, para_T],))
    results = {}
    for bio in biomarkers:
        full_name = full_bio_names[bio]
        name = "ATN"[bio]
        title = f"RID {rid} — {full_name}"
        values, ages = observations[bio]
        data, times = subject[values], subject[ages]
        sigma, penalty = errors[bio], penalties[bio]
        bounds = bnds[bio]
        scans = ranges[3*bio:3*bio+3]
        fitted = params[bio]
        idx = np.floor(times).astype(int)

        def residuals(theta):
            _, y = solvers[bio](theta, *upstream[bio], data, times)
            return np.r_[(y[idx] - data) / sigma, np.sqrt(penalty) * (y[-1] - 1)]

        baseline = np.sum(residuals(fitted)**2)
        if not np.isfinite(baseline):
            raise ValueError(f"{title}: invalid fitted loss")
        critical = baseline + delta
        print(f"{title}: loss {baseline:.6g}, cutoff {critical:.6g}", flush=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        trace = figures_dir / f"{rid}_{name}.csv"
        keys = ["status", "nfev", "optimality", "active", "data_loss", "terminal_loss", "task"]
        with trace.open("w", newline="") as f:
            csv.writer(f).writerow(["RID","bio","parameter","direction","fixed","stage",
                "loss","cutoff","K","coupling_or_A_rate","growth_or_A_initial",*keys])
        def record(i, direction, trial, stage, loss, theta, info):
            with trace.open("a", newline="") as f:
                csv.writer(f).writerow([rid,name,i,direction,trial,stage,loss,critical,
                    *theta,*[info.get(k,"") for k in keys]])
        curves = []
        for i in range(3):
            if not scans[i, 0] <= fitted[i] <= scans[i, 1]:
                raise ValueError(f"{title}: parameter {i} outside scan bounds.")
            sides = [get_one_endpoint(fitted, i, scans, bounds, sign * int(counts[bio, i]), critical, residuals, bio == 0, log_bools[bio], record) for sign in (-1, 1)]
            left, right = sides
            for sign, side in zip((-1, 1), sides):
                for loss, x, flag, theta in zip(side[0],side[1],side[2],side[4]):
                    record(i, sign, x, "flagged" if flag else "accepted", loss, theta, {})
            curve = {}
            for k, key, center in [(0, "loss", baseline), (1, "x", fitted[i]), (2, "flags", 0), (4, "theta", fitted)]:
                curve[key] = np.asarray(left[k][::-1] + [center] + right[k])
            curve["scan_bounds"] = scans[i].copy()
            curve["steps"] = int(counts[bio, i])
            curve["endpoints"] = (left[3], right[3])
            
            # Outcomes
            if curve["flags"].any():
                curve["endpoints"] = tuple(None if any(side[2]) else side[3] for side in sides)
                curve["identifiable"] = None
            else:
                curve["identifiable"] = all(v is not None for v in curve["endpoints"])
            if np.nanmin(curve["loss"]) < baseline - 1e-5:
                print("Warning: lower loss than stored fit.")
            print(f"RID {rid} {name}{i}: {curve['endpoints']}  identifiable={curve['identifiable']}",
                  flush=True)
            
            curve["optimized"] = fitted[i]
            curves.append(curve)
        results[bio] = curves
        fig = plot_profile(curves, critical, labels[bio], title)
        if save:
            figures_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(figures_dir / f"{rid}_{name}.pdf")
            plt.show()
            plt.close(fig)
        else:
            plt.show()
    return results


def save_results():
    # Only the parent writes. Empty cells mean pending, unrequested or unresolved.
    summary["n_ID"] = summary[id_cols].sum(axis=1, min_count=9).astype("Int64")
    temp = output.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(temp, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Sheet1", index=False)
        sheet = writer.sheets["Sheet1"]
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
    temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile likelihood sweep")
    parser.add_argument("--RID_user", nargs="+", type=int, default=RID_user,
                        help="One or more RIDs. Defaults to all training subjects.")
    parser.add_argument("--BIO_user", nargs="+", type=int, choices=[0, 1, 2], default=BIO_user)
    parser.add_argument("--PARALLELIZE", type=str.lower, choices=("true", "false"),
                        default=str(PARALLELIZE).lower(), help="Parallelize across subjects")
    parser.add_argument("--save", type=str.lower, choices=("true", "false"),
                    default=str(save).lower())
    parser.add_argument("--train_params", type=Path, default=training_path)
    parser.add_argument("--shared", action="store_true", help="Use shared scan settings")
    parser.add_argument("--output", type=Path, help="New results workbook path")
    args = parser.parse_args()

    PARALLELIZE = args.PARALLELIZE == "true"
    
    use_overrides = use_overrides and not args.shared
    training_path, save = args.train_params, args.save == "true"
    BIO_user = list(dict.fromkeys(args.BIO_user))
    if args.output:
        output = args.output
    elif args.RID_user is not None or len(BIO_user) < 3:
        output = output.with_name("diagnostic_subset.xlsx")
    if output.suffix.lower() != ".xlsx" or output.resolve() in (
            training_path.resolve(), Path("sheets/Identifiability_Hyperparams_analytic.xlsx").resolve()):
        parser.error("Choose a separate .xlsx results file")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Load once in the parent. Shared scans need no legacy identifiability sheet.
    all_data = load_data(training_path=training_path, subject_params_dir=None,
                         **({} if use_overrides else {"hyperparams_path": None}))
    subjects = all_data["subjects"]
    table = all_data["df4"].set_index("RID", verify_integrity=True)
    if use_overrides:
        overrides = all_data["df5"].set_index("RID").reindex(columns=defaults.index)
        table = table.combine_first(overrides.reindex(table.index)).reindex(table.index)
    RID_user = table.index.tolist() if args.RID_user is None else list(dict.fromkeys(args.RID_user))
    missing = [rid for rid in RID_user if rid not in table.index or rid not in subjects]
    if missing:
        parser.error(f"Missing training fits or PET visits for RIDs {missing}")
    sigma_A = all_data["sigma_A"] / (all_data["AB_upper"] - all_data["AB_lower"])
    sigma_T = all_data["sigma_T"] / (all_data["T_upper"] - all_data["T_lower"])
    sigma_N = all_data["sigma_N"] / (all_data["r_upper"] - all_data["r_lower"])
    measurement_errs = [sigma_A, sigma_T, sigma_N]

    summary = pd.DataFrame({"RID": RID_user}, index=RID_user)
    for col in id_cols + ["n_ID"]:
        summary[col] = pd.NA
    summary["DX_bl"] = [subjects[rid]["DX_bl"] for rid in RID_user]
    results, failed = {}, []
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    workers = min(workers, len(RID_user)) if PARALLELIZE else 1
    print(f"Running {len(RID_user)} subjects with {workers} worker(s)", flush=True)
    pool = None
    try:
        if PARALLELIZE:
            pool = ProcessPoolExecutor(max_workers=workers)
            futures = {}
            for rid in RID_user:
                obs = {key: subjects[rid][key] for pair in observations for key in pair}
                inputs = (obs, table.loc[rid], measurement_errs, use_overrides)
                future = pool.submit(sweep, rid, BIO_user, save, inputs)
                futures[future] = rid
            tasks = ((futures[f], f) for f in as_completed(futures))
        else:
            tasks = ((rid, None) for rid in RID_user)

        for i, (rid, future) in enumerate(tasks, 1):
            try:
                results[rid] = future.result() if future else sweep(rid, BIO_user, save)
                for bio, curves in results[rid].items():
                    for j, curve in enumerate(curves):
                        flag = curve["identifiable"]
                        if flag is not None:
                            summary.at[rid, id_cols[3 * bio + j]] = int(flag)
            except Exception as error:
                failed.append(rid)
                print(f"RID {rid} failed: {error}", flush=True)
            save_results()
            print(f"[{i}/{len(RID_user)}] RID {rid}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    print("Saved", output.resolve(), flush=True)
    requested = [id_cols[3*b+j] for b in BIO_user for j in range(3)]
    incomplete = summary.loc[summary[requested].isna().any(axis=1), "RID"].tolist()
    if incomplete:
        print(f"Review unresolved results for RIDs {incomplete}", flush=True)
    if failed:
        raise RuntimeError(f"Sweep failed for RIDs {failed}")
