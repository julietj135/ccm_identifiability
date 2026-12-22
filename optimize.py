#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optimizes all biomarker parameters for all subjects according to the ADBC model

Created on Wed Dec 18 14:38:17 2024
@author: julietjiang
Edited/reorganized by ChatGPT
"""


import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt

import model as m
from data import load_data
import matplotlib.pyplot as plt

import os
from concurrent.futures import ProcessPoolExecutor, as_completed


output = Path("Parameters_PET_TRAIN_ICV_analytic_refit.xlsx")
columns = ["RID", "abeta_lambda", "tau_lambda", "neuro_lambda",
           "A0", "A1", "A2", "T0", "T1", "T2", "N0", "N1", "N2",
           "A_loss", "T_loss", "N_loss", "Tot", "num_A", "num_T", "num_N"]

bnds = np.array(((0, 10), (0, 1), (0, .2),
                 (0, 10), (0, 1), (0, 1),
                 (0, 10), (0, 1), (0, 1)))
bnds = np.array(((0, 10), (0, 1), (1e-30, .2),
                 (0, 10), (1e-20, 1), (0, 1),  
                 (0, 10), (1e-20, 1), (0, 1)))
# abeta_lambda, tau_lambda, neuro_lambda = 1000, 1000, 1000
iterations = 20


def fit(objective, args, bounds, starts, measurement_errs, rng=None, log_scale=False):
    # Change only the optimizer coordinates for T1 and N1, keeping zero feasible
    transform = log_scale and objective in (m.para_est_obj_T, m.para_est_obj_N)
    c = 1e-100
    if transform:
        bounds = bounds.copy()
        bounds[1] = np.log1p(bounds[1] / c)

    def physical(x):
        if transform:
            x = x.copy()
            x[1] = np.clip(c * np.expm1(x[1]), 0., 1.)
        return x

    # model.py returns -1 for a failed integration. Never minimize that value.
    # def loss(x):
    #     value = objective(x, *args)
    #     return value if np.isfinite(value) and value >= 0 else 1e30

    def residuals(x):
        x = physical(x)  # Model always receives physical coupling values
        if objective is m.para_est_obj_T:
            para_A, data, ages, penalty = args
            _, y = m.plot_para_est_obj_T(x, para_A, data, ages)
            sigma = measurement_errs[1]

        elif objective is m.para_est_obj_N:
            para_AT, data, ages, penalty = args
            _, y = m.plot_para_est_obj_N(x, para_AT, data, ages)
            sigma = measurement_errs[2]

        else:
            data, ages, penalty = args
            params = x.copy()
            params[2] = np.exp(x[2])
            _, y = m.plot_para_est_obj_A(params, data, ages)
            sigma = measurement_errs[0]

        idx = np.floor(ages).astype(int)

        return np.r_[(y[idx] - data) / sigma, np.sqrt(penalty) * (y[-1] - 1)]

    def loss(x):
        r = residuals(x)
        value = np.sum(r**2)
        return value if np.isfinite(value) else 1e30

    best, minloss = None, np.inf
    for initials in starts:
        # For A, perturb the best parameters found so far by up to 50%.
        if initials is None:
            center = best if best is not None else starts[0]
            rate = center[1] if center[1] > 1e-12 else 0.11

            initials = [
                rng.uniform(0.5 * center[0], 1.5 * center[0]),
                rng.uniform(0.5 * rate, 1.5 * rate),
                center[2] + np.log(rng.uniform(0.5, 1.5))
            ]

        # Convert the original physical starting values
        if transform:
            initials = np.array(initials, dtype=float, copy=True)
            initials[1] = np.log1p(initials[1] / c)
        initials = np.clip(initials, bounds[:, 0], bounds[:, 1])

        try:
            initial_loss = loss(initials)

            if initial_loss < minloss and initial_loss < 1e30:
                best = initials.copy()
                minloss = initial_loss
                status = "Initial guess retained"


        # if objective is m.para_est_obj_T:
        #     res = opt.minimize(loss, initials, method="trust-constr",
        #                        bounds=bounds, tol=epsilon,
        #                        options={"initial_tr_radius": 0.01})
        #     x, success, message = res.x, res.success, res.message
        # else:
        #     x, _, info = opt.fmin_l_bfgs_b(
        #         loss, initials, approx_grad=True,
        #         bounds=bounds, epsilon=epsilon, maxiter=500)
        #     success, message = info["warnflag"] == 0, info["task"]

            res = opt.least_squares(residuals, initials, bounds=bounds.T, method="trf", x_scale="jac",
                ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=500)
            x, success, message = res.x, res.success, res.message

        except (ValueError, RuntimeError, FloatingPointError,
                np.linalg.LinAlgError) as error:
            print(objective.__name__, "failed start:", error, flush=True)
            continue

        if not np.all((x >= bounds[:, 0]) & (x <= bounds[:, 1])):
            continue
        # value = loss(x)
        value = 2 * res.cost
        if value < minloss and value < 1e30:
            best, minloss = x.copy(), value
            status = None if success else message

    if best is None:
        raise RuntimeError(f"No valid fit for {objective.__name__}")
    if status is not None:
        print(objective.__name__, "best fit has optimizer warning:", status, flush=True)
    return physical(best), minloss  # Return physical parameters

def optimize_subject(rid, subject, measurement_errs, lambdas, biomarkers=(0, 1, 2), stored=None, log_scale=False):
    """Fit selected biomarkers in A, T, N order. Stored parameters are physical values."""
    abeta_lambda, tau_lambda, neuro_lambda = lambdas
    m.scale = False
    ab, aab = subject["ab"], subject["aab"]
    pt, apt = subject["pt"], subject["apt"]
    nn, nnt = subject["nn"], subject["nnt"]

    for name, values, ages in [("A", ab, aab), ("T", pt, apt), ("N", nn, nnt)]:
        ages = np.asarray(ages, dtype=float)
        if (len(values) != len(ages) or not np.isfinite(values).all()
                or not np.all((ages >= 0) & (ages < 101))):
            raise ValueError(f"Invalid {name} measurements or ages for RID {rid}")
        if len(values) == 0:
            print(f"RID {rid}: no {name} observations, terminal penalty only", flush=True)

    if 0 in biomarkers:
        bounds_A = bnds[:3].copy()
        bounds_A[2] = [np.log(1e-30), np.log(0.2)]

        def objective_A(x, ab, aab, abeta_lambda):
            params = x.copy()
            params[2] = np.exp(x[2])
            return m.para_est_obj_A(params, ab, aab, abeta_lambda)

        starts_A = [(1, 0.12, np.log(0.010))]
        # Additional initializations satisfying A(100) = 1
        for K in [1.1, 3, 5]:
            for rate in [0.025, 0.05, 0.1, 0.2]:
                A0 = K / (1 + (K - 1) * np.exp(100 * rate * K))
                if 1e-30 <= A0 <= 0.2:
                    starts_A.append((K, rate, np.log(A0)))
        # Keep the existing +-50% randomized restarts
        starts_A += [None] * iterations

        para_A, loss_A = fit(objective_A, (ab, aab, abeta_lambda), bounds_A, starts_A, measurement_errs, rng=random.Random(int(rid)))
        para_A[2] = np.exp(para_A[2])
        print(f"RID {rid} para_A: {para_A}, with loss {loss_A}")
    else:
        para_A = stored[["A0", "A1", "A2"]].to_numpy(float)
        loss_A = stored["A_loss"]

    if 1 in biomarkers:
        starts_T = [
            (0.5, 0.025, 0.05),
            (1.5, 0.025, 0.05),
            (0.5, 0.1, 0.1),
            (0.7, 0.1, 0.3),
            (1.0, 0.001, 0.2),
            (0.5, 0.2, 0.5),
            (1.0, 1e-5, 0.4),
            (2.0, 0.01, 0.1)
        ]

        para_T, loss_T = fit(m.para_est_obj_T, (para_A, pt, apt, tau_lambda), bnds[3:6], starts_T, measurement_errs, rng=random.Random(int(rid)), log_scale=log_scale)  
        print(f"RID {rid} para_T: {para_T}, with loss {loss_T}")
    else:
        para_T = stored[["T0", "T1", "T2"]].to_numpy(float)
        if 0 in biomarkers:
            # Reevaluate fixed tau under the updated amyloid trajectory.
            _, y = m.plot_para_est_obj_T(para_T, para_A, pt, apt)
            idx = np.floor(apt).astype(int)
            loss_T = np.sum(((y[idx] - pt) / measurement_errs[1])**2) + tau_lambda * (y[-1] - 1)**2
        else:
            loss_T = stored["T_loss"]

    para_AT = np.concatenate((para_A, para_T))
    if 2 in biomarkers:
        starts_N = [
            (1, 0.025, 0.4),
            (1, 0.025, 0.2),
            (1, 0.001, 0.1),
            (1, 1e-5, 0.3),
            (1, 1e-8, 0.5),
            (0.5, 0.1, 0.1),
            (2, 0.01, 0.05),
            (3, 0.001, 0.05)
        ]
        para_N, loss_N = fit(m.para_est_obj_N, (para_AT, nn, nnt, neuro_lambda), bnds[6:], starts_N, measurement_errs, rng=random.Random(int(rid)), log_scale=log_scale) 
        print(f"RID {rid} para_N: {para_N}, with loss {loss_N}")
    else:
        # Fixed N parameters, but the fitted upstream T has changed.
        para_N = stored[["N0", "N1", "N2"]].to_numpy(float)
        _, y = m.plot_para_est_obj_N(para_N, para_AT, nn, nnt)
        idx = np.floor(nnt).astype(int)
        loss_N = np.sum(((y[idx] - nn) / measurement_errs[2])**2) + neuro_lambda * (y[-1] - 1)**2

    filename = f"{rid}_fit.pdf"

    fig, ax = m.plot_subject_trajectories(subject, para_A, para_T, para_N)
    fig.set_size_inches(4,4)
    for line in ax.get_lines():
        line.set_linewidth(2.5)
        line.set_markersize(14)

    ax.set_title(str(rid), fontsize=22)
    ax.set_xlabel("Age (years)", fontsize=20)
    ax.set_ylabel("Normalized biomarker", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    fig.tight_layout()
    fig.savefig(Path("figures") / "model_fits" / filename, format="pdf", dpi=300)
    plt.show()
    plt.close(fig)

    return [rid, abeta_lambda, tau_lambda, neuro_lambda, *para_A, *para_T, *para_N, loss_A, loss_T, loss_N, loss_A + loss_T + loss_N, len(ab), len(pt), len(nn)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sequential biomarker fits")
    parser.add_argument("--PARALLELIZE", type=str.lower, choices=("true","false"), default="false")
    parser.add_argument("--RID_user", "--RID", type=int, nargs="+", help="Selected RIDs. No Excel write unless --output is given.")
    parser.add_argument("--BIO_user", type=int, nargs="+", choices=(0,1,2), default=[0,1,2],
                        help="0 for A, 1 for T, 2 for N, 1 2 for T then N. Default is all three.")
    parser.add_argument("--N_only_RIDs", type=int, nargs="+", default=[],
                        help="Extra RIDs requiring N only, alongside --RID_user ... --BIO_user 1 2")
    parser.add_argument("--train_params", type=Path, default=Path("sheets/Parameters_PET_TRAIN_ICV_analytic.xlsx"))
    parser.add_argument("--output", type=Path, help="Save the full cohort with requested fits replaced")
    # Optional log scaling for T1 and N1
    parser.add_argument("--log_scale", type=str.lower, choices=("true", "false"), default="false")
    args = parser.parse_args()
    bios = tuple(sorted(set(args.BIO_user)))
    if bios not in [(0,), (1,), (2,), (1,2), (0,1,2)]:
        parser.error("Use --BIO_user 0, 1, 2, 1 2, or 0 1 2")
    if args.N_only_RIDs and (not args.RID_user or bios != (1,2)):
        parser.error("--N_only_RIDs requires --RID_user and --BIO_user 1 2")
    selected = args.RID_user is not None
    write = not selected or args.output is not None
    output = args.output or output
    if write:
        if output.resolve() == args.train_params.resolve() or output.suffix.lower() != ".xlsx":
            parser.error("Choose a separate .xlsx output")
        output.parent.mkdir(parents=True, exist_ok=True)

    all_data = load_data(training_path=args.train_params, hyperparams_path=None, subject_params_dir=None)
    subjects = all_data["subjects"]
    df4 = all_data["df4"].set_index("RID", verify_integrity=True)
    results = df4.copy()
    measurement_errs = [all_data["sigma_" + bio] / (all_data[key+"_upper"] - all_data[key+"_lower"])
                        for bio, key in [("A","AB"), ("T","T"), ("N","r")]]
    if not np.all(np.isfinite(measurement_errs)) or min(measurement_errs) <= 0:
        raise ValueError("Invalid measurement errors")

    jobs = dict.fromkeys(args.RID_user or df4.index, bios)
    for rid in args.N_only_RIDs:
        jobs.setdefault(rid, (2,))  # T+N takes priority on overlap
    missing = set(jobs) - (set(df4.index) & set(subjects))
    if missing:
        parser.error(f"Missing fits or visits for {sorted(missing)}")
    folder = Path("figures/model_fits")
    (folder).mkdir(parents=True, exist_ok=True)
    if not selected and bios == (0,1,2) and args.output is None:
        if output.exists():
            old = pd.read_excel(output).set_index("RID")
            results.update(old)
        for rid in list(jobs):
            for base in [folder, folder/"lambda_more", folder/"lambda_4000"]:
                pdf = base / f"{rid}_fit.pdf"
                if pdf.is_file() and pdf.stat().st_size:
                    del jobs[rid]
                    break

    def inputs(rid):
        row = df4.loc[rid]
        penalties = row[["abeta_lambda","tau_lambda","neuro_lambda"]].to_numpy(float)
        if not np.isfinite(penalties).all() or min(penalties) < 0:
            raise ValueError(f"Invalid penalties for RID {rid}")
        return rid, subjects[rid], measurement_errs, penalties, jobs[rid], row, args.log_scale == "true"  

    workers = min(len(jobs), int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    parallel = args.PARALLELIZE == "true" and workers > 1
    pool = ProcessPoolExecutor(max_workers=workers) if parallel else None
    failed = []
    try:
        if pool:
            futures = {pool.submit(optimize_subject, *inputs(rid)): rid for rid in jobs}
            tasks = ((futures[f], f) for f in as_completed(futures))
        else:
            tasks = ((rid, None) for rid in jobs)
        for i, (rid, future) in enumerate(tasks, 1):
            try:
                row = future.result() if future else optimize_subject(*inputs(rid))
                values = dict(zip(columns, row))
                if not np.isfinite(row).all():
                    raise ValueError("Nonfinite fit")
            except Exception as exc:
                failed.append(rid)
                print(f"RID {rid} failed: {exc}", flush=True)
                continue
            # Update only fitted parameters and affected losses.
            keys = ["Tot"] + [b + "_loss" for b in "ATN"[min(jobs[rid]):]]
            for j in jobs[rid]:
                bio = "ATN"[j]
                keys.extend([bio+"0", bio+"1", bio+"2", "num_"+bio])
            for key in keys:
                results.at[rid,key] = values[key]
            print(f"[{i}/{len(jobs)}] RID {rid} completed {jobs[rid]}", flush=True)
            if write:
                tmp = output.with_suffix(".tmp.xlsx")
                results.to_excel(tmp)
                tmp.replace(output)
    finally:
        if pool:
            pool.shutdown(wait=True)
    if failed:
        raise RuntimeError(f"Partial results only. Failed RIDs: {failed}")
    if write and jobs:
        print("Saved", output.resolve(), flush=True)
