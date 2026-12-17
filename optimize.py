"""Refit A, T and N for all subjects. Run from the ccm_identifiability folder."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt

import model as m
from data import load_data
import matplotlib.pyplot as plt

import identifiability
from identifiability import save_figure, save_plot_data

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

output = Path("Parameters_PET_TRAIN_ICV_analytic.xlsx")
output = Path("Parameters_PET_TRAIN_ICV_analytic_refit.xlsx")
columns = ["RID", "abeta_lambda", "tau_lambda", "neuro_lambda",
           "A0", "A1", "A2", "T0", "T1", "T2", "N0", "N1", "N2",
           "A_loss", "T_loss", "N_loss", "Tot", "num_A", "num_T", "num_N"]

bnds = np.array(((0, 10), (0, 1), (0, .2),
                 (0, 10), (0, 1), (0, 1),
                 (0, 10), (0, 1), (0, 1)))
# abeta_lambda, tau_lambda, neuro_lambda = 1000, 1000, 1000
iterations = 20


def fit(objective, args, bounds, starts, epsilon, measurement_errs, rng=None):
    # model.py returns -1 for a failed integration. Never minimize that value.
    # def loss(x):
    #     value = objective(x, *args)
    #     return value if np.isfinite(value) and value >= 0 else 1e30
    
    def residuals(x):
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
    return best, minloss


def optimize_subject(rid, subject, measurement_errs, lambdas):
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

    # The analytical amyloid formula divides by A(0) and is singular at K = 0.
    bounds_A = np.array([[1e-10, 10],
                         [0, 1],
                         [np.log(1e-30), np.log(0.2)]])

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
    # Keep the existing ±50% randomized restarts
    starts_A += [None] * iterations
    
    para_A, loss_A = fit(objective_A, (ab, aab, abeta_lambda), bounds_A, starts_A, abeta_epsilon, measurement_errs, rng=random.Random(int(rid)))
    para_A[2] = np.exp(para_A[2])
    print(f"para_A: {para_A}, with loss {loss_A}")
    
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
    para_T, loss_T = fit(m.para_est_obj_T, (para_A, pt, apt, tau_lambda), bnds[3:6], starts_T, tau_tol, measurement_errs, rng=random.Random(int(rid)))
    print(f"para_T: {para_T}, with loss {loss_T}")
    
    para_AT = np.concatenate((para_A, para_T))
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
    para_N, loss_N = fit(m.para_est_obj_N, (para_AT, nn, nnt, neuro_lambda), bnds[6:], starts_N, neuro_epsilon, measurement_errs, rng=random.Random(int(rid)))
    print(f"para_N: {para_N}, with loss {loss_N}")
    
    filename = f"{rid}_fit.pdf"
    
    fig, ax = m.plot_subject_trajectories(subject, para_A, para_T, para_N)
    fig.set_size_inches(4,4)
    for line in ax.get_lines():
        line.set_linewidth(2.5)
        line.set_markersize(14)
    
    ax.set_title(str(rid), fontsize=22)
    ax.set_xlabel("Age (years)", fontsize=20)
    ax.set_ylabel("Normalized biomarker value", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)
    
    fig.tight_layout()
    save_figure(fig, "model_fits", filename)
    # plt.show()
    plt.close(fig)
            
    return [rid, abeta_lambda, tau_lambda, neuro_lambda, *para_A, *para_T, *para_N, loss_A, loss_T, loss_N, loss_A + loss_T + loss_N, len(ab), len(pt), len(nn)]


if __name__ == "__main__":
    all_data = load_data(training_path="Parameters_PET_TRAIN_ICV_analytic.xlsx")
    subjects = all_data["subjects"]
    df4 = all_data["df4"].set_index("RID")
    
    # Preserve training workbook order, then include any additional PET subjects.
    RIDs = list(dict.fromkeys([*all_data["RID_train"]]))
    
    figures_dir = Path("figures")
    (figures_dir / "model_fits").mkdir(parents=True, exist_ok=True)
    identifiability.figures_dir = figures_dir
        
    # Load previously saved optimization results
    previous = pd.read_excel(output).set_index("RID") if output.exists() else None
    
    # Calculate rescaled measurement error
    sigma_A = all_data["sigma_A"]/(all_data["AB_upper"]-all_data["AB_lower"])
    sigma_T = all_data["sigma_T"]/(all_data["T_upper"]-all_data["T_lower"])
    sigma_N = all_data["sigma_N"]/(all_data["r_upper"]-all_data["r_lower"])
    measurement_errs = [sigma_A, sigma_T, sigma_N]
    
    PARALLELIZE = True
    
    if PARALLELIZE:
            rows = []
            failed = []

            n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {}

                for rid in RIDs:
                    filename = figures_dir / "model_fits" / f"{rid}_fit.pdf"

                    if (filename.is_file() and filename.stat().st_size > 0
                            and previous is not None and rid in previous.index
                            and pd.notna(previous.loc[rid, "Tot"])):

                        print(f"Skipping RID {rid}", flush=True)
                        continue

                    lambdas = df4.loc[
                        rid, ["abeta_lambda", "tau_lambda", "neuro_lambda"]
                    ].to_numpy(dtype=float)

                    future = executor.submit(
                        optimize_subject, rid, subjects[rid],
                        measurement_errs, lambdas
                    )
                    futures[future] = rid

                for i, future in enumerate(as_completed(futures), 1):
                    rid = futures[future]

                    try:
                        row = future.result()
                        print(f"[{i}/{len(futures)}] Completed RID {rid}",
                            flush=True)

                    except Exception as error:
                        print(f"RID {rid} failed: {error}", flush=True)
                        failed.append(rid)
                        continue

                    rows.append(row)

                    results = pd.DataFrame(rows, columns=columns).set_index("RID")

                    if previous is not None:
                        results = results.combine_first(previous)

                    temp = output.with_suffix(".tmp.xlsx")
                    results.reindex(RIDs).to_excel(temp, columns=columns[1:])
                    temp.replace(output)

            print("Saved", output, flush=True)

            if failed:
                raise RuntimeError(f"Review failed RIDs {failed}")
    else:
        rows = []
        failed = []
        
        for i, rid in enumerate(RIDs, 1):
            np.random.seed(42)
            print(f"[{i}/{len(RIDs)}] RID {rid}", flush=True)
            filename = figures_dir / "model_fits" / f"{rid}_fit.pdf"
        
            # Skip previously fitted subjects
            if filename.is_file() and filename.stat().st_size > 0:
                print(f"[{i}/{len(RIDs)}] Skipping RID {rid}", flush=True)
        
                if previous is not None and rid in previous.index:
                    rows.append([rid, *previous.loc[rid].tolist()])
                else:
                    rows.append([rid] + [np.nan] * (len(columns) - 1))
        
                continue
        
            try:
                abeta_lambda, tau_lambda, neuro_lambda = df4.loc[rid, ["abeta_lambda", "tau_lambda", "neuro_lambda"]].to_numpy(dtype=float)
                abeta_lambda, tau_lambda, neuro_lambda = 1000, 1000, 1000
                row = optimize_subject(rid, subjects[rid], measurement_errs, lambdas)
            except (KeyError, ValueError, RuntimeError, FloatingPointError) as error:
                print(f"RID {rid} failed: {error}", flush=True)
                failed.append(rid)
                row = [rid] + [np.nan] * (len(columns) - 1)
        
            rows.append(row)

            results = pd.DataFrame(rows, columns=columns).set_index("RID")

            if previous is not None:
                results = results.combine_first(previous)

            temp = output.with_suffix(".tmp.xlsx")
            results.reindex(RIDs).to_excel(temp, columns=columns[1:])
            temp.replace(output)

        print("Saved", output, flush=True)
        if failed:
            raise RuntimeError(f"Review blank rows for RIDs {failed}")
