"""Refit A, T and N for all subjects. Run from the ccm_identifiability folder."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt

import model as m
from data import load_data
import matplotlib.pyplot as plt

output = Path("Parameters_PET_TRAIN_ICV_analytic.xlsx")
columns = ["RID", "A0", "A1", "A2", "T0", "T1", "T2", "N0", "N1", "N2",
           "A_loss", "T_loss", "N_loss", "Tot", "num_A", "num_T", "num_N"]

bnds = np.array(((0, 10), (0, 1), (0, .2),
                 (0, 10), (0, 1), (0, 1),
                 (0, 10), (0, 1), (0, 1)))
abeta_epsilon, tau_tol, neuro_epsilon = 2e-10, 1e-6, 2e-10
abeta_lambda, tau_lambda, neuro_lambda = 1000, 1000, 1000
iterations = 20


def fit(objective, args, bounds, starts, epsilon, rng=None):
    # model.py returns -1 for a failed integration. Never minimize that value.
    def loss(x):
        value = objective(x, *args)
        return value if np.isfinite(value) and value >= 0 else 1e30

    best, minloss = None, np.inf
    for initials in starts:
        # For A, perturb the best parameters found so far by up to 20%.
        if initials is None:
            center = best if best is not None else starts[0]
            initials = [rng.uniform(.8 * v, 1.2 * v) for v in center]
        try:
            if objective is m.para_est_obj_T:
                res = opt.minimize(loss, initials, method="trust-constr", bounds=opt.Bounds(*bounds.T, keep_feasible=True), tol=epsilon, options={"initial_tr_radius": 0.01})
                x, success, message = res.x, res.success, res.message
            else:
                x, _, info = opt.fmin_l_bfgs_b(loss, initials, approx_grad=True, bounds=bounds, epsilon=epsilon, maxiter=500)
                success, message = info["warnflag"] == 0, info["task"]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            print(objective.__name__, "failed start:", error, flush=True)
            continue

        if not np.all((x >= bounds[:, 0]) & (x <= bounds[:, 1])):
            continue
        value = loss(x)
        if value < minloss and value < 1e30:
            best, minloss = x.copy(), value
            status = None if success else message

    if best is None:
        raise RuntimeError(f"No valid fit for {objective.__name__}")
    if status is not None:
        print(objective.__name__, "best fit has optimizer warning:", status, flush=True)
    return best, minloss


def optimize_subject(rid, subject):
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
    bounds_A = bnds[:3].copy()
    bounds_A[0, 0] = 1e-10
    bounds_A[2, 0] = 1e-20
    para_A, loss_A = fit(m.para_est_obj_A, (ab, aab, abeta_lambda), bounds_A, [(1, .12, .010)] + [None] * iterations, abeta_epsilon, random.Random(int(rid)))
    para_T, loss_T = fit(m.para_est_obj_T, (para_A, pt, apt, tau_lambda), bnds[3:6], [(i + .5, .025, .05) for i in range(8)], tau_tol)
    para_AT = np.concatenate((para_A, para_T))
    para_N, loss_N = fit(m.para_est_obj_N, (para_AT, nn, nnt, neuro_lambda), bnds[6:], [(1, .025, .4)] + [(i, .025, .2) for i in range(1, 8)], neuro_epsilon)

    print(f"para_A: {para_A}, with loss {loss_A}")
    print(f"para_T: {para_T}, with loss {loss_T}")
    print(f"para_N: {para_N}, with loss {loss_N}")
    
    fig, ax = m.plot_subject_trajectories(subject, para_A, para_T, para_N)
    fig.set_size_inches(6, 6)
    for line in ax.get_lines():
        line.set_linewidth(2.5)
        line.set_markersize(14)
    
    ax.set_title(str(rid), fontsize=22)
    ax.set_xlabel("Age (years)", fontsize=18)
    ax.set_ylabel("Normalized biomarker value", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)
    
    fig.tight_layout()
    plt.show()
    plt.close(fig)
        
    return [rid, *para_A, *para_T, *para_N, loss_A, loss_T, loss_N, loss_A + loss_T + loss_N, len(ab), len(pt), len(nn)]


if __name__ == "__main__":
    all_data = load_data()
    subjects = all_data["subjects"]
    # Preserve training workbook order, then include any additional PET subjects.
    RIDs = list(dict.fromkeys([*all_data["RID_train"]]))
    rows = []
    failed = []
    for i, rid in enumerate(RIDs, 1):
        print(f"[{i}/{len(RIDs)}] RID {rid}", flush=True)
        try:
            row = optimize_subject(rid, subjects[rid])
        except (KeyError, ValueError, RuntimeError, FloatingPointError) as error:
            print(f"RID {rid} failed: {error}", flush=True)
            failed.append(rid)
            row = [rid] + [np.nan] * 16
        rows.append(row)

        # Keep the last completed workbook if a long run is interrupted.
        temp = output.with_suffix(".tmp.xlsx")
        pd.DataFrame(rows, columns=columns).to_excel(temp, index=False)
        temp.replace(output)

    print("Saved", output, flush=True)
    if failed:
        raise RuntimeError(f"Review blank rows for RIDs {failed}")
