#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrieve observations, fitted parameters and identifiability metadata.

Created on Wed Dec 18 14:38:17 2024
@author: julietjiang
Edited/reorganized by ChatGPT
"""


from pathlib import Path

import numpy as np
import pandas as pd


def load_uq_params(uq_path="sheets/UQ_hyperparameters.xlsx"):
    if uq_path is None or not Path(uq_path).is_file():
        return None
    return pd.read_excel(uq_path, index_col="RID")


def load_data(
    adnimerge_path="../../AIM1/ADNIMERGE.xlsx",
    pet_path="../UCBERKELEY_PET_CLEAN_ODE.xlsx",
    training_path="sheets/Parameters_PET_TRAIN_ICV_analytic.xlsx",
    hyperparams_path="sheets/Identifiability_Hyperparams_analytic.xlsx",
    colormap_path="sheets/Identifiability_Colormap_Figure.xlsx",
    uq_path="sheets/UQ_hyperparameters.xlsx",
    subject_params_dir=".",
):
    """Return the PET series, fits and summary metrics in identifiability row order.

    df4 contains the training fits. df5 joins the identifiability rows to those
    fits by RID. df5_raw preserves the original identifiability sheet.
    """
    df0 = pd.read_excel(adnimerge_path)
    df = pd.read_excel(pet_path)
    df4 = pd.read_excel(training_path)
    df5_raw = (pd.read_excel(hyperparams_path) if hyperparams_path is not None
               else pd.DataFrame({"RID": df4["RID"].iloc[:0]}))
    df_fig = pd.read_excel(colormap_path, header=None)
    uq_params = load_uq_params(uq_path)

    param_cols = [f"{bio}{j}" for bio in "ATN" for j in range(3)]
    lambda_cols = ["abeta_lambda", "tau_lambda", "neuro_lambda"]
    loss_cols = ["A_loss", "T_loss", "N_loss", "Tot"]
    count_cols = ["num_A", "num_T", "num_N"]
    id_cols = [f"id_{j}" for j in range(9)]
    derivative_cols = ["A_derivative_data", "T_derivative_est", "N_derivative_est"]

    # Keep training and identifiability cohorts separate. Join by RID, never by row.
    fits = df4.set_index("RID", verify_integrity=True)
    missing = df5_raw.loc[~df5_raw["RID"].isin(fits.index), "RID"]
    if not missing.empty:
        raise ValueError(f"Missing training fits for RIDs {missing.tolist()}")
    fit_cols = lambda_cols + param_cols + loss_cols + count_cols
    df5 = df5_raw.drop(columns=fit_cols, errors="ignore").join(
        fits[fit_cols], on="RID", how="left", validate="one_to_one")
    # Preserve hyperparams.iloc[4:7] for the existing uncertainty script.
    first = ["RID"] + count_cols + lambda_cols + param_cols
    df5 = df5[first + [col for col in df5 if col not in first]]

    df0["datetimes"] = pd.to_datetime(df0.EXAMDATE, format="%m/%d/%Y", errors="coerce")
    df["datetimes"] = pd.to_datetime(df.EXAMDATE, format="%m/%d/%y", errors="coerce")

    raw_ratio = df.HIPPOCAMPUS_VOLUME / df.ICV
    r_lower, r_upper = raw_ratio.quantile([0.05, 0.95])
    AB_lower, AB_upper = df.SUMMARY_SUVR.quantile([0.05, 0.95])
    T_lower, T_upper = df.META_TEMPORAL_SUVR.quantile([0.05, 0.95])

    N = 1 - (raw_ratio - r_lower) / (r_upper - r_lower)
    ABETA = (df.SUMMARY_SUVR - AB_lower) / (AB_upper - AB_lower)
    PTAU = (df.META_TEMPORAL_SUVR - T_lower) / (T_upper - T_lower)

    # 3% of the median of subject medians, in original measurement units.
    sigma_A = 0.03 * df.SUMMARY_SUVR.groupby(df.RID).median().median()
    sigma_T = 0.03 * df.META_TEMPORAL_SUVR.groupby(df.RID).median().median()
    sigma_N = 0.03 * raw_ratio.groupby(df.RID).median().median()

    age = df.groupby("RID").AGE.first().to_dict()
    first_exam = df0.groupby("RID").datetimes.min()
    age_time = first_exam.reindex(df.RID.unique()).to_dict()
    subjects = {}
    for rid, visits in df.groupby("RID", sort=False):
        ages = age[rid] + visits.datetimes.dt.year - age_time[rid].year
        clinical = df0.loc[df0.RID == rid]
        diagnosis = clinical.DX_bl.iloc[0] if len(clinical) else np.nan
        subject = {"PID": visits, "PID_indexes": visits.index, "clinical": clinical,
                   "DX_bl": diagnosis, "visit_ages": ages}
        for series, full_name, obs_name, age_name in (
            (ABETA, "ABETA_PID", "ab", "aab"),
            (PTAU, "PTAU_PID", "pt", "apt"),
            (N, "N_PID", "nn", "nnt"),
        ):
            values = series.loc[visits.index]
            present = values.notna()
            subject[full_name] = values
            subject[obs_name] = values.loc[present].to_numpy()
            subject[age_name] = ages.loc[present].to_numpy()

        if rid in fits.index:
            fit = fits.loc[rid]
            para_A, para_T, para_N = fit[param_cols].to_numpy(dtype=float).reshape(3, 3)
            subject.update(para_A=para_A, para_T=para_T, para_N=para_N,
                           para_AT=np.concatenate((para_A, para_T)),
                           lambdas=fit[lambda_cols].to_numpy(dtype=float))
        subjects[rid] = subject

    metric_columns = ["mean", "median", "std", "range", "max", "min"]
    metric_columns += ["age_" + name for name in metric_columns]
    metric_columns += ["derivative", "count"]
    matrices = [np.empty((len(df5), len(metric_columns))) for _ in range(3)]
    counts = {"CN": [], "MCI": [], "AD": []}
    for i, (_, row) in enumerate(df5.iterrows()):
        rid = row["RID"]
        if rid not in subjects:
            raise ValueError(f"RID {rid} in identifiability sheet has no PET visits")
        subject = subjects[rid]
        identifiable = row[id_cols].to_numpy(dtype=float).reshape(3, 3)
        # Missing derivative columns remain NaN, preserving the 14-column arrays.
        derivatives = row.reindex(derivative_cols).to_numpy(dtype=float)
        baseline = subject["DX_bl"]
        group = baseline if baseline in ("CN", "AD") else "MCI"
        counts[group].append(identifiable.sum())
        subject.update(hyperparams=row.copy(), identifiable=identifiable,
                       derivatives=derivatives, n_id=row["n_ID"])
        for j, (obs_name, age_name) in enumerate(
            [("ab", "aab"), ("pt", "apt"), ("nn", "nnt")]
        ):
            values = subject[obs_name]
            summary = []
            for array in (values, subject[age_name]):
                if array.size:
                    summary.extend((np.mean(array), np.median(array), np.std(array),
                                    np.ptp(array), np.max(array), np.min(array)))
                else:
                    summary.extend([np.nan] * 6)
            matrices[j][i] = [*summary, derivatives[j], len(values)]

    individual_params = {}
    if subject_params_dir is not None:
        for rid in subjects.keys() - set(df5.RID):
            path = Path(subject_params_dir) / f"{rid}_hyperparams.xlsx"
            if path.is_file():
                individual_params[rid] = pd.read_excel(path)

    return {"df0": df0, "df": df, "df4": df4, "df5": df5, "df5_raw": df5_raw, "df_fig": df_fig,
        "uq_params": uq_params, "individual_params": individual_params,
        "RID": df.RID.unique().tolist(), "RID_train": df4.RID.tolist(),
        "DX": df.DX_closest, "DX_bl": df0.DX_bl, "age": age, "age_time": age_time,
        "hippocampus": df.HIPPOCAMPUS_VOLUME, "ICV": df.ICV, "raw_ratio": raw_ratio,
        "ratio": N, "N": N, "ABETA": ABETA, "PTAU": PTAU,
        "r_lower": r_lower, "r_upper": r_upper, "AB_lower": AB_lower,
        "AB_upper": AB_upper, "T_upper": T_upper, "T_lower": T_lower,
        "sigma_A": sigma_A, "sigma_T": sigma_T, "sigma_N": sigma_N, "subjects": subjects,
        "metric_columns": metric_columns, "metric_rids": df5.RID.to_numpy(copy=True),
        "abeta_data": matrices[0], "tau_data": matrices[1], "neuro_data": matrices[2],
        "cn_rid": counts["CN"], "mci_rid": counts["MCI"], "ad_rid": counts["AD"]}
