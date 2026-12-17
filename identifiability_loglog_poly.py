#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 14:38:17 2024

@author: julietjiang
"""

'''
Posterior distribution sampling
'''

############ LOADING MODULES AND FUNCTIONS

import pandas as pd
import numpy as np
import scipy.optimize as opt
import matplotlib.pyplot as plt
from scipy.stats import chi2
import os
from scipy.interpolate import interp1d
import math
from tqdm import tqdm
import random as r
import arviz as az
from pathlib import Path
from time import perf_counter

# IMPORT DATA
from data import *
all_data = load_data()


# Source tables and parameter workbooks
df0 = all_data["df0"]          # ADNIMERGE clinical table
df = all_data["df"]            # PET and hippocampal measurements
df4 = all_data["df4"]          # Training parameter table
df5 = all_data["df5"]          # Identifiability and fitted parameters
df_fig = all_data["df_fig"]    # Identifiability colormap
uq_params = all_data["uq_params"]

# Subject IDs, diagnoses, and baseline information
RID = all_data["RID"]
RID_train = all_data["RID_train"]
DX = all_data["DX"]
DX_bl = all_data["DX_bl"]
age = all_data["age"]              # Baseline age by RID
age_time = all_data["age_time"]    # Earliest clinical exam date by RID
subjects = all_data["subjects"]

# Measurements and normalized biomarkers across all visits
hippocampus = all_data["hippocampus"]
ICV = all_data["ICV"]
raw_ratio = all_data["raw_ratio"]  # hippocampus / ICV
ratio = all_data["ratio"]          # Normalized and inverted ratio, same as N
N = all_data["N"]
ABETA = all_data["ABETA"]
PTAU = all_data["PTAU"]

# Quantiles used for normalization
r_lower, r_upper = all_data["r_lower"], all_data["r_upper"]
AB_lower, AB_upper = all_data["AB_lower"], all_data["AB_upper"]
T_upper = all_data["T_upper"]

# Summary matrices: row i corresponds to metric_rids[i]
metric_rids = all_data["metric_rids"]
metric_columns = all_data["metric_columns"]
abeta_data = all_data["abeta_data"]
tau_data = all_data["tau_data"]
neuro_data = all_data["neuro_data"]

# Each entry is a subject's number of identifiable parameters
cn_rid = all_data["cn_rid"]
mci_rid = all_data["mci_rid"]
ad_rid = all_data["ad_rid"]

#%%

import argparse

RID_user = [680]
BIO_user = [2]
sampling_only = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select subjects and biomarkers for joint MALA.")
    parser.add_argument("--RID_user", nargs="+", type=int, metavar="RID",
                        help="One or more space-separated subject RIDs.")
    parser.add_argument("--BIO_user", nargs="+", type=int, choices=[0, 1, 2],
                        help="0 amyloid, 1 tau, 2 neurodegeneration (default 2).")
    parser.add_argument("--run_uq", action="store_true",
                        help="Run uncertainty quantification analysis")
    args = parser.parse_args()
    sampling_only = args.RID_user is not None or args.BIO_user is not None
    RID_user = args.RID_user or RID_user
    BIO_user = args.BIO_user or BIO_user

#%%

############ UNCERTAINTY QUANTIFICATION

from scipy.stats import beta
import scipy.stats as stats
from pymc_functions import *
from scipy.stats import norm
from scipy.linalg import cholesky, solve
from scipy.stats import multivariate_normal
from matplotlib.ticker import ScalarFormatter

# choose scaled model for uncertainty quantification
import model as m
m.scale = True

from data import *
uq_params = load_uq_params()
all_data["uq_params"] = uq_params 

import identifiability
from identifiability import save_figure, save_plot_data

figures_dir = Path("figures_loglog_poly")
identifiability.figures_dir = figures_dir
m.scale = True

# parameters have been scaled to (0,1)
bnds = np.array(((0,1), (0,1), (0,1), 
                  (0,1), (0,1), (0,1), 
                  (0,1), (0,1), (0,1)))

all_param_names = [[r'$K_{A_{\beta}}$',r'$\lambda_{A_{\beta}}$',r'$A_0$'],[r'$K_{\tau_{\rho}}$',r'$\lambda_{\tau_{\rho}A_{\beta}}$',r'$\lambda_{\tau_{\rho}}$'],[r'$K_N$',r'$\lambda_{N\tau_{\rho}}$',r'$\lambda_N$']]

LOG_SCALE = False

def log_likelihood_MALA(x, biomarker, data, age_data, additional_params, lambda_bio):
    if biomarker == 0:
        loglik = m.para_est_obj_A(x, data, age_data, lambda_bio)
    elif biomarker == 1:
        loglik = m.para_est_obj_T(x, additional_params, data, age_data, lambda_bio)
    else:
        loglik = m.para_est_obj_N(x, additional_params, data, age_data, lambda_bio)

    return loglik/(-2)

def logpost(x, biomarker, data, age_data, additional_params, param_num, optimal_vars, scale, bnds, df5, lambda_bio):
    
    x = np.asarray(x, dtype=float).reshape(-1)
    center = optimal_vars[biomarker][param_num]

    new_params = optimal_vars[biomarker].copy()
    new_params[param_num] = x
    
    ##### Gaussian prior around optimal values
    logprior = -0.5 * np.sum((x - center) ** 2) / scale
    
    loglik = log_likelihood_MALA(new_params, biomarker, data, age_data, additional_params, lambda_bio)
        
    if not np.isfinite(loglik) or loglik > 0:
        return -np.inf
    
    return loglik + logprior

def rate_mask(biomarker, param_num):
    # A has one rate and an already log-scaled A0. T and N have two rates.
    return np.isin(param_num, [1] if biomarker == 0 else [1, 2])

def rate_mask_none(biomarker, param_num):
    return np.zeros(len(param_num), dtype=bool)

def model_coordinates(z, mask):
    x = np.array(z, dtype=float, copy=True)
    with np.errstate(over="ignore", under="ignore"):
        x[..., mask] = np.exp(x[..., mask])
    return x


def fit_transform(samples, S):
    mu = samples.mean(axis=0)
    L = np.linalg.cholesky(S)
    w = np.linalg.solve(L, (samples - mu).T).T
    # Cubic fit
    design = np.column_stack((w[:, 0]**3, w[:, 0]**2, w[:, 0], np.ones(len(w))))
    coef, _, rank, singular = np.linalg.lstsq(design, w[:, 1], rcond=None)
    if rank < 4 or singular[-1] < 1e-8 * singular[0]:
        return None

    # return mu, L, coef
    return mu, L, np.zeros(4)


def forward_transform(z, mu, L, coef):
    """Model sampling coordinates z -> whitened w -> poly residual u."""
    u = np.linalg.solve(L, (np.asarray(z) - mu).T).T
    u[..., 1] -= np.polyval(coef, u[..., 0])
    return u


def inverse_transform(u, mu, L, coef):
    """Invert the shear and whitening for a single proposal or a matrix of draws."""
    w = np.array(u, dtype=float, copy=True)
    w[..., 1] += np.polyval(coef, w[..., 0])
    return mu + w @ L.T


def MALA(num_samples, burn_in, epsilon, S, biomarker, data, bnds, param_num,
         age_data, additional_params, optimal_vars, scale, initial, p, df5, lambda_bio, transform=None):
    """Run in z for initial warmup or in u when a frozen transform is supplied."""
    mask = (rate_mask(biomarker, param_num) if LOG_SCALE else rate_mask_none(biomarker, param_num))
    state = np.asarray(initial, dtype=float).reshape(p).copy()
    A = np.linalg.cholesky(S)
    precision = np.linalg.inv(S)
    sigma2 = float(epsilon)**2

    def target(v):
        # Inverse shear has determinant 1. The fixed det(L) cancels in MH.
        log_coords = v if transform is None else inverse_transform(v, *transform)
        x = model_coordinates(log_coords, mask)
        if not np.all((x > bnds[:, 0]) & (x < bnds[:, 1])):
            return -np.inf
        lp = logpost(x, biomarker, data, age_data, additional_params,
                     param_num, optimal_vars, scale, bnds, df5, lambda_bio)
        # Preserve the prior in model coordinates. Add log |dx/dz| once.
        return float(lp) + log_coords[mask].sum()

    def drift(v, lp):
        # Differentiate the complete transformed target, including the Jacobian.
        grad = np.zeros(p)
        for i in range(p):
            h = 1e-6
            step = np.zeros(p)
            step[i] = h
            plus, minus = target(v + step), target(v - step)
            if np.isfinite(plus) and np.isfinite(minus):
                grad[i] = (plus - minus) / (2 * h)
            elif np.isfinite(plus):
                grad[i] = (plus - lp) / h
            elif np.isfinite(minus):
                grad[i] = (lp - minus) / h
        grad *= 1000.0 / max(1000.0, np.linalg.norm(grad))
        return 0.5 * sigma2 * (S @ grad)

    lp = target(state)
    if not np.isfinite(lp):
        raise ValueError("Invalid MALA start. Check model bounds and likelihood.")
    shift = drift(state, lp)
    out = np.empty((num_samples, p))
    counts = 0
    for rn in tqdm(range(burn_in + num_samples), desc="MCMC Sampling Progress"):
        noise = epsilon * (A @ np.random.normal(size=p))
        proposal = state + shift + noise
        new_lp = target(proposal)
        if np.isfinite(new_lp):
            new_shift = drift(proposal, new_lp)
            reverse = state - proposal - new_shift
            log_alpha = new_lp - lp + (noise @ precision @ noise - reverse @ precision @ reverse) / (2 * sigma2)
            if np.log1p(-np.random.random()) < log_alpha:
                state, lp, shift = proposal, new_lp, new_shift
                if rn >= burn_in:
                    counts += 1
        if rn >= burn_in:
            out[rn - burn_in] = state
    return out, counts


for folder in ("autocorrelations", "posteriors", "traces", "uncertainties"):
    (figures_dir / folder).mkdir(parents=True, exist_ok=True)

RID_iden = uq_params.index.to_numpy()

if __name__ == "__main__" and args.run_uq:
    uq_start = perf_counter()
    
    # for rid in RID_iden: 
    for rid in RID_user:
        subject_start = perf_counter()
        
        np.random.seed(42)
        print("WORKING ON SUBJECT:", rid)
        
        subject = subjects[rid]
        
        # Visit-level metadata
        PID = subject["PID"]
        PID_indexes = subject["PID_indexes"]
        clinical = subject["clinical"]
        dx_bl = subject["DX_bl"]       # This subject's baseline diagnosis
        visit_ages = subject["visit_ages"]
        
        # Full biomarker series, including visits with missing measurements
        ABETA_PID = subject["ABETA_PID"]
        PTAU_PID = subject["PTAU_PID"]
        N_PID = subject["N_PID"]
        
        # Available measurements paired with their corresponding visit ages
        ab, aab = subject["ab"], subject["aab"]   # Amyloid values and ages
        pt, apt = subject["pt"], subject["apt"]   # Tau values and ages
        nn, nnt = subject["nn"], subject["nnt"]   # Neurodegeneration values and ages
        
        # Fitted parameters and identifiability results
        hyperparams = subject["hyperparams"]
        identifiable = subject["identifiable"]
        derivatives = subject["derivatives"]
        n_id = subject["n_id"]
        para_A = subject["para_A"].copy()
        para_T = subject["para_T"].copy()
        para_N = subject["para_N"].copy()
        lambdas = list(hyperparams[4:7])
        
        # scaling parameters to be between 0 and 1
        para_A[0] /= 10
        para_T[0] /= 10
        para_N[0] /= 10
        para_A[2] = (math.log(para_A[2])+35)/33.4
        para_AT = np.concatenate((para_A, para_T))
        
        # set data, params, names
        opt_param_vals = np.array([para_A,para_T,para_N])
        all_param_names = np.array(all_param_names)
        
        # CHANGE ME, which biomarker
        # for bio in [0,1,2]:
        for bio in BIO_user:
            if bio == 0:
                data = ab
                age_data = aab
                extra = None
                color = "red"
                bio_name = "Amyloid beta"
                param_name = "A"
            elif bio == 1:
                data = pt
                age_data = apt
                extra = opt_param_vals[0]
                color = "blue"
                bio_name = "Phosphorylated Tau"
                param_name = "T"
            else:
                data = nn
                age_data = nnt
                extra = np.concatenate([opt_param_vals[0],opt_param_vals[1]])
                color = "orange"
                bio_name = "Neurodegeneration"
                param_name = "N"
            
            print("BIOMARKER: ", bio_name)
            print("=============================================")
            print("=============================================")
            
            row = uq_params.loc[rid]
        
            sampling_cols = [f"{param_name}_{key}" for key in ("num_samples", "thinning", "burn_in", "batch")]
            num_samples, thinning, burn_in, batch_size = row[sampling_cols].to_numpy(dtype=int)
            
            epsilon_cols = [f"epsilon_{param_name}{i}" for i in range(3)]
            bio_epsilon = row[epsilon_cols].to_numpy(dtype=float)
            para = np.flatnonzero(bio_epsilon)
            epsilons = bio_epsilon[para]
            
            expected = [figures_dir / folder / f"{rid}_{param_name}_{j}.{ext}" for j in para for folder in ("posteriors", "traces", "autocorrelations") for ext in ("pdf",)]
            expected.extend(figures_dir / "uncertainties" / f"{rid}_{param_name}.{ext}" for ext in ("pdf",))
            
            # Check if all figures and files exist already, if so then skip
            # if all(path.is_file() and path.stat().st_size > 0 for path in expected):
            #     print(f"Skipping {rid} {param_name}: all figures and plot data exist.")
            #     continue
                
            def plot():
                fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(5,5))
                num=0
        
                t, a_traj = m.plot_para_est_obj_A(para_A, ab, aab)
                t, t_traj = m.plot_para_est_obj_T(para_T, para_A, pt, apt)
                t, n_traj = m.plot_para_est_obj_N(para_N, para_AT, nn, nnt)
                ax = axs
                ax.plot(aab, ab, '.r', label="abeta")
                ax.plot(apt, pt, '.b', label="tau")
                ax.plot(nnt, nn, '.y', label="neurodegen")
                ax.plot(t, a_traj, '-r')
                ax.plot(t, t_traj, '-b')
                ax.plot(t, n_traj, '-y')
                ax.set_title(rid)
                
            plot()
                
            ##############################
            
            MALA_ = True
            
            # RUN MCMC
            print("total samples, thinning, burnin, warm-up batch size")
            print(num_samples, thinning, burn_in, batch_size)
            p = len(para)
            scale = 0.1 # scale used for prior
            
            # If no parameters are identifiable, move on to next subject
            if p == 0:
                print("NO IDENTIFIABLE PARAMETERS, SKIPPING TO NEXT SUBJECT")
                continue
            
            if MALA_:
                initial = opt_param_vals[bio][para].copy()
                bounds = bnds[3 * bio + para]
                p = len(para)
            
                print("Starting joint MALA on", all_param_names[bio][para])
                print("Initial:", initial)
                print("Epsilons:", epsilons)
                print("Bounds:", bounds)
                print("Data:", data, age_data)
                print("==============================")
            
                transform = None

                def run_mala(n, epsilon, S, start):
                    return MALA(
                        n, 0, epsilon, S,
                        bio, data, bounds, para,
                        age_data, extra, opt_param_vals, scale, start, p, df5, lambdas[bio],
                        transform=transform,
                    )
                print("Log scale: ", LOG_SCALE)
                mask = (rate_mask(bio, para) if LOG_SCALE else rate_mask_none(bio, para))
                if not np.all(np.isfinite(initial)):
                    raise ValueError(f"Nonfinite initial values for {rid} {param_name}")
                # Keep the original fitted prior center, even for a boundary fit.
                start = np.clip(initial, bounds[:, 0] + 1e-10, bounds[:, 1] - 1e-10)
                if np.any(start != initial):
                    print("Moved boundary start inside bounds:", start)
                start[mask] = np.log(start[mask])
                print("Log-rate indices:", para[mask])
                # Workbook steps for rates now denote SDs in log units.
                pilot_S = np.diag(epsilons ** 2)
                S = pilot_S.copy()
                epsilon = 1.0
                target_acceptance = 0.574
                pilot = []
                
                # Two-parameter fits use 20 batches in z and 10 in u.
                # Other dimensions keep the existing 30-batch log-rate sampler.
                stage_start = 0
                for batch in range(30):
                    if batch == 20 and p == 2:
                        transform = fit_transform(accumulated, S)
                        if transform is None:
                            print("Insufficient warmup variation. Continuing in log coordinates.")
                        else:
                            print("Polynomial coefficients (a, b, c, d):", transform[2])
                            start = forward_transform(start, *transform)
                            # Initialize from mapped pilot draws. Re-estimate with
                            # fresh u draws only, never pooling z and u coordinates.
                            mapped = forward_transform(accumulated, *transform)
                            pilot_S = np.eye(p)
                            S = np.cov(mapped, rowvar=False) + 0.001 * pilot_S
                            epsilon = 1.0
                            pilot = []
                            stage_start = batch
                
                    warmup, accepted = run_mala(batch_size, epsilon, S, start)
                    start = warmup[-1].copy()
                    rate = accepted / batch_size
                
                    # Update covariance using all accumulated warmup samples
                    pilot.append(warmup)
                    accumulated = np.vstack(pilot)
                    if len(accumulated) > 1:
                        S = np.atleast_2d(np.cov(accumulated, rowvar=False))
                        S += 0.001 * pilot_S
                
                    # Robbins-Monro update with diminishing adaptation
                    gamma = 1 / (batch - stage_start + 1)**0.6
                    epsilon *= np.exp(gamma * (rate - target_acceptance))
                
                    print("Batch:", batch + 1,
                        "Acceptance:", round(rate, 4),
                        "Epsilon:", round(epsilon, 6))
                
                print("Estimated S in sampling coordinates:\n", S)
                print("Tuned epsilon:", epsilon)
                print("Proposal SD in sampling coordinates:", epsilon * np.sqrt(np.diag(S)))
                
                # Freeze the map, covariance and step size throughout production.
                production_chain, accepted = run_mala(num_samples, epsilon, S, start)
                # Keep sampling_chain in the original log-rate convention for Spyder.
                sampling_chain = (production_chain if transform is None else inverse_transform(production_chain, *transform))
                full_MCMC = model_coordinates(sampling_chain, mask)
                
            
                print("Sampled parameter indices:", para)
                print("Shape of joint chain:", full_MCMC.shape)
                print("Joint acceptance rate:", accepted / len(full_MCMC))
                print("==============================")
                
                for i, j in enumerate(para):
                    name = all_param_names[bio][j]
                    trace = full_MCMC[burn_in:, i]
                    ess = float(az.ess(trace[None, :], method="mean"))
                    bulk = float(az.ess(trace[None, :], method="bulk"))
                    tail = float(az.ess(trace[None, :], method="tail"))
                    print(f"{name}: mean ESS = {ess:.1f}, bulk ESS = {bulk:.1f}, "
                          f"tail ESS = {tail:.1f}, autocorrelation time = {trace.size / ess:.1f}")
                        
                
            for i, j in enumerate(para):
                raw_trace = full_MCMC[burn_in:, i]
                trace = raw_trace[::thinning]
                filename = f"{rid}_{param_name}_{j}.pdf"
                label = all_param_names[bio][j]
        
                # Posterior histogram in the original parameter units
                if bio == 0 and j == 2:
                    plotted_trace = np.exp(trace * 33.4 - 35)
                    plotted_opt = np.exp(opt_param_vals[bio][j] * 33.4 - 35)
                elif j == 0:
                    plotted_trace = trace * 10
                    plotted_opt = opt_param_vals[bio][j] * 10
                else:
                    plotted_trace = trace
                    plotted_opt = opt_param_vals[bio][j]
        
                fig, ax = plt.subplots(figsize=(4, 4))
                density, bin_edges, _ = ax.hist(plotted_trace, bins=15, density=True, alpha=0.75)
                ax.axvline(plotted_opt, color="k", linestyle="--", linewidth=2, label="Optimized Parameter")
                ax.set_xlabel(label)
        
                formatter = ScalarFormatter(useMathText=True)
                formatter.set_scientific(True)
                formatter.set_powerlimits((-2, 2))
                ax.xaxis.set_major_formatter(formatter)
        
                save_plot_data("posteriors/data", filename, samples=plotted_trace, optimized=plotted_opt, density=density, bin_edges=bin_edges)
                save_figure(fig, "posteriors", filename)
                plt.show()
        
                # Trace plot in original parameter units
                retained_draw = np.arange(plotted_trace.size)
                
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.plot(retained_draw, plotted_trace, "k")
                ax.set_xlabel("Retained draw")
                ax.set_ylabel(label)
                
                formatter = ScalarFormatter(useMathText=True)
                formatter.set_scientific(True)
                formatter.set_powerlimits((-2, 2))
                ax.yaxis.set_major_formatter(formatter)
                
                save_plot_data("traces/data", filename, retained_draw=retained_draw, mcmc_iteration=burn_in + thinning * retained_draw, trace=plotted_trace)
                save_figure(fig, "traces", filename)
                plt.show()
        
                # Autocorrelation of the unthinned post-burn-in trace
                acf_axes = autocorrplot(raw_trace[None, :], max_lag=100, varnames=[label])
                acf_ax = np.asarray(acf_axes).flat[0]
                bars = acf_ax.patches
        
                save_plot_data("autocorrelations/data", filename,
                            lag=np.array([bar.get_x() + bar.get_width() / 2 for bar in bars]),
                            autocorrelation=np.array([bar.get_height() for bar in bars]), raw_trace=raw_trace)
                save_figure(acf_ax.figure, "autocorrelations", filename)
                plt.show()
        
            # Joint propagation of uncertainty
            joint_draws = full_MCMC[burn_in::thinning]
            opt = opt_param_vals[bio]
        
            if bio == 0:
                solve_traj = m.plot_para_est_obj_A
                args = (ab, aab)
            elif bio == 1:
                solve_traj = m.plot_para_est_obj_T
                args = (para_A, pt, apt)
            else:
                solve_traj = m.plot_para_est_obj_N
                args = (para_AT, nn, nnt)
        
            t, opt_traj = solve_traj(opt, *args)
        
            solutions = []
            for draw in joint_draws:
                temp = opt.copy()
                temp[para] = draw
                _, traj = solve_traj(temp, *args)
                solutions.append(traj)
        
            solutions = np.stack(solutions)  # (draws, ages)
            lower, upper = np.percentile(solutions, [2.5, 97.5], axis=0)
            idx = np.linspace(0, len(solutions) - 1, min(150, len(solutions)), dtype=int)
        
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.plot(t, solutions[idx].T, color=color, alpha=0.12, linewidth=0.7, rasterized=False, zorder=1)
            ax.plot(t, lower, "--", color="gray", linewidth=1.2, label="95%, pointwise")
            ax.plot(t, upper, "--", color="gray", linewidth=1.2)
            ax.plot(t, opt_traj, color="black", linewidth=1.8, label="Optimized")
            ax.scatter(age_data, data, color=color, marker="x", zorder=3, label="Data")
            ax.set_xlabel("Age (years)")
            ax.set_ylabel(bio_name)
            ax.legend(loc="upper left", frameon=False)
        
            filename = f"{rid}_{param_name}.pdf"
            save_plot_data("uncertainties/data", filename, age=t,
                        joint_draws=joint_draws,
                        parameter_indices=para,
                        solutions=solutions,
                        plotted_indices=idx,
                        optimized_trajectory=opt_traj,
                        lower_2p5=lower,
                        upper_97p5=upper,
                        observed_ages=age_data,
                        observed_values=data)
            save_figure(fig, "uncertainties", filename)
            plt.show()
        
            # Average width of the pointwise 95% interval at observed ages
            visit_idx = np.floor(age_data).astype(int)
            intervals = (upper - lower)[visit_idx]
            print("AVERAGE CI ACROSS DATA PTS: ", np.mean(intervals))
            
            # Joint posterior and geometry for two sampled parameters
            if p == 2:
                samples = full_MCMC[burn_in:].copy()
                fitted = initial.copy()
                for i, j in enumerate(para):
                    if j == 0:
                        samples[:, i] *= 10
                        fitted[i] *= 10
                    elif bio == 0 and j == 2:
                        samples[:, i] = np.exp(samples[:, i] * 33.4 - 35)
                        fitted[i] = np.exp(fitted[i] * 33.4 - 35)

                retained = samples[::thinning]
                print("Posterior correlation matrix:")
                print(np.corrcoef(retained.T))

                fig, ax = plt.subplots(figsize=(5, 4))
                sc = ax.scatter(*retained.T, c=np.arange(len(retained)), cmap="viridis", s=5, alpha=0.6)
                ax.scatter(*fitted, color="red", marker="x", s=80, label="Optimized")
                ax.set_xlabel(all_param_names[bio][para[0]])
                ax.set_ylabel(all_param_names[bio][para[1]])
                fig.colorbar(sc, ax=ax, label="Retained draw")
                ax.legend()
                fig.tight_layout()
                plt.show()

                # Compare both scales regardless of LOG_SCALE
                fig, axes = plt.subplots(2, 3, figsize=(13, 8))
                for row, chain in enumerate([samples, np.log(samples)]):
                    label = ["Original", "Log-log"][row]
                    try:
                        L = np.linalg.cholesky(np.cov(chain.T))
                    except np.linalg.LinAlgError:
                        print(f"Skipping {label} whitening: singular covariance")
                        continue
                    w1, w2 = np.linalg.solve(L, (chain - chain.mean(axis=0)).T)
                    for ax, degree, title in zip(axes[row], [0, 2, 3],
                                                 ["Whitened", "Quadratic", "Cubic"]):
                        y = w2
                        if degree:
                            y = w2 - np.polyval(np.polyfit(w1, w2, degree), w1)
                        ax.scatter(w1, y, c=np.arange(len(w1)), cmap="viridis", s=3, alpha=0.5)
                        ax.set_title(f"{label} + {title}")
                        ax.set_aspect("equal")
                fig.tight_layout()
                plt.show()
            
        subject_time = perf_counter() - subject_start
        print(f"UQ time for RID {rid}: {subject_time:.2f} seconds "
              f"({subject_time / 60:.2f} minutes)")


    uq_time = perf_counter() - uq_start
    print(f"TOTAL UQ TIME: {uq_time:.2f} seconds "
          f"({uq_time / 60:.2f} minutes, {uq_time / 3600:.2f} hours)")
    
    
        

