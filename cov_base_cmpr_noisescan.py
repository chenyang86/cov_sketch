"""
cov_base_cmpr_noisescan.py — Two-Way Scan: m × Observation Noise
==================================================================
Purpose: Show how the structured estimator's advantage over the pseudo-inverse
         baseline scales with observation noise. This is the key argument for
         why structured estimation matters in real CLO data, where bid-ask
         spreads and stale pricing introduce non-trivial measurement noise.

Two-dimensional scan:
  - m (portfolio count): 5-40, covering m << p, m = p, m > p
  - obs_noise_std       : 0.0 (clean) to 0.20 (heavy noise)

Three methods compared at each (m, noise) cell:
  1. Pseudo-inverse baseline:  Sigma_hat = W^+ S_Y (W^+)^T
  2. Diagonal baseline       :  only diag(Sigma_hat)
  3. Structured estimator    :  low-rank + sparse via CVXPY

Run:    python cov_base_cmpr_noisescan.py
Output: figs/cov_base_cmpr_noisescan_<timestamp>.png

Dependencies:
  - cov_core.py (must be in same directory)
  - numpy, matplotlib, cvxpy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
import os
import sys
from datetime import datetime
from cov_core import (
    ProgressBar,
    generate_true_covariance, generate_W,
    solve_estimator,
)

# ============================================================
# Parameters
# ============================================================

# ---- Asset space (fixed) ----
p         = 20
r         = 2
s_density = 2

signal_strength  = 5.0
eigen_decay      = 2.0
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- Observation setup ----
T      = 300
W_type = 'clo'
clo_loans_per_deal = 10
clo_overlap_rate   = 0.3

# ---- Penalty parameters for structured estimator ----
lambda_L = 0.001
lambda_S = 0.0006

# ---- Two-dimensional scan grids ----
# m grid: focus on key regions (m << p, near m=p, m > p)
m_grid = [5,6,7,8, 9,10,11,12,13,14, 15, 18, 20, 25, 30, 40]

# Observation noise grid (covers clean to heavy)
# 0.00 = noiseless (oracle case)
# 0.05 = mild noise (high-liquidity AAA tranches)
# 0.10 = moderate noise (mezzanine tranches; CLO baseline)
# 0.15 = high noise (less liquid tranches)
# 0.20 = heavy noise (equity tranches / stress test)
noise_grid = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20]

# ---- Trials per cell ----
n_trials = 16

# ---- Other ----
seed = 42

# ---- Output directory ----
output_dir  = 'figs'
os.makedirs(output_dir, exist_ok=True)
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = os.path.join(output_dir,
                            f'cov_base_cmpr_noisescan_{_timestamp}.png')

# ============================================================
np.random.seed(seed)

print(f"\n{'='*60}")
print(f"cov_base_cmpr_noisescan.py — Two-Way Scan (m x noise)")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  m grid    : {m_grid}     ({len(m_grid)} values)")
print(f"  noise grid: {noise_grid}  ({len(noise_grid)} values)")
print(f"  n_trials per cell: {n_trials}")
print(f"  Total cells: {len(m_grid) * len(noise_grid)} "
      f"= {len(m_grid) * len(noise_grid) * n_trials} runs")
print(f"{'='*60}\n")


# ============================================================
# Helper functions
# ============================================================

def generate_noisy_observations(Sigma_star, W, T, obs_noise_std, seed=None):
    """
    Y_t = W X_t + xi_t,  xi_t ~ N(0, obs_noise_std^2 * I_m)
    Returns: S_Y_obs (m, m sample covariance of noisy Y)
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    p   = Sigma_star.shape[0]
    m   = W.shape[0]

    L_chol  = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p))
    X       = L_chol @ rng.randn(p, T)
    Y_clean = W @ X

    if obs_noise_std > 0:
        xi    = obs_noise_std * rng.randn(m, T)
        Y_obs = Y_clean + xi
    else:
        Y_obs = Y_clean

    Yc      = Y_obs - Y_obs.mean(axis=1, keepdims=True)
    S_Y_obs = (Yc @ Yc.T) / T
    return S_Y_obs


def solve_pinv_baseline(S_Y, W):
    W_pinv = np.linalg.pinv(W)
    return W_pinv @ S_Y @ W_pinv.T


def solve_diagonal_baseline(S_Y, W):
    W_pinv     = np.linalg.pinv(W)
    Sigma_full = W_pinv @ S_Y @ W_pinv.T
    return np.diag(np.diag(Sigma_full))


# ============================================================
# Generate true Sigma* (fixed throughout)
# ============================================================

print("Generating true Sigma*...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)
Sigma_star_norm = np.linalg.norm(Sigma_star, 'fro')
print(f"  ||Sigma*||_F = {Sigma_star_norm:.4f}\n")


# ============================================================
# Two-dimensional scan
# ============================================================

total_tasks = len(m_grid) * len(noise_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='Noise scan')
results     = []
count       = 0

for m in m_grid:
    for noise_std in noise_grid:
        for trial in range(n_trials):
            count += 1
            trial_seed = seed + count * 97
            bar.update(count, suffix=f'm={m}, noise={noise_std:.3f}, '
                                       f'trial={trial+1}/{n_trials}')

            try:
                W = generate_W(m, p, W_type, clo_loans_per_deal,
                               clo_overlap_rate, seed=trial_seed,
                               verbose=False)

                S_Y = generate_noisy_observations(
                    Sigma_star, W, T, noise_std, seed=trial_seed+1)

                # Method 1: pinv baseline
                try:
                    Sigma_pinv = solve_pinv_baseline(S_Y, W)
                    err_pinv   = (np.linalg.norm(Sigma_pinv - Sigma_star, 'fro')
                                  / Sigma_star_norm)
                except Exception:
                    err_pinv = np.nan

                # Method 2: diagonal baseline
                try:
                    Sigma_diag = solve_diagonal_baseline(S_Y, W)
                    err_diag   = (np.linalg.norm(Sigma_diag - Sigma_star, 'fro')
                                  / Sigma_star_norm)
                except Exception:
                    err_diag = np.nan

                # Method 3: structured estimator
                L_hat, S_hat, Sigma_struct, status = solve_estimator(
                    S_Y, W, lambda_L, lambda_S, verbose=False)
                if Sigma_struct is not None:
                    err_struct = (np.linalg.norm(Sigma_struct - Sigma_star, 'fro')
                                  / Sigma_star_norm)
                else:
                    err_struct = np.nan

                results.append({
                    'm'         : m,
                    'noise_std' : noise_std,
                    'trial'     : trial,
                    'err_pinv'  : err_pinv,
                    'err_diag'  : err_diag,
                    'err_struct': err_struct,
                })

            except Exception as e:
                sys.stdout.write(f"\n  [skip] m={m} noise={noise_std} "
                                  f"trial={trial+1}: {e}\n")
                sys.stdout.flush()

bar.done()


# ============================================================
# Aggregate results into matrices
# ============================================================

def matrix_mean(metric):
    """Build (n_noise, n_m) matrix of mean values"""
    M = np.full((len(noise_grid), len(m_grid)), np.nan)
    for i, noise_std in enumerate(noise_grid):
        for j, m in enumerate(m_grid):
            vs = [r_[metric] for r_ in results
                  if r_['m'] == m and r_['noise_std'] == noise_std
                  and not np.isnan(r_.get(metric, np.nan))]
            if vs:
                M[i, j] = np.mean(vs)
    return M

mat_pinv   = matrix_mean('err_pinv')
mat_diag   = matrix_mean('err_diag')
mat_struct = matrix_mean('err_struct')

# Compute advantage ratios (>1 means structured wins)
ratio_pinv_to_struct = mat_pinv / mat_struct
ratio_diag_to_struct = mat_diag / mat_struct


# ============================================================
# Terminal summary
# ============================================================

print(f"\n{'='*90}")
print(f"err_struct (structured estimator) by m and noise")
print(f"{'='*90}")
print(f"{'noise/m':>10}", end='')
for m in m_grid:
    print(f"{m:>10d}", end='')
print()
print('-' * 90)
for i, noise_std in enumerate(noise_grid):
    print(f"{noise_std:>10.3f}", end='')
    for j in range(len(m_grid)):
        print(f"{mat_struct[i, j]:>10.4f}", end='')
    print()

print(f"\n{'='*90}")
print(f"err_pinv / err_struct  (>1 means structured wins; large = bigger advantage)")
print(f"{'='*90}")
print(f"{'noise/m':>10}", end='')
for m in m_grid:
    print(f"{m:>10d}", end='')
print()
print('-' * 90)
for i, noise_std in enumerate(noise_grid):
    print(f"{noise_std:>10.3f}", end='')
    for j in range(len(m_grid)):
        v = ratio_pinv_to_struct[i, j]
        if np.isnan(v):
            print(f"{'NaN':>10}", end='')
        elif v > 100:
            print(f"{v:>10.0f}", end='')
        else:
            print(f"{v:>10.2f}", end='')
    print()


# ============================================================
# Visualization
# ============================================================

fig = plt.figure(figsize=(18, 11))
fig.suptitle(f'm x Noise Scan — Structured Estimator Advantage  '
             f'(p={p}, r={r}, s={s_density}, T={T})',
             fontsize=14, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)


# ---- Heatmap: structured estimator error ----
ax1 = fig.add_subplot(gs[0, 0])
im1 = ax1.imshow(mat_struct, aspect='auto', cmap='YlGnBu',
                  origin='lower', interpolation='nearest')
ax1.set_xticks(range(len(m_grid)))
ax1.set_xticklabels(m_grid)
ax1.set_yticks(range(len(noise_grid)))
ax1.set_yticklabels([f'{n:.3f}' for n in noise_grid])
ax1.set_xlabel('m (number of portfolios)', fontsize=11)
ax1.set_ylabel('Observation noise std', fontsize=11)
ax1.set_title('Error: Structured Estimator', fontsize=11)
# Annotate cells
for i in range(len(noise_grid)):
    for j in range(len(m_grid)):
        v = mat_struct[i, j]
        if not np.isnan(v):
            ax1.text(j, i, f'{v:.2f}', ha='center', va='center',
                     fontsize=8, color='black' if v < 0.6 else 'white')
plt.colorbar(im1, ax=ax1, fraction=0.046)


# ---- Heatmap: pinv baseline error (log scale) ----
ax2 = fig.add_subplot(gs[0, 1])
mat_pinv_clip = np.clip(mat_pinv, 0.1, 1000)   # clip for log display
im2 = ax2.imshow(mat_pinv_clip, aspect='auto', cmap='YlOrRd',
                  origin='lower', interpolation='nearest',
                  norm=LogNorm(vmin=0.1, vmax=1000))
ax2.set_xticks(range(len(m_grid)))
ax2.set_xticklabels(m_grid)
ax2.set_yticks(range(len(noise_grid)))
ax2.set_yticklabels([f'{n:.3f}' for n in noise_grid])
ax2.set_xlabel('m', fontsize=11)
ax2.set_ylabel('Observation noise std', fontsize=11)
ax2.set_title('Error: Pseudo-Inverse Baseline (log scale)', fontsize=11)
for i in range(len(noise_grid)):
    for j in range(len(m_grid)):
        v = mat_pinv[i, j]
        if not np.isnan(v):
            label = f'{v:.1f}' if v < 100 else f'{v:.0f}'
            ax2.text(j, i, label, ha='center', va='center',
                     fontsize=8, color='black' if v < 5 else 'white')
plt.colorbar(im2, ax=ax2, fraction=0.046)


# ---- Heatmap: ratio (pinv / struct) ----
ax3 = fig.add_subplot(gs[0, 2])
ratio_clip = np.clip(ratio_pinv_to_struct, 0.5, 1000)
im3 = ax3.imshow(ratio_clip, aspect='auto', cmap='RdYlGn',
                  origin='lower', interpolation='nearest',
                  norm=LogNorm(vmin=0.5, vmax=1000))
ax3.set_xticks(range(len(m_grid)))
ax3.set_xticklabels(m_grid)
ax3.set_yticks(range(len(noise_grid)))
ax3.set_yticklabels([f'{n:.3f}' for n in noise_grid])
ax3.set_xlabel('m', fontsize=11)
ax3.set_ylabel('Observation noise std', fontsize=11)
ax3.set_title('Advantage: err_pinv / err_struct  (log scale)\n'
              '>1 (green) = structured wins', fontsize=11)
for i in range(len(noise_grid)):
    for j in range(len(m_grid)):
        v = ratio_pinv_to_struct[i, j]
        if not np.isnan(v):
            label = f'{v:.1f}' if v < 100 else f'{v:.0f}'
            ax3.text(j, i, label, ha='center', va='center',
                     fontsize=8, color='black')
plt.colorbar(im3, ax=ax3, fraction=0.046)


# ---- Line plot: error vs noise (for selected m values) ----
ax4 = fig.add_subplot(gs[1, 0])
selected_m_for_lineplot = [m for m in [8, 15, 20, 30] if m in m_grid]
colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
for m, c in zip(selected_m_for_lineplot, colors):
    j = m_grid.index(m)
    pinv_line   = mat_pinv[:, j]
    struct_line = mat_struct[:, j]
    ax4.plot(noise_grid, pinv_line, 'o-', color=c, linewidth=2,
             label=f'pinv, m={m}', alpha=0.7)
    ax4.plot(noise_grid, struct_line, 's--', color=c, linewidth=2,
             label=f'struct, m={m}', markerfacecolor='white')
ax4.set_xlabel('Observation noise std', fontsize=11)
ax4.set_ylabel('Relative Frobenius Error', fontsize=11)
ax4.set_yscale('log')
ax4.set_title('Error vs. Noise (selected m values)', fontsize=11)
ax4.legend(fontsize=8, ncol=2, loc='best')
ax4.grid(True, alpha=0.3, which='both')


# ---- Line plot: ratio vs noise (for selected m) ----
ax5 = fig.add_subplot(gs[1, 1])
for m, c in zip(selected_m_for_lineplot, colors):
    j = m_grid.index(m)
    ratio_line = ratio_pinv_to_struct[:, j]
    ax5.plot(noise_grid, ratio_line, 'o-', color=c, linewidth=2,
             label=f'm={m}', markersize=7)
ax5.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5,
            label='Equal performance')
ax5.set_xlabel('Observation noise std', fontsize=11)
ax5.set_ylabel('err_pinv / err_struct', fontsize=11)
ax5.set_yscale('log')
ax5.set_title('Structured Advantage Grows with Noise\n'
              '(by m value)', fontsize=11)
ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3, which='both')


# ---- Line plot: error vs m (for selected noise levels) ----
ax6 = fig.add_subplot(gs[1, 2])
selected_noise_for_lineplot = [0.0, 0.05, 0.10, 0.20]
selected_noise_for_lineplot = [n for n in selected_noise_for_lineplot
                                if n in noise_grid]
colors_n = ['#1B5E20', '#2196F3', '#FF9800', '#B71C1C']
for noise, c in zip(selected_noise_for_lineplot, colors_n):
    i = noise_grid.index(noise)
    pinv_line   = mat_pinv[i, :]
    struct_line = mat_struct[i, :]
    ax6.plot(m_grid, pinv_line, 'o-', color=c, linewidth=2,
             label=f'pinv, noise={noise}', alpha=0.7)
    ax6.plot(m_grid, struct_line, 's--', color=c, linewidth=2,
             label=f'struct, noise={noise}', markerfacecolor='white')
ax6.axvline(x=p, color='red', linestyle=':', alpha=0.5)
ax6.set_xlabel('m', fontsize=11)
ax6.set_ylabel('Relative Frobenius Error', fontsize=11)
ax6.set_yscale('log')
ax6.set_title('Error vs. m (selected noise levels)', fontsize=11)
ax6.legend(fontsize=8, ncol=2, loc='best')
ax6.grid(True, alpha=0.3, which='both')


plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nFigure saved: {output_path}")
print(f"\n{'='*60}\ncov_base_cmpr_noisescan.py done\n{'='*60}")
