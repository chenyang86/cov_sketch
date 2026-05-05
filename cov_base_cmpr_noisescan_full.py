"""
cov_base_cmpr_noisescan_full.py — Full-Scale m x Noise Scan with Three-Way Comparison
========================================================================================

Purpose
-------
Two-dimensional scan over (m, observation noise) at full scale (p=50), comparing
three covariance estimators on a single shared scan:
    1. Pseudo-inverse baseline:  Sigma_hat = W^+ S_Y (W^+)^T
    2. Diagonal-only baseline:   diag(W^+ S_Y (W^+)^T)
    3. Structured estimator:     low-rank + sparse via CVXPY (this paper)

Outputs
-------
Two publication-quality figures from a single scan:

    figs/cov_m_noise_heatmap_full.png    -- Experiment 2 in the paper
        m x noise heatmap of the structured estimator alone.
        Diverging colormap centered at the recovery-quality threshold (0.5),
        with explicit threshold contour line and gray reference contours
        at 0.3 and 0.7. Right-axis labels link each noise level to its
        empirical asset-class benchmark (Table 2 in the paper).

    figs/cov_baseline_cmpr_full.png      -- Experiment 3 in the paper
        Three-method side-by-side comparison.
        Top row : 3 heatmaps with the same diverging colormap.
        Bottom row : (D) error vs. m at noise = 0.10 (CLO mezz level),
                     (E) error vs. noise at over-identified m,
                     (F) advantage ratio (pinv / structured) on log scale.

Run
---
    python cov_base_cmpr_noisescan_full.py

Dependencies
------------
    cov_core.py (must be in the same directory)
    numpy, scipy, matplotlib, cvxpy

Estimated runtime
-----------------
At full scale (p=50, 12 m values, 9 noise levels, 20 trials per cell, 3 methods),
expect 1-3 hours on a modern laptop. To shorten for testing, reduce n_trials to 8.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, LogNorm
import os
import sys
from datetime import datetime

from cov_core import (
    ProgressBar,
    generate_true_covariance, generate_W,
    solve_estimator,
)

# ============================================================
# Parameters -- FULL SCALE (matching cov_m_scan_full.py)
# ============================================================

# ---- Asset space (full scale) ----
p         = 50
r         = 2
s_density = 2

signal_strength  = 5.0
eigen_decay      = 2.0
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- Observation setup ----
T      = 300
W_type = 'clo'
clo_loans_per_deal = 25      # larger pool to match p=50
clo_overlap_rate   = 0.3

# ---- Penalty parameters for structured estimator ----
# Theoretical ratio lambda_S / lambda_L ~ 1/sqrt(p) ~ 0.14 for p=50;
# absolute scale calibrated by previous lambda scan experiments.
lambda_L = 0.001
lambda_S = 0.0006

# ---- Two-dimensional scan grids ----
# m grid spans deeply underdetermined (m << p) to over-identified (m > p).
m_grid = [10, 12, 15, 18, 22, 26, 30, 35, 40, 50, 60, 70]

# Noise grid spans the empirical benchmarks (paper Table 2):
#   0.000  -- noiseless (oracle case)
#   0.025  -- very low (liquid ETFs)
#   0.050  -- low (CLO IG tranches)
#   0.075  -- moderate-low (CLO senior mezz)
#   0.100  -- moderate (CLO mezz / FOF returns)
#   0.150  -- moderate-high (CLO mezz wide spreads)
#   0.200  -- high (CLO equity tranches)
#   0.300  -- very high (PE NAV proxies)
#   0.400  -- extreme (stale appraisals)
noise_grid = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40]

# Asset-class benchmark labels for the right axis of Figure 1
benchmark_labels = ['oracle', 'ETF',  'CLO IG', 'CLO sr-mezz', 'CLO mezz/FOF',
                    'CLO mezz wide', 'CLO equity', 'PE NAV', 'PE stale']

# ---- Trials per cell -- full version uses 20 ----
n_trials = 20

# ---- Recovery-quality threshold ----
# Below 0.5  : meaningful recovery
# Above 0.5  : noise-dominated; not operationally useful
recovery_threshold = 0.5

# ---- Random seed ----
seed = 42

# ---- Output paths ----
output_dir = 'figs'
os.makedirs(output_dir, exist_ok=True)

fig_exp2_path = os.path.join(output_dir, 'cov_m_noise_heatmap_full.png')
fig_exp3_path = os.path.join(output_dir, 'cov_baseline_cmpr_full.png')

# Optional: save raw scan data for later replotting
data_path = os.path.join(output_dir, 'cov_base_cmpr_noisescan_full_data.npz')

# ============================================================
np.random.seed(seed)

print(f"\n{'='*72}")
print(f"cov_base_cmpr_noisescan_full.py -- Full-Scale 2D Scan")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  m grid    : {m_grid}  ({len(m_grid)} values)")
print(f"  noise grid: {noise_grid}  ({len(noise_grid)} values)")
print(f"  n_trials  : {n_trials} per cell")
print(f"  total cells: {len(m_grid) * len(noise_grid)}")
print(f"  total estimator solves: {len(m_grid) * len(noise_grid) * n_trials * 3}")
print(f"  recovery threshold: rel. Frob err = {recovery_threshold}")
print(f"{'='*72}\n")


# ============================================================
# Helper functions
# ============================================================

def generate_noisy_observations(Sigma_star, W, T, obs_noise_std, seed=None):
    """
    Y_t = W X_t + xi_t,  xi_t ~ N(0, obs_noise_std^2 * I_m)
    Returns the m x m sample covariance of the noisy observations Y.
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    p_local = Sigma_star.shape[0]
    m       = W.shape[0]

    L_chol  = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p_local))
    X       = L_chol @ rng.randn(p_local, T)
    Y_clean = W @ X
    Y_obs   = (Y_clean + obs_noise_std * rng.randn(m, T)
               if obs_noise_std > 0 else Y_clean)

    Yc = Y_obs - Y_obs.mean(axis=1, keepdims=True)
    return (Yc @ Yc.T) / T


def solve_pinv_baseline(S_Y, W):
    """Sigma_hat = W^+ S_Y (W^+)^T."""
    W_pinv = np.linalg.pinv(W)
    return W_pinv @ S_Y @ W_pinv.T


def solve_diagonal_baseline(S_Y, W):
    """Diagonal of pinv reconstruction; no off-diagonal info recovered."""
    Sigma_full = solve_pinv_baseline(S_Y, W)
    return np.diag(np.diag(Sigma_full))


# ============================================================
# Generate true Sigma* (fixed throughout scan)
# ============================================================

print("Generating true Sigma*...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)

Sigma_star_norm = np.linalg.norm(Sigma_star, 'fro')
L_star_norm     = np.linalg.norm(L_star,     'fro')
S_star_norm     = np.linalg.norm(S_star,     'fro')
print(f"  ||Sigma*||_F = {Sigma_star_norm:.4f}")
print(f"  ||L*||_F     = {L_star_norm:.4f}")
print(f"  ||S*||_F     = {S_star_norm:.4f}\n")


# ============================================================
# Two-dimensional scan with three methods per cell
# ============================================================

total_tasks = len(m_grid) * len(noise_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='2D scan')
results     = []
count       = 0

for m in m_grid:
    for noise_std in noise_grid:
        for trial in range(n_trials):
            count       += 1
            trial_seed   = seed + count * 97
            bar.update(count, suffix=f'm={m}, noise={noise_std:.3f}, trial={trial+1}')

            try:
                W   = generate_W(m, p, W_type, clo_loans_per_deal,
                                 clo_overlap_rate, seed=trial_seed,
                                 verbose=False)
                S_Y = generate_noisy_observations(
                    Sigma_star, W, T, noise_std, seed=trial_seed + 1)

                # --- Method 1: pseudo-inverse baseline ---
                try:
                    err_pinv = (np.linalg.norm(
                        solve_pinv_baseline(S_Y, W) - Sigma_star, 'fro')
                                / Sigma_star_norm)
                except Exception:
                    err_pinv = np.nan

                # --- Method 2: diagonal baseline ---
                try:
                    err_diag = (np.linalg.norm(
                        solve_diagonal_baseline(S_Y, W) - Sigma_star, 'fro')
                                / Sigma_star_norm)
                except Exception:
                    err_diag = np.nan

                # --- Method 3: structured estimator (this paper) ---
                _, _, Sigma_struct, _ = solve_estimator(
                    S_Y, W, lambda_L, lambda_S, verbose=False)
                err_struct = (np.linalg.norm(Sigma_struct - Sigma_star, 'fro')
                              / Sigma_star_norm) if Sigma_struct is not None else np.nan

                results.append({
                    'm'         : m,
                    'noise_std' : noise_std,
                    'trial'     : trial,
                    'err_pinv'  : err_pinv,
                    'err_diag'  : err_diag,
                    'err_struct': err_struct,
                })

            except Exception as e:
                sys.stdout.write(
                    f"\n  [skip] m={m} noise={noise_std} trial={trial}: {e}\n")
                sys.stdout.flush()

bar.done()


# ============================================================
# Aggregate into matrices (rows = noise, cols = m)
# ============================================================

def matrix_mean(metric):
    """Build (n_noise, n_m) matrix of mean values across trials."""
    M = np.full((len(noise_grid), len(m_grid)), np.nan)
    for i, n_ in enumerate(noise_grid):
        for j, m_ in enumerate(m_grid):
            vs = [r[metric] for r in results
                  if r['m'] == m_ and r['noise_std'] == n_
                  and not np.isnan(r.get(metric, np.nan))]
            if vs:
                M[i, j] = np.mean(vs)
    return M


mat_pinv   = matrix_mean('err_pinv')
mat_diag   = matrix_mean('err_diag')
mat_struct = matrix_mean('err_struct')

# Advantage ratios (>1 means structured wins)
ratio_pinv_struct = mat_pinv / mat_struct
ratio_diag_struct = mat_diag / mat_struct

# Save raw scan data
np.savez(data_path,
         m_grid=np.array(m_grid),
         noise_grid=np.array(noise_grid),
         mat_pinv=mat_pinv,
         mat_diag=mat_diag,
         mat_struct=mat_struct,
         ratio_pinv_struct=ratio_pinv_struct,
         ratio_diag_struct=ratio_diag_struct,
         p=p, r=r, s_density=s_density, T=T, n_trials=n_trials)
print(f"Raw scan data saved: {data_path}")


# ============================================================
# Terminal summary
# ============================================================

def print_matrix(M, label, fmt='{:>8.3f}'):
    print(f"\n{label}")
    print(f"{'noise/m':>10}", end='')
    for m_ in m_grid:
        print(f"{m_:>8d}", end='')
    print()
    print('-' * (10 + 8 * len(m_grid)))
    for i, n_ in enumerate(noise_grid):
        print(f"{n_:>10.3f}", end='')
        for j in range(len(m_grid)):
            v = M[i, j]
            print(f"{'NaN':>8}" if np.isnan(v) else fmt.format(v), end='')
        print()


print_matrix(mat_struct, 'Mean err -- structured estimator')
print_matrix(mat_pinv,   'Mean err -- pseudo-inverse baseline')
print_matrix(mat_diag,   'Mean err -- diagonal baseline')


# ============================================================
# FIGURE 1 (Experiment 2): m x noise heatmap, structured estimator only
# Diverging colormap centered at threshold; explicit contour at threshold
# ============================================================

print(f"\nGenerating Figure 1 (Experiment 2): {fig_exp2_path}")

fig1 = plt.figure(figsize=(12, 7.2))
ax = fig1.add_subplot(111)

# Diverging colormap centered at the recovery threshold
err_max  = max(2.0, np.nanmax(mat_struct) * 1.05)
norm_div = TwoSlopeNorm(vmin=0.0, vcenter=recovery_threshold, vmax=err_max)
cmap     = plt.cm.RdYlGn_r   # green = good (low err), red = bad (high err)

mat_struct_clipped = np.clip(mat_struct, 0, err_max)

im = ax.imshow(mat_struct_clipped, aspect='auto', cmap=cmap, norm=norm_div,
               origin='lower', interpolation='nearest')

# Threshold contour (bold black) + reference contours at 0.3 and 0.7 (dashed gray)
X, Y = np.meshgrid(np.arange(len(m_grid)), np.arange(len(noise_grid)))
contour_main = ax.contour(X, Y, mat_struct_clipped,
                          levels=[recovery_threshold],
                          colors='black', linewidths=2.6, linestyles='-')
ax.clabel(contour_main, inline=True, fontsize=10,
          fmt={recovery_threshold: f'threshold = {recovery_threshold}'})

ax.contour(X, Y, mat_struct_clipped, levels=[0.3, 0.7],
           colors='gray', linewidths=1.0, linestyles='--', alpha=0.65)

# Annotate cell values
for i in range(len(noise_grid)):
    for j in range(len(m_grid)):
        v = mat_struct[i, j]
        if not np.isnan(v):
            color = 'white' if (v < 0.20 or v > 1.30) else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')

# Axes
ax.set_xticks(range(len(m_grid))); ax.set_xticklabels(m_grid, fontsize=10)
ax.set_yticks(range(len(noise_grid)))
ax.set_yticklabels([f'{n_:.3f}' for n_ in noise_grid], fontsize=10)
ax.set_xlabel(r'$m$ (number of observed portfolios)', fontsize=12)
ax.set_ylabel(r'Observation noise std $\sigma_\xi$',  fontsize=12)

# Right-side asset-class benchmarks
ax_right = ax.twinx()
ax_right.set_ylim(ax.get_ylim())
ax_right.set_yticks(range(len(noise_grid)))
ax_right.set_yticklabels(benchmark_labels, fontsize=8.5, color='dimgray')
ax_right.tick_params(axis='y', length=0)

# Reference vline at m = p
if p in m_grid:
    j_p = m_grid.index(p)
    ax.axvline(x=j_p, color='blue', linestyle=':', linewidth=1.5, alpha=0.6)
    ax.text(j_p, len(noise_grid) - 0.4, f' m = p = {p}',
            ha='left', fontsize=9, color='blue')

ax.set_title(f'Recovery Quality of Structured Estimator over $(m, \\sigma_\\xi)$\n'
             f'(p={p}, r={r}, s={s_density}, T={T}; '
             f'green = useful recovery, red = noise-dominated)',
             fontsize=12, pad=12)

cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.12)
cbar.set_label('Relative Frobenius Error', fontsize=11)
cbar.ax.axhline(y=recovery_threshold, color='black', linewidth=2)

plt.tight_layout()
plt.savefig(fig_exp2_path, dpi=160, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print(f"  Figure 1 saved: {fig_exp2_path}")


# ============================================================
# FIGURE 2 (Experiment 3): three-method baseline comparison
# ============================================================

print(f"\nGenerating Figure 2 (Experiment 3): {fig_exp3_path}")

fig2 = plt.figure(figsize=(18, 12))
gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.48, wspace=0.34,
                        height_ratios=[1.0, 0.85])

fig2.suptitle(f'Three-Method Comparison: Structural Assumption Validates Itself\n'
              f'(p={p}, r={r}, s={s_density}, T={T})',
              fontsize=14, fontweight='bold', y=0.995)

err_cap = 2.0   # display cap

# ---- Top row: three heatmaps (same diverging scale) ----
heatmap_data = [
    (mat_struct, 'Structured Estimator (this paper)',  'A'),
    (mat_diag,   'Diagonal-Only Baseline',              'B'),
    (mat_pinv,   'Pseudo-Inverse Baseline',             'C'),
]

for col, (mat, title, panel) in enumerate(heatmap_data):
    ax = fig2.add_subplot(gs2[0, col])
    mat_clip = np.clip(mat, 0, err_cap)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=recovery_threshold, vmax=err_cap)
    im = ax.imshow(mat_clip, aspect='auto', cmap='RdYlGn_r', norm=norm,
                   origin='lower', interpolation='nearest')

    # Threshold contour
    X, Y = np.meshgrid(np.arange(len(m_grid)), np.arange(len(noise_grid)))
    ax.contour(X, Y, mat_clip, levels=[recovery_threshold],
               colors='black', linewidths=2.0, linestyles='-')

    # Cell annotations
    for i in range(len(noise_grid)):
        for j in range(len(m_grid)):
            v = mat[i, j]
            if not np.isnan(v):
                if   v >= 100: label = f'{v:.0f}'
                elif v >= 10:  label = f'{v:.1f}'
                else:          label = f'{v:.2f}'
                color = 'white' if (mat_clip[i, j] < 0.20 or mat_clip[i, j] > 1.55) else 'black'
                ax.text(j, i, label, ha='center', va='center',
                        fontsize=7.5, color=color)

    ax.set_xticks(range(len(m_grid))); ax.set_xticklabels(m_grid, fontsize=9)
    ax.set_yticks(range(len(noise_grid)))
    ax.set_yticklabels([f'{n_:.3f}' for n_ in noise_grid], fontsize=9)
    ax.set_xlabel('m', fontsize=11)
    if col == 0:
        ax.set_ylabel(r'$\sigma_\xi$', fontsize=11)
    ax.set_title(f'({panel}) {title}', fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046)

# ---- Bottom row left (D): error vs m at sigma_xi = 0.10 (CLO mezz / FOF) ----
ax_D = fig2.add_subplot(gs2[1, 0])
i_n = noise_grid.index(0.10) if 0.10 in noise_grid else 0
ax_D.plot(m_grid, mat_struct[i_n, :], 'o-', color='#1B5E20',
          linewidth=2.4, markersize=8, label='Structured (this paper)')
ax_D.plot(m_grid, mat_diag[i_n, :],   's-', color='#FF8F00',
          linewidth=2.4, markersize=8, label='Diagonal baseline')
ax_D.plot(m_grid, mat_pinv[i_n, :],   '^-', color='#B71C1C',
          linewidth=2.4, markersize=8, label='Pseudo-inverse')
ax_D.axhline(y=recovery_threshold, color='black', linestyle='--',
             linewidth=1.0, alpha=0.55, label=f'Threshold = {recovery_threshold}')
ax_D.axvline(x=p, color='blue', linestyle=':', linewidth=1.0, alpha=0.55,
             label=f'm = p = {p}')
ax_D.set_yscale('log')
ax_D.set_xlabel('m', fontsize=11)
ax_D.set_ylabel('Relative Frobenius Error (log scale)', fontsize=11)
ax_D.set_title(f'(D) Error vs. m at $\\sigma_\\xi = {noise_grid[i_n]}$\n'
               f'(CLO mezz / FOF noise level)', fontsize=11)
ax_D.legend(fontsize=9, loc='best'); ax_D.grid(True, alpha=0.3, which='both')

# ---- Bottom row middle (E): error vs noise at over-identified m ----
ax_E = fig2.add_subplot(gs2[1, 1])
m_target = next((m_ for m_ in [60, 50, 40, 35] if m_ in m_grid), m_grid[-1])
j_m = m_grid.index(m_target)
ax_E.plot(noise_grid, mat_struct[:, j_m], 'o-', color='#1B5E20',
          linewidth=2.4, markersize=8, label='Structured')
ax_E.plot(noise_grid, mat_diag[:, j_m],   's-', color='#FF8F00',
          linewidth=2.4, markersize=8, label='Diagonal baseline')
ax_E.plot(noise_grid, mat_pinv[:, j_m],   '^-', color='#B71C1C',
          linewidth=2.4, markersize=8, label='Pseudo-inverse')
ax_E.axhline(y=recovery_threshold, color='black', linestyle='--',
             linewidth=1.0, alpha=0.55, label=f'Threshold = {recovery_threshold}')
ax_E.set_yscale('log')
ax_E.set_xlabel(r'Observation noise std $\sigma_\xi$', fontsize=11)
ax_E.set_ylabel('Relative Frobenius Error (log scale)', fontsize=11)
ax_E.set_title(f'(E) Error vs. noise at m = {m_target}\n(over-identified)',
               fontsize=11)
ax_E.legend(fontsize=9, loc='best'); ax_E.grid(True, alpha=0.3, which='both')

# ---- Bottom row right (F): structured-vs-pinv advantage ratio ----
ax_F = fig2.add_subplot(gs2[1, 2])
ratio_clip = np.clip(ratio_pinv_struct, 0.5, 1000)
norm_ratio = LogNorm(vmin=0.5, vmax=1000)
im_F = ax_F.imshow(ratio_clip, aspect='auto', cmap='Greens',
                   norm=norm_ratio, origin='lower', interpolation='nearest')

# Annotate ratios
for i in range(len(noise_grid)):
    for j in range(len(m_grid)):
        v = ratio_pinv_struct[i, j]
        if not np.isnan(v):
            if   v >= 100: label = f'{v:.0f}x'
            elif v >= 10:  label = f'{v:.0f}x'
            else:          label = f'{v:.1f}x'
            color = 'white' if v > 100 else 'black'
            ax_F.text(j, i, label, ha='center', va='center',
                      fontsize=7.5, color=color)

ax_F.set_xticks(range(len(m_grid))); ax_F.set_xticklabels(m_grid, fontsize=9)
ax_F.set_yticks(range(len(noise_grid)))
ax_F.set_yticklabels([f'{n_:.3f}' for n_ in noise_grid], fontsize=9)
ax_F.set_xlabel('m', fontsize=11)
ax_F.set_ylabel(r'$\sigma_\xi$', fontsize=11)
ax_F.set_title('(F) Structured-vs-pinv Advantage:\n'
               r'$\|\hat\Sigma^{\mathrm{pinv}} - \Sigma^*\|_F \, / \, '
               r'\|\hat\Sigma^{\mathrm{struct}} - \Sigma^*\|_F$ (log scale)',
               fontsize=11)
plt.colorbar(im_F, ax=ax_F, fraction=0.046)

plt.savefig(fig_exp3_path, dpi=160, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print(f"  Figure 2 saved: {fig_exp3_path}")

print(f"\n{'='*72}\ncov_base_cmpr_noisescan_full.py done\n{'='*72}\n")
