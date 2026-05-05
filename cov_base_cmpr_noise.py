"""
cov_baseline_comparison.py — Baseline Comparison (Pseudo-Inverse vs Structured Estimator)
============================================================================================
Purpose: Compare three covariance recovery methods across the m << p,
         m ~ p, and m > p regimes:

         1. Pseudo-Inverse Baseline:  Sigma_hat = W^+ S_Y (W^+)^T
            (linear inversion + sample covariance; collapses when m < p)
         2. Diagonal Baseline:         Sigma_hat = diag(W^+ diag(S_Y))
            (only learns variances, no off-diagonal structure)
         3. Structured Estimator:      Low-rank + Sparse via CVXPY
            (the paper's proposed method)

         Key narrative: when m << p, baselines fail by construction, and the
         structured estimator is essentially the only viable option. When
         m >= p, all methods become viable, but the structured estimator
         still wins under finite T due to its structural assumptions.

Run:    python cov_baseline_comparison.py
Output: figs/cov_baseline_comparison_<timestamp>.png

Dependencies:
  - cov_core.py (must be in the same directory)
  - numpy, matplotlib, cvxpy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import sys
from datetime import datetime
from cov_core import (
    ProgressBar,
    generate_true_covariance, generate_W, generate_observations,
    solve_estimator, compute_alpha_numerical, evaluate_recovery,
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

# ---- Observation noise (NEW) ----
# In CLO applications, this represents bid-ask spread, stale pricing,
# and dealer quote noise on tranche-level prices.
# Y_observed = W @ X + xi,  xi ~ N(0, obs_noise_std^2 * I_m)
#
# obs_noise_std = 0.0:   noiseless (original setting)
# obs_noise_std = 0.05:  mild noise (~5% of typical signal magnitude)
# obs_noise_std = 0.1:   moderate noise (CLO-like)
# obs_noise_std = 0.2:   heavy noise (stress test)
obs_noise_std = 0.1

# ---- Penalty parameters for structured estimator ----
lambda_L = 0.001
lambda_S = 0.0006

# ---- m scan grid (covers under-, exact-, over-determined regimes) ----
# m < p  : underdetermined  (pinv baseline must fail)
# m == p : exactly determined
# m > p  : overdetermined  (all baselines viable)
m_grid = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 20, 22, 25, 30, 40]

# ---- Trials per m (averaging for stability) ----
n_trials = 16

# ---- Other ----
seed = 42

# ---- Output directory ----
output_dir  = 'figs'
os.makedirs(output_dir, exist_ok=True)
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = os.path.join(output_dir,
                            f'cov_baseline_comparison_{_timestamp}.png')

# ============================================================
np.random.seed(seed)

print(f"\n{'='*60}")
print(f"cov_baseline_comparison.py — Three-Way Method Comparison")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  m_grid: {m_grid}")
print(f"  n_trials per m: {n_trials}")
print(f"\n  Methods compared:")
print(f"    1. pinv_baseline    : Sigma_hat = W^+ S_Y (W^+)^T")
print(f"    2. diagonal_baseline: only diag(Sigma_hat) recovered")
print(f"    3. structured       : low-rank + sparse via CVXPY")
print(f"\n  Observation noise std: {obs_noise_std}"
      f"  ({'noiseless' if obs_noise_std == 0 else 'noisy'})")
print(f"{'='*60}\n")


# ============================================================
# Noisy observation generator
# ============================================================

def generate_noisy_observations(Sigma_star, W, T, obs_noise_std,
                                 seed=None):
    """
    Generate observations with additive measurement noise.

    Model:
        X_t ~ N(0, Sigma*)        (latent asset returns)
        Y_t = W @ X_t + xi_t       (observed portfolio returns + noise)
        xi_t ~ N(0, obs_noise_std^2 * I_m)

    The measurement noise xi_t represents tranche-level pricing noise:
    bid-ask spread, stale quotes, dealer-quote dispersion. This is the
    key real-world friction that hurts pinv reconstruction more than
    the structured estimator.

    Returns:
        S_Y_obs : (m, m) sample covariance of NOISY observations
        E_full  : (m, m) total noise = S_Y_obs - W Sigma* W^T
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    p   = Sigma_star.shape[0]
    m   = W.shape[0]

    # Latent X_t
    L_chol = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p))
    X      = L_chol @ rng.randn(p, T)

    # Clean Y_t = W X_t
    Y_clean = W @ X

    # Add observation noise
    if obs_noise_std > 0:
        xi = obs_noise_std * rng.randn(m, T)
        Y_obs = Y_clean + xi
    else:
        Y_obs = Y_clean

    # Sample covariance of observed Y
    Yc       = Y_obs - Y_obs.mean(axis=1, keepdims=True)
    S_Y_obs  = (Yc @ Yc.T) / T

    # Total noise (sampling + observation)
    Sigma_Y_clean = W @ Sigma_star @ W.T
    E_full        = S_Y_obs - Sigma_Y_clean

    return S_Y_obs, E_full


# ============================================================
# Baseline methods
# ============================================================

def solve_pinv_baseline(S_Y, W):
    """
    Method 1: Pseudo-inverse reconstruction baseline.

    Sigma_hat = W^+ S_Y (W^+)^T

    - When m < p: W^+ is right-pinv, gives min-norm solution but loses info
                  in the (p-m)-dim null space => fails by construction
    - When m >= p: W^+ is left-pinv, mathematically inverts W exactly
                   in the noiseless case
    - With observation noise xi: noise variance gets amplified by
                                  ||W^+||_op^2 = 1 / sigma_min(W)^2
                                  (this is what makes pinv fragile in practice)
    """
    W_pinv = np.linalg.pinv(W)
    return W_pinv @ S_Y @ W_pinv.T


def solve_diagonal_baseline(S_Y, W):
    """
    Method 2: Diagonal-only baseline.

    Returns a diagonal matrix where Sigma_hat[i,i] approximates Var(X_i).
    No off-diagonal correlation is recovered.
    A useful "naive" comparison: how much do we lose by ignoring off-diagonal?
    """
    W_pinv     = np.linalg.pinv(W)
    Sigma_full = W_pinv @ S_Y @ W_pinv.T
    return np.diag(np.diag(Sigma_full))


# ============================================================
# Generate true Sigma* (fixed)
# ============================================================

print("Generating true Sigma*...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)

L_star_norm     = np.linalg.norm(L_star, 'fro')
Sigma_star_norm = np.linalg.norm(Sigma_star, 'fro')
print(f"  ||Sigma*||_F = {Sigma_star_norm:.4f}")
print(f"  ||L*||_F     = {L_star_norm:.4f}\n")


# ============================================================
# Run scan with all three methods
# ============================================================

total_tasks = len(m_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='Three-way scan')
results     = []
count       = 0

for m in m_grid:
    for trial in range(n_trials):
        count += 1
        trial_seed = seed + count * 97
        bar.update(count, suffix=f'm={m}, trial={trial+1}/{n_trials}')

        try:
            W = generate_W(m, p, W_type, clo_loans_per_deal,
                           clo_overlap_rate, seed=trial_seed, verbose=False)
            S_Y, _ = generate_noisy_observations(
                Sigma_star, W, T, obs_noise_std, seed=trial_seed+1)

            # --- Method 1: pseudo-inverse baseline ---
            try:
                Sigma_pinv = solve_pinv_baseline(S_Y, W)
                err_pinv   = (np.linalg.norm(Sigma_pinv - Sigma_star, 'fro')
                              / Sigma_star_norm)
            except Exception:
                err_pinv = np.nan

            # --- Method 2: diagonal baseline ---
            try:
                Sigma_diag = solve_diagonal_baseline(S_Y, W)
                err_diag   = (np.linalg.norm(Sigma_diag - Sigma_star, 'fro')
                              / Sigma_star_norm)
            except Exception:
                err_diag = np.nan

            # --- Method 3: structured estimator ---
            L_hat, S_hat, Sigma_struct, status = solve_estimator(
                S_Y, W, lambda_L, lambda_S, verbose=False)
            if Sigma_struct is not None:
                err_struct = (np.linalg.norm(Sigma_struct - Sigma_star, 'fro')
                              / Sigma_star_norm)
            else:
                err_struct = np.nan

            results.append({
                'm'         : m,
                'trial'     : trial,
                'err_pinv'  : err_pinv,
                'err_diag'  : err_diag,
                'err_struct': err_struct,
                'rank_W'    : np.linalg.matrix_rank(W),
                'sigma_min_W': np.linalg.svd(W, compute_uv=False).min(),
            })

        except Exception as e:
            sys.stdout.write(f"\n  [skip] m={m} trial={trial+1}: {e}\n")
            sys.stdout.flush()

bar.done()


# ============================================================
# Terminal summary
# ============================================================

print(f"\n{'='*90}")
print(f"Three-Way Comparison Summary (mean over {n_trials} trials)")
print(f"{'='*90}")
print(f"{'m':>4} {'regime':>20} {'rank(W)':>10} "
      f"{'err_pinv':>12} {'err_diag':>12} {'err_struct':>12} "
      f"{'best':>10}")
print('-' * 90)

for m in m_grid:
    sub = [r_ for r_ in results if r_['m'] == m]
    if not sub:
        continue
    err_p = np.nanmean([r_['err_pinv']   for r_ in sub])
    err_d = np.nanmean([r_['err_diag']   for r_ in sub])
    err_s = np.nanmean([r_['err_struct'] for r_ in sub])
    rk    = int(np.mean([r_['rank_W']    for r_ in sub]))

    if m < p:
        regime = 'm < p (underdet)'
    elif m == p:
        regime = 'm = p (exact)'
    else:
        regime = 'm > p (overdet)'

    # Identify the winner
    errs = [('pinv', err_p), ('diag', err_d), ('struct', err_s)]
    valid_errs = [(n, e) for n, e in errs if not np.isnan(e)]
    if valid_errs:
        best_name, _ = min(valid_errs, key=lambda x: x[1])
    else:
        best_name = 'N/A'

    print(f"{m:>4d} {regime:>20s} {rk:>10d} "
          f"{err_p:>12.4f} {err_d:>12.4f} {err_s:>12.4f} "
          f"{best_name:>10s}")


# ============================================================
# Visualization
# ============================================================

fig = plt.figure(figsize=(18, 10))
fig.suptitle(f'Baseline Comparison — Three Methods Across m Regimes  '
             f'(p={p}, r={r}, s={s_density}, T={T}, '
             f'obs_noise_std={obs_noise_std})',
             fontsize=14, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.32)


def aggregate(results, m, key):
    vs = [r_[key] for r_ in results
          if r_['m'] == m and not np.isnan(r_.get(key, np.nan))]
    return (np.mean(vs), np.std(vs)) if vs else (np.nan, 0)


valid_m = sorted(set(r_['m'] for r_ in results))


# ---- Subplot 1: Three methods overlaid (main plot) ----
ax1 = fig.add_subplot(gs[0, :2])

method_specs = [
    ('err_pinv',   '#E91E63', 'o', 'Pseudo-Inverse Baseline'),
    ('err_diag',   '#FF9800', 's', 'Diagonal Baseline'),
    ('err_struct', '#4CAF50', '^', 'Structured Estimator (this paper)'),
]

for key, color, marker, label in method_specs:
    ms_x, mus, sds = [], [], []
    for m in valid_m:
        mu, sd = aggregate(results, m, key)
        if not np.isnan(mu):
            ms_x.append(m); mus.append(mu); sds.append(sd)
    ax1.errorbar(ms_x, mus, yerr=sds, fmt=f'{marker}-',
                 color=color, label=label, linewidth=2,
                 capsize=4, markersize=8)
    ax1.fill_between(ms_x,
                     [m - s for m, s in zip(mus, sds)],
                     [m + s for m, s in zip(mus, sds)],
                     color=color, alpha=0.12)

# Mark m = p boundary
ax1.axvline(x=p, color='red', linestyle='--', alpha=0.5, linewidth=1.5,
            label=f'm = p = {p} (rank-deficiency boundary)')

# Shade the regimes
ax1.axvspan(min(valid_m), p, alpha=0.05, color='red',
            label='_nolegend_')
ax1.axvspan(p, max(valid_m), alpha=0.05, color='green',
            label='_nolegend_')

ax1.set_xlabel('m (number of portfolios)', fontsize=12)
ax1.set_ylabel('Relative Frobenius Error', fontsize=12)
ax1.set_title('Recovery Error: Three Methods Compared', fontsize=12)
ax1.legend(fontsize=10, loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')


# ---- Subplot 2: rank(W) ----
ax2 = fig.add_subplot(gs[0, 2])
ranks = []
for m in valid_m:
    mu, _ = aggregate(results, m, 'rank_W')
    ranks.append(mu)
ax2.plot(valid_m, ranks, 'o-', linewidth=2, color='#3F51B5', markersize=8)
ax2.plot([min(valid_m), max(valid_m)],
         [min(valid_m), p], 'k--', alpha=0.4, label='min(m, p)')
ax2.axhline(y=p, color='red', linestyle=':', alpha=0.5, label=f'p = {p}')
ax2.set_xlabel('m', fontsize=11)
ax2.set_ylabel('rank(W)', fontsize=11)
ax2.set_title('rank(W) vs. m\n(saturates at p)', fontsize=11)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)


# ---- Subplot 3: pinv vs structured (zoomed) ----
ax3 = fig.add_subplot(gs[1, 0])
ms_x_p, mus_p = [], []
ms_x_s, mus_s = [], []
for m in valid_m:
    mu_p, _ = aggregate(results, m, 'err_pinv')
    mu_s, _ = aggregate(results, m, 'err_struct')
    if not np.isnan(mu_p):
        ms_x_p.append(m); mus_p.append(mu_p)
    if not np.isnan(mu_s):
        ms_x_s.append(m); mus_s.append(mu_s)
ax3.plot(ms_x_p, mus_p, 'o-', color='#E91E63',
         label='Pinv', linewidth=2, markersize=8)
ax3.plot(ms_x_s, mus_s, '^-', color='#4CAF50',
         label='Structured', linewidth=2, markersize=8)
ax3.axvline(x=p, color='red', linestyle='--', alpha=0.5)
ax3.set_xlabel('m', fontsize=11)
ax3.set_ylabel('Rel. Frobenius Error', fontsize=11)
ax3.set_title('Pinv vs Structured (linear scale)', fontsize=11)
ax3.legend(fontsize=10); ax3.grid(True, alpha=0.3)


# ---- Subplot 4: ratio plot (pinv / structured) ----
ax4 = fig.add_subplot(gs[1, 1])
ratios = []
for m in valid_m:
    mu_p, _ = aggregate(results, m, 'err_pinv')
    mu_s, _ = aggregate(results, m, 'err_struct')
    if not (np.isnan(mu_p) or np.isnan(mu_s)) and mu_s > 0:
        ratios.append((m, mu_p / mu_s))

if ratios:
    ms_r, vals = zip(*ratios)
    ax4.plot(ms_r, vals, 'o-', linewidth=2, color='#9C27B0', markersize=8)
ax4.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5,
            label='Equal performance')
ax4.axvline(x=p, color='red', linestyle='--', alpha=0.5,
            label=f'm = p')
ax4.set_xlabel('m', fontsize=11)
ax4.set_ylabel('err_pinv / err_struct', fontsize=11)
ax4.set_title('Relative Advantage of Structured\n(>1 means structured wins)',
              fontsize=11)
ax4.set_yscale('log')
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)


# ---- Subplot 5: smallest singular value of W ----
ax5 = fig.add_subplot(gs[1, 2])
sigmins = []
for m in valid_m:
    mu, _ = aggregate(results, m, 'sigma_min_W')
    sigmins.append(mu)
ax5.semilogy(valid_m, sigmins, 'o-', linewidth=2, color='#FF5722',
             markersize=8)
ax5.axvline(x=p, color='red', linestyle='--', alpha=0.5, label=f'm = p')
ax5.set_xlabel('m', fontsize=11)
ax5.set_ylabel('sigma_min(W)', fontsize=11)
ax5.set_title('Smallest Singular Value of W\n(controls noise amplification)',
              fontsize=11)
ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3, which='both')


plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nFigure saved: {output_path}")
print(f"\n{'='*60}\ncov_baseline_comparison.py done\n{'='*60}")
