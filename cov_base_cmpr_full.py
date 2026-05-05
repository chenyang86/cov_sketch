"""
cov_base_cmpr_full.py — Full-Scale Baseline Comparison
========================================================
Purpose: Production-quality version of cov_baseline_comparison.py.
         Uses the same large-scale parameters as cov_m_scan_full.py
         so the two figures are directly comparable.

Compares three methods at each m:
  1. Pseudo-Inverse Baseline:  Sigma_hat = W^+ S_Y (W^+)^T
  2. Diagonal Baseline      :  only diag(Sigma_hat) recovered
  3. Structured Estimator   :  low-rank + sparse via CVXPY (this paper)

Includes observation noise (xi_t) to reflect real CLO conditions
(bid-ask spread, stale pricing, dealer quote dispersion).

Estimated runtime: 30-60 minutes
Run:    python cov_base_cmpr_full.py
Output: figs/cov_base_cmpr_full_<timestamp>.png

Dependencies:
  - cov_core.py (must be in same directory)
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
    generate_true_covariance, generate_W,
    solve_estimator,
)

# ============================================================
# Parameters (full-scale)
# ============================================================

# ---- Asset space (same as cov_m_scan_full.py) ----
p         = 50
r         = 4
s_density = 4

signal_strength  = 5.0
eigen_decay      = 1.5
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- Observation setup ----
T      = 500
W_type = 'clo'
clo_loans_per_deal = 25
clo_overlap_rate   = 0.3

# ---- Observation noise std ----
# 0.10 = moderate noise (CLO mezzanine baseline)
obs_noise_std = 0.10

# ---- Penalty parameters ----
lambda_L = 0.0008
lambda_S = 0.0005

# ---- m scan grid ----
# Cover under-, near-, and over-determined regimes.
# m=p=50 is the rank-deficiency boundary.
m_grid = [
    10, 20, 30,                       # underdetermined
    35, 40, 45,                       # approaching m=p
    48, 50, 52,                       # near m=p (rank boundary)
    55, 60, 70, 90                    # overdetermined
]

# ---- Trials per m ----
n_trials = 16

# ---- Other ----
seed = 42

# ---- Output ----
output_dir  = 'figs'
os.makedirs(output_dir, exist_ok=True)
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = os.path.join(output_dir, f'cov_base_cmpr_full_{_timestamp}.png')

# ============================================================
np.random.seed(seed)

print(f"\n{'='*60}")
print(f"cov_base_cmpr_full.py — FULL-SCALE Baseline Comparison")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  obs_noise_std = {obs_noise_std}")
print(f"  lambda_L = {lambda_L}, lambda_S = {lambda_S}")
print(f"  m grid ({len(m_grid)} values, {n_trials} trials each):")
for m in m_grid:
    if m < p:
        regime = "underdetermined"
    elif m == p:
        regime = "exactly determined (rank boundary)"
    else:
        regime = "overdetermined"
    print(f"    m={m:3d}: {regime}")
print(f"\n  Total tasks: {len(m_grid) * n_trials}")
print(f"\n  Methods compared:")
print(f"    1. pinv_baseline    : Sigma_hat = W^+ S_Y (W^+)^T")
print(f"    2. diagonal_baseline: only diag(Sigma_hat) recovered")
print(f"    3. structured       : low-rank + sparse via CVXPY (this paper)")
print(f"{'='*60}\n")


# ============================================================
# Helper functions
# ============================================================

def generate_noisy_observations(Sigma_star, W, T, obs_noise_std, seed=None):
    """Y_t = W X_t + xi_t,  xi_t ~ N(0, obs_noise_std^2 I_m)"""
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    p_  = Sigma_star.shape[0]
    m_  = W.shape[0]

    L_chol  = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p_))
    X       = L_chol @ rng.randn(p_, T)
    Y_clean = W @ X

    if obs_noise_std > 0:
        xi    = obs_noise_std * rng.randn(m_, T)
        Y_obs = Y_clean + xi
    else:
        Y_obs = Y_clean

    Yc      = Y_obs - Y_obs.mean(axis=1, keepdims=True)
    S_Y_obs = (Yc @ Yc.T) / T
    return S_Y_obs


def solve_pinv_baseline(S_Y, W):
    """Sigma_hat = W^+ S_Y (W^+)^T"""
    W_pinv = np.linalg.pinv(W)
    return W_pinv @ S_Y @ W_pinv.T


def solve_diagonal_baseline(S_Y, W):
    """Only recover diagonal of Sigma_hat"""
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
print(f"  ||L*||_F     = {L_star_norm:.4f}")
print(f"  L* top {r} eigenvalues: "
      f"{np.sort(np.linalg.eigvalsh(L_star))[::-1][:r].round(3)}\n")


# ============================================================
# Run scan with three methods
# ============================================================

total_tasks = len(m_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='Three-way scan (full)')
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
            S_Y = generate_noisy_observations(
                Sigma_star, W, T, obs_noise_std, seed=trial_seed+1)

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

            # W diagnostics
            sv         = np.linalg.svd(W, compute_uv=False)
            sigma_min_W = sv.min()
            sigma_max_W = sv.max()

            results.append({
                'm'           : m,
                'trial'       : trial,
                'err_pinv'    : err_pinv,
                'err_diag'    : err_diag,
                'err_struct'  : err_struct,
                'rank_W'      : np.linalg.matrix_rank(W),
                'sigma_min_W' : sigma_min_W,
                'sigma_max_W' : sigma_max_W,
                'cond_W'      : sigma_max_W / max(sigma_min_W, 1e-15),
            })

        except Exception as e:
            sys.stdout.write(f"\n  [skip] m={m} trial={trial+1}: {e}\n")
            sys.stdout.flush()

bar.done()


# ============================================================
# Terminal summary
# ============================================================

print(f"\n{'='*100}")
print(f"Three-Way Comparison Summary (mean over {n_trials} trials, "
      f"obs_noise_std={obs_noise_std})")
print(f"{'='*100}")
print(f"{'m':>4} {'regime':>22} {'rank(W)':>10} "
      f"{'err_pinv':>12} {'err_diag':>12} {'err_struct':>12} "
      f"{'best':>10}")
print('-' * 100)

for m in m_grid:
    sub = [r_ for r_ in results if r_['m'] == m]
    if not sub:
        continue
    err_p = np.nanmean([r_['err_pinv']   for r_ in sub])
    err_d = np.nanmean([r_['err_diag']   for r_ in sub])
    err_s = np.nanmean([r_['err_struct'] for r_ in sub])
    rk    = int(np.mean([r_['rank_W']    for r_ in sub]))

    if m < p:
        regime = 'underdetermined'
    elif m == p:
        regime = 'rank boundary'
    else:
        regime = 'overdetermined'

    errs = [('pinv', err_p), ('diag', err_d), ('struct', err_s)]
    valid_errs = [(n_, e) for n_, e in errs if not np.isnan(e)]
    if valid_errs:
        best_name, _ = min(valid_errs, key=lambda x: x[1])
    else:
        best_name = 'N/A'

    print(f"{m:>4d} {regime:>22s} {rk:>10d} "
          f"{err_p:>12.4f} {err_d:>12.4f} {err_s:>12.4f} "
          f"{best_name:>10s}")

# Geometric mean of pinv/struct ratio (more stable than arithmetic mean
# when distribution is heavy-tailed)
print(f"\n{'='*100}")
print(f"Structured Advantage: err_pinv / err_struct (geometric mean)")
print(f"{'='*100}")
print(f"{'m':>4} {'mean ratio':>15} {'median ratio':>15} {'max ratio':>15}")
print('-' * 100)
for m in m_grid:
    sub = [r_ for r_ in results if r_['m'] == m
           and not (np.isnan(r_['err_pinv']) or np.isnan(r_['err_struct']))
           and r_['err_struct'] > 0]
    if not sub:
        continue
    ratios = np.array([r_['err_pinv'] / r_['err_struct'] for r_ in sub])
    geom_mean = np.exp(np.mean(np.log(ratios)))
    median    = np.median(ratios)
    max_r     = ratios.max()
    print(f"{m:>4d} {geom_mean:>15.2f} {median:>15.2f} {max_r:>15.2f}")


# ============================================================
# Visualization
# ============================================================

fig = plt.figure(figsize=(20, 12))
fig.suptitle(f'Full-Scale Baseline Comparison — Three Methods Across m  '
             f'(p={p}, r={r}, s={s_density}, T={T}, '
             f'obs_noise_std={obs_noise_std})',
             fontsize=14, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.32)


def aggregate(results, m, key, agg='mean'):
    vs = [r_[key] for r_ in results
          if r_['m'] == m and not np.isnan(r_.get(key, np.nan))]
    if not vs:
        return (np.nan, 0)
    if agg == 'geom':
        # Geometric mean (for ratios)
        vs_pos = [v for v in vs if v > 0]
        if not vs_pos:
            return (np.nan, 0)
        return (np.exp(np.mean(np.log(vs_pos))), np.std(np.log(vs_pos)))
    return (np.mean(vs), np.std(vs))


valid_m = sorted(set(r_['m'] for r_ in results))


# ---- Subplot 1: Three methods overlaid (main, log y) ----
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
                     [max(m_ - s, 1e-3) for m_, s in zip(mus, sds)],
                     [m_ + s for m_, s in zip(mus, sds)],
                     color=color, alpha=0.12)

ax1.axvline(x=p, color='red', linestyle='--', alpha=0.5, linewidth=1.5,
            label=f'm = p = {p} (rank boundary)')
ax1.axvspan(min(valid_m), p, alpha=0.05, color='red')
ax1.axvspan(p, max(valid_m), alpha=0.05, color='green')

ax1.set_xlabel('m (number of portfolios)', fontsize=12)
ax1.set_ylabel('Relative Frobenius Error', fontsize=12)
ax1.set_title('Recovery Error: Three Methods Compared', fontsize=12)
ax1.legend(fontsize=10, loc='upper right')
ax1.grid(True, alpha=0.3, which='both')
ax1.set_yscale('log')


# ---- Subplot 2: smallest singular value of W ----
ax2 = fig.add_subplot(gs[0, 2])
sigmins = []
for m in valid_m:
    mu, _ = aggregate(results, m, 'sigma_min_W')
    sigmins.append(mu)
ax2.semilogy(valid_m, sigmins, 'o-', linewidth=2, color='#FF5722',
             markersize=8)
ax2.axvline(x=p, color='red', linestyle='--', alpha=0.5, label=f'm = p')
ax2.set_xlabel('m', fontsize=11)
ax2.set_ylabel('sigma_min(W)', fontsize=11)
ax2.set_title('Smallest Singular Value of W\n(controls noise amplification)',
              fontsize=11)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3, which='both')


# ---- Subplot 3: pinv vs structured (linear) ----
ax3 = fig.add_subplot(gs[1, 0])
for key, color, marker, label in [
    ('err_pinv',   '#E91E63', 'o', 'Pinv'),
    ('err_struct', '#4CAF50', '^', 'Structured'),
]:
    ms_x, mus = [], []
    for m in valid_m:
        mu, _ = aggregate(results, m, key)
        if not np.isnan(mu):
            ms_x.append(m); mus.append(mu)
    ax3.plot(ms_x, mus, f'{marker}-', color=color,
             label=label, linewidth=2, markersize=8)
ax3.axvline(x=p, color='red', linestyle='--', alpha=0.5)
ax3.set_xlabel('m', fontsize=11)
ax3.set_ylabel('Rel. Frobenius Error', fontsize=11)
ax3.set_title('Pinv vs Structured (linear scale)', fontsize=11)
ax3.legend(fontsize=10); ax3.grid(True, alpha=0.3)


# ---- Subplot 4: ratio (pinv / structured) — geometric mean ----
ax4 = fig.add_subplot(gs[1, 1])
ratios_geom = []
for m in valid_m:
    sub = [r_ for r_ in results if r_['m'] == m
           and not (np.isnan(r_['err_pinv']) or np.isnan(r_['err_struct']))
           and r_['err_struct'] > 0]
    if sub:
        rs = np.array([r_['err_pinv'] / r_['err_struct'] for r_ in sub])
        rs_pos = rs[rs > 0]
        if len(rs_pos) > 0:
            geom = np.exp(np.mean(np.log(rs_pos)))
            ratios_geom.append((m, geom))

if ratios_geom:
    ms_r, vals = zip(*ratios_geom)
    ax4.plot(ms_r, vals, 'o-', linewidth=2, color='#9C27B0', markersize=8)
ax4.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5,
            label='Equal performance')
ax4.axvline(x=p, color='red', linestyle='--', alpha=0.5, label=f'm = p')
ax4.set_xlabel('m', fontsize=11)
ax4.set_ylabel('err_pinv / err_struct (geometric mean)', fontsize=11)
ax4.set_title('Relative Advantage of Structured\n(>1 = structured wins)',
              fontsize=11)
ax4.set_yscale('log')
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3, which='both')


# ---- Subplot 5: rank(W) vs m ----
ax5 = fig.add_subplot(gs[1, 2])
ranks = []
for m in valid_m:
    mu, _ = aggregate(results, m, 'rank_W')
    ranks.append(mu)
ax5.plot(valid_m, ranks, 'o-', linewidth=2, color='#3F51B5', markersize=8)
ax5.plot(valid_m, [min(m, p) for m in valid_m], 'k--', alpha=0.4,
         label='min(m, p)')
ax5.axhline(y=p, color='red', linestyle=':', alpha=0.5, label=f'p = {p}')
ax5.axvline(x=p, color='red', linestyle='--', alpha=0.5)
ax5.set_xlabel('m', fontsize=11)
ax5.set_ylabel('rank(W)', fontsize=11)
ax5.set_title('rank(W) vs. m\n(saturates at p)', fontsize=11)
ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3)


plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nFigure saved: {output_path}")
print(f"\n{'='*60}\ncov_base_cmpr_full.py done\n{'='*60}")
