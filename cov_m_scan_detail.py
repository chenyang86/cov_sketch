"""
cov_m_scan_detail.py — m Single-dimensional Scan (Phase Transition)
====================================================================
Purpose: Fix (p, r, s, lambda_L, lambda_S, T), scan portfolio count m,
         observe the "information-deficient -> information-sufficient"
         phase transition phenomenon.

Theoretical expectation:
  - Observable degrees of freedom = m(m+1)/2
  - Unknown degrees of freedom    ~ 2pr + ps  (r factors + sparse support)
  - When obs_dof << unknown_dof, error stays at a floor (~0.7-1.0)
  - When obs_dof >> unknown_dof, error starts decreasing

Run:    python cov_m_scan_detail.py
Output: figs/cov_m_scan_<timestamp>.png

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
T      = 300        # time series length (fixed)
W_type = 'clo'      # W type (fixed)
clo_loans_per_deal = 10
clo_overlap_rate   = 0.3

# ---- Penalty parameters (tuned in previous experiments) ----
lambda_L = 0.001    # best value from cov_lambda_scan.py
lambda_S = 0.0006

# ---- m scan grid ----
# Detailed version: dense sampling in critical region [11, 20]
m_grid = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 30]

# ---- Number of trials per m (detailed version uses 16) ----
n_trials = 16

# ---- alpha estimation precision (50 balances speed vs accuracy) ----
alpha_n_trials = 500

# ---- Other ----
seed = 42

# ---- Output directory ----
output_dir  = 'figs'
os.makedirs(output_dir, exist_ok=True)
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = os.path.join(output_dir, f'cov_m_scan_{_timestamp}.png')

# ============================================================
np.random.seed(seed)

# Compute unknown degrees of freedom
unknown_dof = 2 * p * r + p * s_density   # rough estimate

print(f"\n{'='*60}")
print(f"cov_m_scan_detail.py — m Scan (Phase Transition)")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  lambda_L = {lambda_L}, lambda_S = {lambda_S}")
print(f"  Scan m grid ({len(m_grid)} values, {n_trials} trials each):")
for m in m_grid:
    obs_dof = m * (m + 1) // 2
    ratio   = obs_dof / unknown_dof
    flag    = ("  <- info insufficient" if ratio < 1
               else ("  <- info sufficient" if ratio > 2
                     else "  <- critical"))
    print(f"    m={m:3d}: obs_dof={obs_dof:4d}, "
          f"ratio={ratio:.2f}{flag}")
print(f"  Unknown dof estimate ~ 2pr + ps = {unknown_dof}")
print(f"{'='*60}\n")


# ============================================================
# Generate true Sigma* (fixed throughout)
# ============================================================

print("Generating true Sigma*...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)

L_star_norm = np.linalg.norm(L_star, 'fro')
print(f"  ||L*||_F = {L_star_norm:.4f}")
print(f"  L* top {r} eigenvalues: "
      f"{np.sort(np.linalg.eigvalsh(L_star))[::-1][:r].round(3)}\n")


# ============================================================
# Scan m
# ============================================================

total_tasks = len(m_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='m scan')
results     = []
count       = 0

for m in m_grid:
    if m >= p:
        print(f"\n  Note: m={m} >= p={p}, exceeds 'm << p' assumption,"
              f" reference only")

    for trial in range(n_trials):
        count += 1
        trial_seed = seed + count * 97
        bar.update(count, suffix=f'm={m}, trial={trial+1}/{n_trials}')

        try:
            W = generate_W(m, p, W_type, clo_loans_per_deal,
                           clo_overlap_rate, seed=trial_seed, verbose=False)

            S_Y, _, _ = generate_observations(
                Sigma_star, W, T, seed=trial_seed+1, verbose=False)

            # alpha computed only on first trial, reused thereafter
            if trial == 0:
                alpha = compute_alpha_numerical(
                    W, r, s_density,
                    n_trials=alpha_n_trials, verbose=False)
            else:
                alpha = next(r_['alpha'] for r_ in reversed(results)
                             if r_['m'] == m)

            L_hat, S_hat, Sigma_hat, status = solve_estimator(
                S_Y, W, lambda_L, lambda_S, verbose=False)

            metrics = evaluate_recovery(
                Sigma_hat, L_hat, S_hat,
                Sigma_star, L_star, S_star, U_true, verbose=False)

            # L_hat diagnostics
            if Sigma_hat is not None:
                L_hat_norm    = np.linalg.norm(L_hat, 'fro')
                L_hat_eigvals = np.sort(np.linalg.eigvalsh(L_hat))[::-1]
                rank_L_hat    = int(np.sum(L_hat_eigvals > 1e-4))
                L_norm_ratio  = L_hat_norm / L_star_norm
            else:
                rank_L_hat    = -1
                L_norm_ratio  = np.nan

            results.append({
                'm'           : m,
                'trial'       : trial,
                'alpha'       : alpha,
                'obs_dof'     : m * (m + 1) // 2,
                'rank_L_hat'  : rank_L_hat,
                'L_norm_ratio': L_norm_ratio,
                'status'      : status,
                **metrics,
            })

        except Exception as e:
            sys.stdout.write(f"\n  [skip] m={m} trial={trial+1}: {e}\n")
            sys.stdout.flush()

bar.done()


# ============================================================
# Terminal summary
# ============================================================

print(f"\n{'='*90}")
print(f"Scan Result Summary (mean over trials per m)")
print(f"{'='*90}")
print(f"{'m':>4} {'obs_dof':>8} {'alpha':>10} "
      f"{'rel_err':>10} {'L_err':>10} {'S_err':>10} "
      f"{'rank(L_hat)':>12} {'||L_hat||/||L*||':>17} {'angle_deg':>12}")
print('-' * 90)

# Aggregate by m
for m in m_grid:
    sub = [r_ for r_ in results if r_['m'] == m
           and not np.isnan(r_.get('rel_frob_error', np.nan))]
    if not sub:
        continue
    rel_err   = np.mean([r_['rel_frob_error']  for r_ in sub])
    L_err     = np.mean([r_['L_frob_error']    for r_ in sub])
    S_err     = np.mean([r_['S_frob_error']    for r_ in sub])
    rank_avg  = np.mean([r_['rank_L_hat']      for r_ in sub])
    norm_avg  = np.mean([r_['L_norm_ratio']    for r_ in sub])
    angle_avg = np.mean([r_['subspace_angle']  for r_ in sub])
    alpha_avg = np.mean([r_['alpha']           for r_ in sub])
    obs_dof   = sub[0]['obs_dof']
    print(f"{m:>4d} {obs_dof:>8d} {alpha_avg:>10.4f} "
          f"{rel_err:>10.4f} {L_err:>10.4f} {S_err:>10.4f} "
          f"{rank_avg:>12.1f} {norm_avg:>17.4f} {angle_avg:>12.2f}")

# Find largest error drop point
m_values = sorted(set(r_['m'] for r_ in results))
err_by_m = {m: np.mean([r_['rel_frob_error'] for r_ in results
                        if r_['m'] == m
                        and not np.isnan(r_.get('rel_frob_error', np.nan))])
            for m in m_values}

if len(err_by_m) >= 2:
    drops = [(m_values[i], err_by_m[m_values[i-1]] - err_by_m[m_values[i]])
             for i in range(1, len(m_values))]
    biggest_drop = max(drops, key=lambda x: x[1])
    print(f"\nLargest error drop: m = {biggest_drop[0]} "
          f"(drop = {biggest_drop[1]:.3f})")


# ============================================================
# Visualization
# ============================================================

fig = plt.figure(figsize=(18, 11))
fig.suptitle(f'm Scan — Recoverability Phase Transition  '
             f'(p={p}, r={r}, s={s_density}, T={T})',
             fontsize=14, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.32)


def grp_stats(results, m, metric):
    """Aggregate (mean, std) for a metric across trials for a given m."""
    vs = [r_[metric] for r_ in results
          if r_['m'] == m and not np.isnan(r_.get(metric, np.nan))]
    return (np.mean(vs), np.std(vs)) if vs else (np.nan, 0)


valid_m = [m for m in m_grid
           if any(r_['m'] == m for r_ in results)]


# ---- Subplot 1: Total error vs m (main plot - phase transition) ----
ax1 = fig.add_subplot(gs[0, 0])
ms_x = []
means, stds = [], []
for m in valid_m:
    mu, sd = grp_stats(results, m, 'rel_frob_error')
    if not np.isnan(mu):
        ms_x.append(m); means.append(mu); stds.append(sd)
ax1.errorbar(ms_x, means, yerr=stds, fmt='o-', linewidth=2,
             color='#2196F3', capsize=4, markersize=8)
ax1.fill_between(ms_x,
                 [m - s for m, s in zip(means, stds)],
                 [m + s for m, s in zip(means, stds)],
                 color='#2196F3', alpha=0.15)
# Mark theoretical critical point
m_critical = np.sqrt(2 * unknown_dof)
ax1.axvline(x=m_critical, color='red', linestyle='--', alpha=0.5,
            label=f'Theoretical critical m~{m_critical:.1f}')
ax1.set_xlabel('m (number of portfolios)', fontsize=11)
ax1.set_ylabel('Relative Frobenius Error', fontsize=11)
ax1.set_title('Recovery Error vs. m\n(Main: Phase Transition)', fontsize=11)
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)


# ---- Subplot 2: L vs S errors separately ----
ax2 = fig.add_subplot(gs[0, 1])
for metric, color, marker, label in [
    ('rel_frob_error', '#2196F3', 'o', 'Total error'),
    ('L_frob_error',   '#4CAF50', 's', 'L error'),
    ('S_frob_error',   '#FF9800', '^', 'S error'),
]:
    ms_x_, mus = [], []
    for m in valid_m:
        mu, _ = grp_stats(results, m, metric)
        if not np.isnan(mu):
            ms_x_.append(m); mus.append(mu)
    ax2.plot(ms_x_, mus, marker=marker, linestyle='-',
             color=color, label=label, linewidth=1.8, markersize=7)
ax2.set_xlabel('m', fontsize=11)
ax2.set_ylabel('Relative Error', fontsize=11)
ax2.set_title('L vs S Recovery Error', fontsize=11)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)


# ---- Subplot 3: Degrees of freedom ratio vs m ----
ax3 = fig.add_subplot(gs[0, 2])
obs_dofs = [m * (m + 1) // 2 for m in valid_m]
ratios   = [d / unknown_dof for d in obs_dofs]
ax3.plot(valid_m, ratios, 'o-', linewidth=2, color='#9C27B0', markersize=8)
ax3.axhline(y=1.0, color='red', linestyle='--', alpha=0.5,
            label='Critical ratio = 1')
ax3.axhline(y=2.0, color='gray', linestyle=':', alpha=0.5,
            label='Sufficient ratio = 2')
ax3.set_xlabel('m', fontsize=11)
ax3.set_ylabel('Observable dof / Unknown dof', fontsize=11)
ax3.set_title(f'Information Sufficiency vs. m\n(Unknown dof ~ {unknown_dof})',
              fontsize=11)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)


# ---- Subplot 4: ||L_hat||/||L*|| vs m (whether L_hat "grew") ----
ax4 = fig.add_subplot(gs[1, 0])
ms_x_, mus, sds = [], [], []
for m in valid_m:
    mu, sd = grp_stats(results, m, 'L_norm_ratio')
    if not np.isnan(mu):
        ms_x_.append(m); mus.append(mu); sds.append(sd)
ax4.errorbar(ms_x_, mus, yerr=sds, fmt='o-', linewidth=2,
             color='#9C27B0', capsize=4, markersize=8)
ax4.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Ideal')
ax4.set_xlabel('m', fontsize=11)
ax4.set_ylabel('||L_hat||_F / ||L*||_F', fontsize=11)
ax4.set_title('L_hat Magnitude vs. m\n(=1 means correct scale)', fontsize=11)
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)


# ---- Subplot 5: Subspace angle + numerical rank vs m ----
ax5 = fig.add_subplot(gs[1, 1])
ms_x_, ang_mus, ang_sds = [], [], []
for m in valid_m:
    mu, sd = grp_stats(results, m, 'subspace_angle')
    if not np.isnan(mu):
        ms_x_.append(m); ang_mus.append(mu); ang_sds.append(sd)
ax5.errorbar(ms_x_, ang_mus, yerr=ang_sds, fmt='o-',
             linewidth=2, color='#F44336', capsize=4, markersize=8,
             label='Subspace angle')
ax5.set_xlabel('m', fontsize=11)
ax5.set_ylabel('Max principal angle (deg)', fontsize=11, color='#F44336')
ax5.tick_params(axis='y', labelcolor='#F44336')
ax5.set_title('Subspace Angle & rank(L_hat) vs. m', fontsize=11)
ax5.grid(True, alpha=0.3)

# Twin y-axis for rank
ax5b = ax5.twinx()
ranks_mu = []
for m in valid_m:
    mu, _ = grp_stats(results, m, 'rank_L_hat')
    ranks_mu.append(mu if not np.isnan(mu) else 0)
ax5b.plot(valid_m, ranks_mu, 's--', linewidth=1.5, color='#3F51B5',
          markersize=7, label='rank(L_hat)')
ax5b.axhline(y=r, color='gray', linestyle=':', linewidth=1)
ax5b.set_ylabel(f'rank(L_hat)  (true r={r})', fontsize=11, color='#3F51B5')
ax5b.tick_params(axis='y', labelcolor='#3F51B5')
lines1, labels1 = ax5.get_legend_handles_labels()
lines2, labels2 = ax5b.get_legend_handles_labels()
ax5.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='best')


# ---- Subplot 6: Error vs alpha(W) ----
ax6 = fig.add_subplot(gs[1, 2])
for r_ in results:
    if not np.isnan(r_.get('rel_frob_error', np.nan)) \
            and not np.isnan(r_.get('alpha', np.nan)):
        ax6.scatter(r_['alpha'], r_['rel_frob_error'],
                    color='#2196F3', alpha=0.5, s=50,
                    edgecolor='navy', linewidth=0.5)
        ax6.annotate(f"m={r_['m']}", (r_['alpha'], r_['rel_frob_error']),
                     fontsize=7, alpha=0.6, xytext=(5, 5),
                     textcoords='offset points')
ax6.set_xlabel('alpha(W)', fontsize=11)
ax6.set_ylabel('Relative Frobenius Error', fontsize=11)
ax6.set_title('Error vs. alpha(W)\n(each point labeled with its m)',
              fontsize=11)
ax6.grid(True, alpha=0.3)


plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\nFigure saved: {output_path}")
print(f"\n{'='*60}\ncov_m_scan_detail.py done\n{'='*60}")
