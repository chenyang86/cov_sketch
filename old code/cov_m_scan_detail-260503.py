"""
cov_m_scan.py — m 单维扫描 (寻找可恢复性相变点)
=================================================
目的:  固定 (p, r, s, λ_L, λ_S, T), 扫描组合数量 m,
       观察"信息不足→信息充足"的相变现象

理论预期:
  - 观测自由度 = m(m+1)/2
  - 未知自由度 ≈ 2pr + ps  (r 个因子 + 稀疏支撑)
  - 当观测自由度 << 未知自由度时, error 停在某个 floor (~0.7-1.0)
  - 当观测自由度 >> 未知自由度时, error 开始下降

运行:  python cov_m_scan.py
输出:  cov_m_scan_<timestamp>.png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys
from datetime import datetime
from cov_core import (
    ProgressBar,
    generate_true_covariance, generate_W, generate_observations,
    solve_estimator, compute_alpha_numerical, evaluate_recovery,
)

# ============================================================
# 参数
# ============================================================

# ---- 资产空间 (固定) ----
p         = 20
r         = 2
s_density = 2

signal_strength  = 5.0
eigen_decay      = 2.0
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- 观测设置 ----
T      = 300        # 时间序列长度 (固定)
W_type = 'clo'      # W 类型 (固定)
clo_loans_per_deal = 10
clo_overlap_rate   = 0.3

# ---- λ 参数 (固定为之前调好的值) ----
lambda_L = 0.001    # cov_lambda_scan.py 找到的最佳值
lambda_S = 0.0006

# ---- m 扫描网格 ----
# 精细版: 在临界区 [11, 20] 加密采样, 每个 m 多次重复
m_grid = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 30]

# ---- 每个 m 重复试验次数 (精细版增加到 8) ----
n_trials = 16

# ---- alpha 估计精度 (精细版用 50, 平衡速度和精度) ----
alpha_n_trials = 50

# ---- 其他 ----
seed = 42
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = f'cov_m_scan_{_timestamp}.png'

# ============================================================
np.random.seed(seed)

# 计算未知自由度
unknown_dof = 2 * p * r + p * s_density   # 大致估计

print(f"\n{'='*60}")
print(f"cov_m_scan.py — m 单维扫描 (寻找相变点)")
print(f"  p={p}, r={r}, s={s_density}, T={T}, W={W_type}")
print(f"  λ_L = {lambda_L}, λ_S = {lambda_S}")
print(f"  扫描 m 网格 (共 {len(m_grid)} 个值, 每个 {n_trials} trials):")
for m in m_grid:
    obs_dof = m * (m + 1) // 2
    ratio   = obs_dof / unknown_dof
    flag    = "  ← 信息不足" if ratio < 1 else ("  ← 信息充足" if ratio > 2 else "  ← 临界")
    print(f"    m={m:3d}: 观测自由度={obs_dof:4d}, "
          f"比值={ratio:.2f}{flag}")
print(f"  未知自由度估计 ≈ 2pr + ps = {unknown_dof}")
print(f"{'='*60}\n")


# ============================================================
# 准备真实 Σ* (固定不变)
# ============================================================

print("生成真实 Σ*...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)

L_star_norm = np.linalg.norm(L_star, 'fro')
print(f"  ||L*||_F = {L_star_norm:.4f}")
print(f"  L* 前 {r} 个特征值: "
      f"{np.sort(np.linalg.eigvalsh(L_star))[::-1][:r].round(3)}\n")


# ============================================================
# 扫描 m
# ============================================================

total_tasks = len(m_grid) * n_trials
bar         = ProgressBar(total_tasks, prefix='m 扫描')
results     = []
count       = 0

for m in m_grid:
    if m >= p:
        print(f"\n  注意: m={m} >= p={p}, 已超出 'm << p' 论文设定, 仅供参考")

    for trial in range(n_trials):
        count += 1
        trial_seed = seed + count * 97
        bar.update(count, suffix=f'm={m}, trial={trial+1}/{n_trials}')

        try:
            W = generate_W(m, p, W_type, clo_loans_per_deal,
                           clo_overlap_rate, seed=trial_seed, verbose=False)

            S_Y, _, _ = generate_observations(
                Sigma_star, W, T, seed=trial_seed+1, verbose=False)

            # alpha 只在第一个 trial 计算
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

            # L̂ 诊断
            if Sigma_hat is not None:
                L_hat_norm   = np.linalg.norm(L_hat, 'fro')
                L_hat_eigvals = np.sort(np.linalg.eigvalsh(L_hat))[::-1]
                rank_L_hat   = int(np.sum(L_hat_eigvals > 1e-4))
                L_norm_ratio = L_hat_norm / L_star_norm
            else:
                rank_L_hat   = -1
                L_norm_ratio = np.nan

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
            sys.stdout.write(f"\n  [跳过] m={m} trial={trial+1}: {e}\n")
            sys.stdout.flush()

bar.done()


# ============================================================
# 终端汇总
# ============================================================

print(f"\n{'='*90}")
print(f"扫描结果汇总 (各 m 的均值)")
print(f"{'='*90}")
print(f"{'m':>4} {'obs_dof':>8} {'alpha':>10} "
      f"{'rel_err':>10} {'L_err':>10} {'S_err':>10} "
      f"{'rank(L̂)':>10} {'||L̂||/||L*||':>14} {'angle°':>10}")
print('-' * 90)

# 按 m 聚合
for m in m_grid:
    sub = [r_ for r_ in results if r_['m'] == m
           and not np.isnan(r_.get('rel_frob_error', np.nan))]
    if not sub:
        continue
    rel_err   = np.mean([r_['rel_frob_error'] for r_ in sub])
    L_err     = np.mean([r_['L_frob_error']  for r_ in sub])
    S_err     = np.mean([r_['S_frob_error']  for r_ in sub])
    rank_avg  = np.mean([r_['rank_L_hat']    for r_ in sub])
    norm_avg  = np.mean([r_['L_norm_ratio']  for r_ in sub])
    angle_avg = np.mean([r_['subspace_angle'] for r_ in sub])
    alpha_avg = np.mean([r_['alpha']          for r_ in sub])
    obs_dof   = sub[0]['obs_dof']
    print(f"{m:>4d} {obs_dof:>8d} {alpha_avg:>10.4f} "
          f"{rel_err:>10.4f} {L_err:>10.4f} {S_err:>10.4f} "
          f"{rank_avg:>10.1f} {norm_avg:>14.4f} {angle_avg:>10.2f}")

# 找相变点 (误差首次大幅下降)
m_values = sorted(set(r_['m'] for r_ in results))
err_by_m = {m: np.mean([r_['rel_frob_error'] for r_ in results
                        if r_['m'] == m
                        and not np.isnan(r_.get('rel_frob_error', np.nan))])
            for m in m_values}

if len(err_by_m) >= 2:
    drops = [(m_values[i], err_by_m[m_values[i-1]] - err_by_m[m_values[i]])
             for i in range(1, len(m_values))]
    biggest_drop = max(drops, key=lambda x: x[1])
    print(f"\n误差最大下降点: m = {biggest_drop[0]} "
          f"(下降 {biggest_drop[1]:.3f})")


# ============================================================
# 可视化
# ============================================================

fig = plt.figure(figsize=(18, 11))
fig.suptitle(f'm Scan — Recoverability Phase Transition  '
             f'(p={p}, r={r}, s={s_density}, T={T})',
             fontsize=14, fontweight='bold', y=0.99)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.32)


def grp_stats(results, m, metric):
    vs = [r_[metric] for r_ in results
          if r_['m'] == m and not np.isnan(r_.get(metric, np.nan))]
    return (np.mean(vs), np.std(vs)) if vs else (np.nan, 0)


valid_m = [m for m in m_grid
           if any(r_['m'] == m for r_ in results)]


# ---- 图1: 总误差 vs m (主图 - 找相变点) ----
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
# 标注信息不足/充足区间
m_critical = np.sqrt(2 * unknown_dof)   # m(m+1)/2 ≈ unknown_dof
ax1.axvline(x=m_critical, color='red', linestyle='--', alpha=0.5,
            label=f'理论临界 m≈{m_critical:.1f}')
ax1.set_xlabel('m (number of portfolios)', fontsize=11)
ax1.set_ylabel('Relative Frobenius Error', fontsize=11)
ax1.set_title('Recovery Error vs. m\n(主图: 寻找相变)', fontsize=11)
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)


# ---- 图2: L vs S 误差分别看 ----
ax2 = fig.add_subplot(gs[0, 1])
for metric, color, marker, label in [
    ('rel_frob_error', '#2196F3', 'o', 'Total error'),
    ('L_frob_error',   '#4CAF50', 's', 'L error'),
    ('S_frob_error',   '#FF9800', '^', 'S error'),
]:
    ms_x_, mus, _ = [], [], []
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


# ---- 图3: 自由度比值 vs m ----
ax3 = fig.add_subplot(gs[0, 2])
obs_dofs = [m * (m + 1) // 2 for m in valid_m]
ratios   = [d / unknown_dof for d in obs_dofs]
ax3.plot(valid_m, ratios, 'o-', linewidth=2, color='#9C27B0', markersize=8)
ax3.axhline(y=1.0, color='red', linestyle='--', alpha=0.5,
            label='临界比值 = 1')
ax3.axhline(y=2.0, color='gray', linestyle=':', alpha=0.5,
            label='充足比值 = 2')
ax3.set_xlabel('m', fontsize=11)
ax3.set_ylabel('观测自由度 / 未知自由度', fontsize=11)
ax3.set_title(f'信息充足度 vs. m\n(未知 dof ≈ {unknown_dof})', fontsize=11)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)


# ---- 图4: ||L̂||/||L*|| vs m  (L̂ 是否有"长出来") ----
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
ax4.set_ylabel('||L̂||_F / ||L*||_F', fontsize=11)
ax4.set_title('L̂ Magnitude vs. m\n(=1 means L̂ has correct scale)', fontsize=11)
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)


# ---- 图5: 因子角度 + 数值秩 vs m ----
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
ax5.set_title('Subspace Angle & rank(L̂) vs. m', fontsize=11)
ax5.grid(True, alpha=0.3)

# 双 y 轴显示 rank
ax5b = ax5.twinx()
ranks_mu = []
for m in valid_m:
    mu, _ = grp_stats(results, m, 'rank_L_hat')
    ranks_mu.append(mu if not np.isnan(mu) else 0)
ax5b.plot(valid_m, ranks_mu, 's--', linewidth=1.5, color='#3F51B5',
          markersize=7, label='rank(L̂)')
ax5b.axhline(y=r, color='gray', linestyle=':', linewidth=1)
ax5b.set_ylabel(f'rank(L̂)  (true r={r})', fontsize=11, color='#3F51B5')
ax5b.tick_params(axis='y', labelcolor='#3F51B5')
lines1, labels1 = ax5.get_legend_handles_labels()
lines2, labels2 = ax5b.get_legend_handles_labels()
ax5.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='best')


# ---- 图6: 误差 vs alpha(W) ----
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
ax6.set_title('Error vs. alpha(W)\n(每个点标注其 m 值)', fontsize=11)
ax6.grid(True, alpha=0.3)


plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n图像已保存: {output_path}")
print(f"\n{'='*60}\ncov_m_scan.py 完毕\n{'='*60}")
