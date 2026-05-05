"""
cov_lambda_scan.py — λ_L 单维扫描
====================================
目的:  固定 λ_S, 扫描不同 λ_L 值, 观察 L̂ 何时能"长出来"
运行:  python cov_lambda_scan.py
输出:  cov_lambda_scan_<timestamp>.png

一次同时给出:
  上排: 真实 Σ* 和不同 λ_L 下的 L̂ 热图
  下排: 误差 / L 范数 / 因子角度 vs λ_L
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys
from datetime import datetime
from cov_core import (
    ProgressBar,
    generate_true_covariance, generate_W, generate_observations,
    solve_estimator, evaluate_recovery,
)

# ============================================================
# 参数
# ============================================================

# ---- 资产空间 (与 cov_test 一致) ----
p         = 20
r         = 2
s_density = 2

signal_strength  = 5.0
eigen_decay      = 2.0
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- 单点配置 ----
T      = 300
m      = 12
W_type = 'clo'
clo_loans_per_deal = 10
clo_overlap_rate   = 0.3

# ---- λ_S 固定值 (用之前调好的) ----
lambda_S = 0.003

# ---- λ_L 扫描网格 ----
# 跨 5 个数量级, 7 个值
lambda_L_grid = [
    1e-5,
    3e-6,
    1e-6,
    3e-7,
    1e-7,
    3e-8,
    1e-8,
]

# ---- 其他 ----
seed = 42
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = f'cov_lambda_scan_{_timestamp}.png'

# ============================================================
np.random.seed(seed)
print(f"\n{'='*55}")
print(f"cov_lambda_scan.py — λ_L 单维扫描")
print(f"  p={p}, r={r}, s={s_density}")
print(f"  T={T}, m={m}, W={W_type}")
print(f"  固定 λ_S = {lambda_S}")
print(f"  扫描 λ_L 网格 (共 {len(lambda_L_grid)} 个值):")
for lam in lambda_L_grid:
    print(f"    {lam:.0e}")
print(f"{'='*55}\n")


# ============================================================
# 准备数据 (固定不变)
# ============================================================

print("生成数据...")
Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=False)

W = generate_W(m, p, W_type, clo_loans_per_deal,
               clo_overlap_rate, seed=seed+1, verbose=False)

S_Y, _, _ = generate_observations(Sigma_star, W, T,
                                   seed=seed+2, verbose=False)

# 真实 L* 信息 (作为参考基准)
L_star_norm    = np.linalg.norm(L_star, 'fro')
L_star_eigvals = np.sort(np.linalg.eigvalsh(L_star))[::-1]
print(f"  真实 L* 范数: {L_star_norm:.4f}")
print(f"  真实 L* 前 {r} 个特征值: {L_star_eigvals[:r].round(3)}")
print()


# ============================================================
# 扫描 λ_L
# ============================================================

bar     = ProgressBar(len(lambda_L_grid), prefix='λ_L 扫描')
results = []

for i, lam_L in enumerate(lambda_L_grid, 1):
    bar.update(i, suffix=f'当前 λ_L = {lam_L:.0e}')

    L_hat, S_hat, Sigma_hat, status = solve_estimator(
        S_Y, W, lam_L, lambda_S, verbose=False)

    if Sigma_hat is None:
        results.append({'lam_L': lam_L, 'status': 'failed'})
        continue

    # 计算诊断量
    L_hat_norm    = np.linalg.norm(L_hat, 'fro')
    L_hat_eigvals = np.sort(np.linalg.eigvalsh(L_hat))[::-1]
    rank_L_hat    = np.sum(L_hat_eigvals > 1e-4)

    metrics = evaluate_recovery(
        Sigma_hat, L_hat, S_hat,
        Sigma_star, L_star, S_star, U_true, verbose=False)

    results.append({
        'lam_L'        : lam_L,
        'status'       : status,
        'L_hat'        : L_hat,
        'S_hat'        : S_hat,
        'Sigma_hat'    : Sigma_hat,
        'L_hat_norm'   : L_hat_norm,
        'L_hat_eigvals': L_hat_eigvals,
        'rank_L_hat'   : rank_L_hat,
        **metrics,
    })

bar.done()


# ============================================================
# 终端汇总
# ============================================================

print(f"\n{'='*80}")
print(f"扫描结果汇总")
print(f"{'='*80}")
print(f"{'λ_L':>10} {'rel_err':>10} {'L_err':>10} {'S_err':>10} "
      f"{'rank(L̂)':>10} {'||L̂||/||L*||':>15} {'angle°':>10}")
print('-' * 80)
for r_ in results:
    if r_['status'] == 'failed':
        print(f"{r_['lam_L']:>10.0e}   FAILED")
        continue
    ratio = r_['L_hat_norm'] / L_star_norm
    print(f"{r_['lam_L']:>10.0e} "
          f"{r_['rel_frob_error']:>10.4f} "
          f"{r_['L_frob_error']:>10.4f} "
          f"{r_['S_frob_error']:>10.4f} "
          f"{r_['rank_L_hat']:>10d} "
          f"{ratio:>15.4f} "
          f"{r_['subspace_angle']:>10.2f}")

# 找出最佳 λ_L
valid = [r_ for r_ in results if r_['status'] != 'failed']
if valid:
    best = min(valid, key=lambda x: x['rel_frob_error'])
    print(f"\n最佳 λ_L = {best['lam_L']:.0e}, "
          f"rel_frob_error = {best['rel_frob_error']:.4f}")
    print(f"  此时 L̂ 范数比 = {best['L_hat_norm']/L_star_norm:.4f} "
          f"(理想 ≈ 1.0)")
    print(f"  此时 L̂ 数值秩 = {best['rank_L_hat']} (真实秩 = {r})")


# ============================================================
# 可视化
# ============================================================

fig = plt.figure(figsize=(20, 11))
fig.suptitle(f'λ_L Scan  (固定 λ_S={lambda_S}, p={p}, r={r}, m={m}, T={T})',
             fontsize=14, fontweight='bold', y=0.99)

# 上排: True L* + 每个 λ_L 下的 L̂
n_show = min(len(lambda_L_grid), 7)   # 最多显示 7 个
gs     = gridspec.GridSpec(2, n_show + 1, figure=fig,
                            hspace=0.42, wspace=0.30)

# True L*
ax0  = fig.add_subplot(gs[0, 0])
vmax = np.abs(L_star).max()
im0  = ax0.imshow(L_star, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
ax0.set_title('True L*', fontsize=11, fontweight='bold')
ax0.set_xlabel('Asset'); ax0.set_ylabel('Asset')
plt.colorbar(im0, ax=ax0, fraction=0.046)

# 每个 λ_L 下的 L̂
for i, r_ in enumerate(results[:n_show]):
    ax = fig.add_subplot(gs[0, i+1])
    if r_['status'] == 'failed':
        ax.text(0.5, 0.5, 'FAILED', ha='center', va='center',
                transform=ax.transAxes, color='red', fontsize=12)
    else:
        im = ax.imshow(r_['L_hat'], cmap='RdBu_r',
                       vmin=-vmax, vmax=vmax, aspect='auto')
        plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"λ_L={r_['lam_L']:.0e}\nrel={r_.get('rel_frob_error',np.nan):.3f}",
                 fontsize=9)
    ax.set_xlabel('Asset')
    if i == 0:
        ax.set_ylabel('Asset')

# 下排三张曲线图
gs_lower = gridspec.GridSpecFromSubplotSpec(
    1, 3, subplot_spec=gs[1, :], wspace=0.3)

if valid:
    lams        = [r_['lam_L'] for r_ in valid]
    rel_errs    = [r_['rel_frob_error'] for r_ in valid]
    L_norms     = [r_['L_hat_norm'] / L_star_norm for r_ in valid]
    angles      = [r_['subspace_angle'] for r_ in valid]
    ranks       = [r_['rank_L_hat'] for r_ in valid]
    L_errs      = [r_['L_frob_error'] for r_ in valid]
    S_errs      = [r_['S_frob_error'] for r_ in valid]

    # 图1: 误差 vs λ_L
    ax_a = fig.add_subplot(gs_lower[0, 0])
    ax_a.plot(lams, rel_errs, 'o-', linewidth=2, color='#2196F3', label='Total rel.error')
    ax_a.plot(lams, L_errs,  's--', linewidth=1.5, color='#4CAF50', label='L error')
    ax_a.plot(lams, S_errs,  '^--', linewidth=1.5, color='#FF9800', label='S error')
    ax_a.set_xscale('log')
    ax_a.set_xlabel('λ_L', fontsize=10)
    ax_a.set_ylabel('Relative Frobenius Error', fontsize=10)
    ax_a.set_title('Recovery Error vs. λ_L', fontsize=11)
    ax_a.legend(fontsize=8); ax_a.grid(True, alpha=0.3)

    # 图2: ||L̂||/||L*|| vs λ_L  (诊断 L 是否被压扁)
    ax_b = fig.add_subplot(gs_lower[0, 1])
    ax_b.plot(lams, L_norms, 'o-', linewidth=2, color='#9C27B0')
    ax_b.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='Ideal')
    ax_b.set_xscale('log')
    ax_b.set_xlabel('λ_L', fontsize=10)
    ax_b.set_ylabel('||L̂||_F / ||L*||_F', fontsize=10)
    ax_b.set_title('L̂ Magnitude vs. λ_L\n(=1 means correct scale)', fontsize=11)
    ax_b.legend(fontsize=8); ax_b.grid(True, alpha=0.3)

    # 图3: 因子角度 + 数值秩 vs λ_L
    ax_c = fig.add_subplot(gs_lower[0, 2])
    ax_c.plot(lams, angles, 'o-', linewidth=2, color='#F44336', label='Subspace angle')
    ax_c.set_xscale('log')
    ax_c.set_xlabel('λ_L', fontsize=10)
    ax_c.set_ylabel('Max principal angle (deg)', fontsize=10, color='#F44336')
    ax_c.tick_params(axis='y', labelcolor='#F44336')
    ax_c.set_title('Subspace Angle & rank(L̂) vs. λ_L', fontsize=11)
    ax_c.grid(True, alpha=0.3)

    # 双 y 轴显示 rank
    ax_c2 = ax_c.twinx()
    ax_c2.plot(lams, ranks, 's--', linewidth=1.5, color='#3F51B5', label='rank(L̂)')
    ax_c2.axhline(y=r, color='gray', linestyle=':', linewidth=1)
    ax_c2.set_ylabel(f'rank(L̂)  (true r={r})', fontsize=10, color='#3F51B5')
    ax_c2.tick_params(axis='y', labelcolor='#3F51B5')

    # 合并 legend
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='best')

plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n图像已保存: {output_path}")
print(f"\n{'='*55}\ncov_lambda_scan.py 完毕\n{'='*55}")
