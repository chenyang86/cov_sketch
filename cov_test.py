"""
cov_test.py — 快速验证版本
==========================
目的  : 1-5 分钟内验证估计量能否正常恢复 Sigma*
运行  : python cov_test.py
输出  : cov_test_results.png

参数设计原则: 小 p, 小扫描网格, 快速出结果
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import product as iproduct
import sys
from cov_core import (
    ProgressBar,
    generate_true_covariance,
    generate_W,
    generate_observations,
    solve_estimator,
    compute_diagnostics,
    compute_alpha_numerical,
    evaluate_recovery,
    plot_heatmaps,
    plot_sweep_results,
)

# ============================================================
# 参数 — 在此处修改
# ============================================================

# ---- 资产空间 ----
p         = 20      # 资产数量
r         = 2       # 低秩秩数 (公共因子)
s_density = 2       # 稀疏部分每行非零元数

# ---- 信号结构 ----
signal_strength  = 5.0
eigen_decay      = 2.0
sparse_magnitude = 0.3
mu_incoherence   = 2.0

# ---- 单点运行参数 ----
T      = 300        # 时间序列长度
m      = 12          # 组合数量
W_type = 'clo'      # 'random' / 'clo' / 'degenerate'
clo_loans_per_deal = 10
clo_overlap_rate   = 0.3

# ---- 惩罚参数 (None = 自动校准 lambda ≈ sqrt(m/T)) ----
lambda_L     = None
lambda_S     = None
lambda_scale = 0.003

# ---- 扫描网格 (保持小规模) ----
sweep_T      = [50, 150, 300]
sweep_m      = [5, 8, 12]
sweep_W_type = ['random', 'clo', 'degenerate']
n_trials     = 2

# ---- alpha 估计精度 ----
alpha_n_trials = 30     # 快速版用 30; 精确版用 200

# ---- 其他 ----
seed        = 42

# 输出文件名带时间戳, 避免重复运行覆盖
from datetime import datetime
_timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
output_path = f'cov_test_results_{_timestamp}.png'

# ============================================================
np.random.seed(seed)
print(f"\n{'='*55}")
print(f"cov_test.py — 快速验证")
print(f"  p={p}, r={r}, s={s_density}")
print(f"  sweep_T={sweep_T}, sweep_m={sweep_m}")
print(f"  n_trials={n_trials}, alpha_n_trials={alpha_n_trials}")
print(f"{'='*55}\n")


# ============================================================
# 单点运行
# ============================================================

print(f"--- 单点运行 (W={W_type}, m={m}, T={T}) ---\n")

Sigma_star, L_star, S_star, U_true = generate_true_covariance(
    p, r, s_density, signal_strength, eigen_decay,
    sparse_magnitude, mu_incoherence, seed=seed, verbose=True)

W = generate_W(m, p, W_type, clo_loans_per_deal,
               clo_overlap_rate, seed=seed+1, verbose=True)

S_Y, _, _ = generate_observations(Sigma_star, W, T, seed=seed+2, verbose=True)

# lam   = np.sqrt(m / T) * lambda_scale
W_scale = np.linalg.norm(W, ord=2) ** 2
lam     = np.sqrt(m / T) * lambda_scale / W_scale
lam_L = lambda_L or lam
lam_S = lambda_S or lam
print(f"\n  惩罚参数: lambda_L = lambda_S = {lam_L:.4f}")

L_hat, S_hat, Sigma_hat, status = solve_estimator(
    S_Y, W, lam_L, lam_S, verbose=True)

diag = compute_diagnostics(W, U_true, s_density, verbose=True)

# alpha 计算开启 verbose, 显示采样进度
alpha = compute_alpha_numerical(W, r, s_density,
                                 n_trials=alpha_n_trials, verbose=True)

metrics = evaluate_recovery(Sigma_hat, L_hat, S_hat,
                             Sigma_star, L_star, S_star, U_true, verbose=True)


# ============================================================
# 参数扫描 (带进度条)
# ============================================================

print(f"\n{'='*55}")
print(f"参数扫描")
print(f"{'='*55}")

tasks = [
    (wt, m_, T_, tr)
    for wt, m_, T_ in iproduct(sweep_W_type, sweep_m, sweep_T)
    if m_ < p
    for tr in range(n_trials)
]
total = len(tasks)
print(f"\n共 {total} 个任务"
      f"  ({len(sweep_W_type)} W × {len([m_ for m_ in sweep_m if m_<p])} m"
      f" × {len(sweep_T)} T × {n_trials} trials)\n")

bar         = ProgressBar(total, prefix='扫描进度')
results     = []
alpha_cache = {}
diag_cache  = {}

for count, (wt, m_, T_, tr) in enumerate(tasks, 1):
    ck   = (wt, m_)
    tsed = seed + count * 97
    bar.update(count, suffix=f'W={wt} m={m_} T={T_} trial={tr+1}')
    try:
        W_ = generate_W(m_, p, wt, clo_loans_per_deal,
                        clo_overlap_rate, seed=tsed, verbose=False)
        S_Y_, _, _ = generate_observations(Sigma_star, W_, T_,
                                            seed=tsed+1, verbose=False)
        lam_   = np.sqrt(m_ / T_) * lambda_scale
        lam_L_ = lambda_L or lam_
        lam_S_ = lambda_S or lam_

        # alpha 和诊断只算第一个 trial, 后续复用
        if ck not in alpha_cache:
            alpha_cache[ck] = compute_alpha_numerical(
                W_, r, s_density, n_trials=alpha_n_trials, verbose=False)
            diag_cache[ck]  = compute_diagnostics(
                W_, U_true, s_density, verbose=False)

        L_h, S_h, Sig_h, st = solve_estimator(
            S_Y_, W_, lam_L_, lam_S_, verbose=False)
        met = evaluate_recovery(Sig_h, L_h, S_h,
                                 Sigma_star, L_star, S_star, U_true, verbose=False)

        results.append({'W_type': wt, 'm': m_, 'T': T_, 'trial': tr,
                         'alpha': alpha_cache[ck], 'status': st,
                         **met, **diag_cache[ck]})

    except Exception as e:
        sys.stdout.write(f"\n  [跳过] {wt} m={m_} T={T_}: {e}\n")
        sys.stdout.flush()

bar.done()
print(f"有效记录: {len(results)} / {total}")


# ============================================================
# 可视化
# ============================================================

fig = plt.figure(figsize=(18, 12))
fig.suptitle(f'cov_test.py — Quick Verification  (p={p}, r={r}, s={s_density})',
             fontsize=13, fontweight='bold', y=0.99)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

plot_heatmaps(Sigma_star, Sigma_hat, fig, gs_row=[gs[0,0], gs[0,1], gs[0,2]])

if results:
    plot_sweep_results(results, sweep_W_type, fig, gs_row=[gs[1,0], gs[1,1], gs[1,2]])
else:
    for c in range(3):
        ax = fig.add_subplot(gs[1, c])
        ax.text(0.5, 0.5, '(no sweep data)', ha='center', va='center',
                transform=ax.transAxes, color='gray')

plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"\n图像已保存: {output_path}")
print(f"\n{'='*55}\ncov_test.py 完毕\n{'='*55}")
