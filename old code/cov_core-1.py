"""
cov_core.py — 共享核心函数库
被 cov_test.py 和 cov_full.py 导入使用
包含: Module 1-6 (数据生成、求解、诊断、评估) + 进度条工具
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time, sys, warnings
warnings.filterwarnings('ignore')


# ============================================================
# 进度条工具
# ============================================================

class ProgressBar:
    """
    纯终端进度条, 无第三方依赖.
    用法:
        bar = ProgressBar(total=100, prefix='扫描')
        for i, item in enumerate(items, 1):
            bar.update(i, suffix=f'当前: {item}')
        bar.done()
    """
    def __init__(self, total, prefix='进度', bar_len=35):
        self.total, self.prefix, self.bar_len = total, prefix, bar_len
        self.start = time.time()

    def update(self, current, suffix=''):
        filled  = int(self.bar_len * current / self.total)
        bar     = '█' * filled + '░' * (self.bar_len - filled)
        pct     = current / self.total * 100
        elapsed = time.time() - self.start
        eta     = elapsed / current * (self.total - current) if current > 0 else 0
        sys.stdout.write(
            f"\r{self.prefix} [{bar}] {pct:5.1f}%"
            f" ({current}/{self.total})"
            f"  用时{elapsed:.0f}s  剩余≈{eta:.0f}s"
            f"  {suffix}"
        )
        sys.stdout.flush()

    def done(self):
        elapsed = time.time() - self.start
        sys.stdout.write(f"\n完成! 总用时 {elapsed:.1f}s\n")
        sys.stdout.flush()


# ============================================================
# MODULE 1 — 生成真实协方差矩阵 Sigma* = L* + S*
# ============================================================

def generate_true_covariance(p, r, s_density, signal_strength,
                              eigen_decay, sparse_magnitude,
                              mu_incoherence, seed=None, verbose=True):
    """
    生成满足 POET 结构假设的 Sigma* = L* + S*

    L* : 低秩正半定, 特征值按幂律衰减
    S* : 行稀疏对称矩阵

    返回: Sigma_star, L_star, S_star, U_true
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    # 低秩部分
    U_raw = rng.randn(p, r)
    U, _  = np.linalg.qr(U_raw)
    U     = U[:, :r]
    incoherence = np.max(np.sum(U**2, axis=1)) * p / r
    eigenvalues = signal_strength * np.array([(k+1)**(-eigen_decay) for k in range(r)])
    L_star = U @ np.diag(eigenvalues) @ U.T

    # 稀疏部分
    S_star = np.zeros((p, p))
    for i in range(p):
        cols = rng.choice([j for j in range(p) if j != i],
                          size=min(s_density, p-1), replace=False)
        for j in cols:
            v = rng.uniform(-sparse_magnitude, sparse_magnitude)
            S_star[i, j] = v
            S_star[j, i] = v

    # 保证正定
    Sigma_star = L_star + S_star
    min_eig = np.min(np.linalg.eigvalsh(Sigma_star))
    if min_eig <= 0:
        shift = abs(min_eig) + 0.1
        Sigma_star += shift * np.eye(p)
        S_star     += shift * np.eye(p)

    if verbose:
        print(f"[Module 1] Sigma* 生成完毕")
        print(f"  p={p}, r={r}, s_density={s_density}")
        print(f"  L* 特征值: {eigenvalues.round(3)}")
        print(f"  S* 非零率: {(S_star != 0).sum()/p**2:.3f}")
        print(f"  非相干性 mu: {incoherence:.3f}")
        print(f"  Sigma* 最小特征值: {np.min(np.linalg.eigvalsh(Sigma_star)):.4f}")

    return Sigma_star, L_star, S_star, U


# ============================================================
# MODULE 2 — 构造观测矩阵 W
# ============================================================

def generate_W(m, p, W_type, clo_loans_per_deal=30,
               clo_overlap_rate=0.3, seed=None, verbose=True):
    """
    生成 W ∈ R^{m×p}

    'random'    : 随机高斯权重, 行归一化 (理论 baseline)
    'clo'       : CLO 风格 (非负、稀疏、行归一化、deal 间有重叠)
    'degenerate': 退化 (所有行近似相同, recoverability ≈ 0)
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    if W_type == 'random':
        W_raw = np.abs(rng.randn(m, p))
        W = W_raw / W_raw.sum(axis=1, keepdims=True)

    elif W_type == 'clo':
        W   = np.zeros((m, p))
        lpd = min(clo_loans_per_deal, p)
        pool = rng.choice(p, size=lpd, replace=False)
        for i in range(m):
            if i > 0:
                n_keep = int(lpd * clo_overlap_rate)
                kept   = pool[rng.choice(len(pool), size=n_keep, replace=False)]
                rem    = list(set(range(p)) - set(kept.tolist()))
                n_new  = lpd - n_keep
                new    = (rng.choice(rem, size=n_new, replace=False)
                          if len(rem) >= n_new else np.array(rem))
                pool   = np.concatenate([kept, new])
            wts = rng.uniform(0.5, 2.0, size=len(pool))
            W[i, pool] = wts
        rs = W.sum(axis=1, keepdims=True)
        W  = W / np.where(rs == 0, 1, rs)

    elif W_type == 'degenerate':
        base = np.abs(rng.randn(p))
        base /= base.sum()
        W = np.abs(np.tile(base, (m, 1)) + rng.randn(m, p) * 0.01)
        W = W / W.sum(axis=1, keepdims=True)

    else:
        raise ValueError(f"未知 W_type: {W_type}")

    if verbose:
        print(f"[Module 2] W 生成完毕 (类型: {W_type})")
        print(f"  m={m}, p={p}, 压缩比 p/m={p/m:.1f}")
        print(f"  W 稀疏率: {(W==0).mean():.3f}")
        print(f"  W 奇异值 (前5): {np.linalg.svd(W, compute_uv=False)[:5].round(4)}")

    return W


# ============================================================
# MODULE 3 — 生成观测数据
# ============================================================

def generate_observations(Sigma_star, W, T, seed=None, verbose=True):
    """
    X_t ~ N(0, Sigma*),  Y_t = W X_t

    返回: S_Y (样本协方差), Sigma_Y (真实观测协方差), E (噪声)
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
    p   = Sigma_star.shape[0]
    L   = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p))
    X   = L @ rng.randn(p, T)
    Y   = W @ X
    Yc  = Y - Y.mean(axis=1, keepdims=True)
    S_Y     = (Yc @ Yc.T) / T
    Sigma_Y = W @ Sigma_star @ W.T
    E       = S_Y - Sigma_Y

    if verbose:
        print(f"[Module 3] 观测数据生成")
        print(f"  T={T}, m={W.shape[0]}")
        print(f"  ||E||_op={np.linalg.norm(E,2):.4f}"
              f"  sqrt(m/T)={np.sqrt(W.shape[0]/T):.4f}")

    return S_Y, Sigma_Y, E


# ============================================================
# MODULE 4 — 求解估计量 (CVXPY)
# ============================================================

def solve_estimator(S_Y, W, lambda_L, lambda_S, verbose=True):
    """
    min_{L,S}  (1/2)||S_Y - W(L+S)W^T||_F^2
               + lambda_L * tr(L) + lambda_S * ||S||_{1,off}
    s.t.  L >= 0,  L+S >= 0

    返回: L_hat, S_hat, Sigma_hat, status
    """
    try:
        import cvxpy as cp
    except ImportError:
        raise ImportError("请安装: pip install cvxpy")

    m, p  = W.shape
    L     = cp.Variable((p, p), symmetric=True)
    S     = cp.Variable((p, p), symmetric=True)
    S_od  = S - cp.diag(cp.diag(S))
    obj   = cp.Minimize(
        0.5 * cp.sum_squares(S_Y - W @ (L + S) @ W.T)
        + lambda_L * cp.trace(L)
        + lambda_S * cp.norm1(S_od)
    )
    prob  = cp.Problem(obj, [L >> 0, L + S >> 0])

    try:
        prob.solve(solver=cp.SCS, eps=1e-4, max_iters=5000, verbose=False)
    except Exception:
        try:
            prob.solve(solver=cp.ECOS, verbose=False)
        except Exception:
            return None, None, None, 'failed'

    if L.value is None:
        return None, None, None, prob.status

    L_hat, S_hat = L.value, S.value

    if verbose:
        print(f"[Module 4] 求解完毕 (状态: {prob.status})")
        print(f"  L_hat 数值秩: {np.sum(np.linalg.eigvalsh(L_hat) > 1e-4)}")
        print(f"  S_hat 非零率: {(np.abs(S_hat) > 1e-4).mean():.3f}")

    return L_hat, S_hat, L_hat + S_hat, prob.status


# ============================================================
# MODULE 5 — 可恢复性诊断
# ============================================================

def compute_diagnostics(W, U_true, s, n_groups=4, verbose=True):
    """
    phi_fac : sigma_min(WU)          因子空间覆盖     (越大越好)
    phi_exp : min |N(A)|/|A|         稀疏支撑可辨别性 (越大越好)
    mu_kron : Kronecker 相干性        (越小越好)
    phi_fam : 跨类别异质性            (越大越好)
    """
    m, p = W.shape

    phi_fac = np.linalg.svd(W @ U_true, compute_uv=False).min()

    rng0    = np.random.RandomState(0)
    phi_exp = min(
        np.any(W[:, rng0.choice(p, size=min(s, p), replace=False)] > 1e-8,
               axis=1).sum() / min(s, p)
        for _ in range(50)
    )

    rng1, cohs, pairs = np.random.RandomState(1), [], set()
    while len(cohs) < min(200, p*(p-1)//2):
        a, b = rng1.choice(p, 2, replace=False)
        if (a, b) in pairs or (b, a) in pairs:
            continue
        pairs.add((a, b))
        c, d   = rng1.choice(p, 2, replace=False)
        Ca, Cc = W[:, a] * W[:, b], W[:, c] * W[:, d]
        na, nc = np.linalg.norm(Ca), np.linalg.norm(Cc)
        if na > 1e-10 and nc > 1e-10:
            cohs.append(abs(Ca @ Cc) / (na * nc))
    mu_kron = np.mean(cohs) if cohs else 1.0

    gs      = m // n_groups
    G       = np.array([W[g*gs:(g+1)*gs if g < n_groups-1 else m].mean(0)
                        for g in range(n_groups)])
    phi_fam = np.sqrt(np.linalg.eigvalsh(G @ G.T).min())

    diag = {'phi_fac': phi_fac, 'phi_exp': phi_exp,
            'mu_kron': mu_kron, 'phi_fam': phi_fam}

    if verbose:
        print(f"[Module 5] 可恢复性诊断:")
        print(f"  phi_fac={phi_fac:.4f} (越大越好)"
              f"  phi_exp={phi_exp:.4f} (越大越好)")
        print(f"  mu_kron={mu_kron:.4f} (越小越好)"
              f"  phi_fam={phi_fam:.4f} (越大越好)")

    return diag


# def compute_alpha_numerical(W, r, s, n_trials=50, seed=0):
#     """
#     蒙特卡洛近似 alpha(W) = inf_{Delta in T, ||Delta||=1} ||W Delta W^T||_F
#     n_trials=50 适合快速运行; 精确估计用 200
#     """
#     rng   = np.random.RandomState(seed)
#     m, p  = W.shape
#     min_r = np.inf

#     for _ in range(n_trials):
#         rd  = rng.randint(1, 2*r+1)
#         Ud  = rng.randn(p, rd)
#         DL  = Ud @ np.diag(rng.randn(rd)) @ Ud.T
#         DS  = np.zeros((p, p))
#         for i in range(p):
#             cols = rng.choice([j for j in range(p) if j != i],
#                               size=min(2*s, p-1), replace=False)
#             for j, v in zip(cols, rng.randn(len(cols))):
#                 DS[i, j] = v
#                 DS[j, i] = v
#         D  = DL + DS
#         nm = np.linalg.norm(D, 'fro')
#         if nm < 1e-10:
#             continue
#         D    /= nm
#         min_r = min(min_r, np.linalg.norm(W @ D @ W.T, 'fro'))

#     return min_r

def compute_alpha_numerical(W, r, s, n_trials=50, seed=0, verbose=False):
    rng   = np.random.RandomState(seed)
    m, p  = W.shape
    min_r = np.inf

    if verbose:
        print(f"  计算 alpha(W): {n_trials} 次蒙特卡洛采样", flush=True)

    for i in range(n_trials):
        if verbose and (i+1) % 5 == 0:
            sys.stdout.write(f"\r  alpha 采样进度: {i+1}/{n_trials}  当前 alpha≈{min_r:.4f}")
            sys.stdout.flush()

        rd  = rng.randint(1, 2*r+1)
        Ud  = rng.randn(p, rd)
        DL  = Ud @ np.diag(rng.randn(rd)) @ Ud.T
        DS  = np.zeros((p, p))
        for ii in range(p):
            cols = rng.choice([j for j in range(p) if j != ii],
                              size=min(2*s, p-1), replace=False)
            for j, v in zip(cols, rng.randn(len(cols))):
                DS[ii, j] = v
                DS[j, ii] = v
        D  = DL + DS
        nm = np.linalg.norm(D, 'fro')
        if nm < 1e-10:
            continue
        D    /= nm
        min_r = min(min_r, np.linalg.norm(W @ D @ W.T, 'fro'))

    if verbose:
        sys.stdout.write(f"\r  alpha(W) = {min_r:.4f}  ({n_trials} 次采样完毕)\n")
        sys.stdout.flush()

    return min_r


# ============================================================
# MODULE 6 — 评估恢复质量
# ============================================================

def evaluate_recovery(Sigma_hat, L_hat, S_hat,
                       Sigma_star, L_star, S_star, U_true, verbose=True):
    """
    rel_frob_error  : ||Sigma_hat - Sigma*||_F / ||Sigma*||_F
    L/S_frob_error  : 分量相对误差
    subspace_angle  : 因子空间最大主角度 (度, 越小越好)
    precision/recall: 稀疏支撑集精确率/召回率
    """
    _nan = {k: np.nan for k in ['rel_frob_error', 'frob_error',
                                  'subspace_angle', 'support_precision',
                                  'support_recall', 'L_frob_error', 'S_frob_error']}
    if Sigma_hat is None:
        return _nan

    p, r = Sigma_star.shape[0], U_true.shape[1]
    fe   = np.linalg.norm(Sigma_hat - Sigma_star, 'fro')
    rfe  = fe / np.linalg.norm(Sigma_star, 'fro')
    Lfe  = np.linalg.norm(L_hat - L_star, 'fro') / np.linalg.norm(L_star, 'fro')
    Sfe  = np.linalg.norm(S_hat - S_star, 'fro') / np.linalg.norm(S_star, 'fro')

    ev, evec = np.linalg.eigh(L_hat)
    Uh   = evec[:, np.argsort(ev)[::-1][:r]]
    sv   = np.clip(np.linalg.svd(U_true.T @ Uh, compute_uv=False), -1, 1)
    ang  = np.arccos(sv).max() * 180 / np.pi

    thr = 1e-3
    dm  = ~np.eye(p, dtype=bool)
    ts  = (np.abs(S_star) > thr) & dm
    es  = (np.abs(S_hat)  > thr) & dm
    tp  = (ts & es).sum()
    fp  = (~ts & es).sum()
    fn  = (ts & ~es).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    res = dict(frob_error=fe, rel_frob_error=rfe,
               L_frob_error=Lfe, S_frob_error=Sfe,
               subspace_angle=ang,
               support_precision=prec, support_recall=rec)

    if verbose:
        print(f"[Module 6] 恢复质量评估:")
        print(f"  ||Sigma_hat - Sigma*||_F / ||Sigma*||_F = {rfe:.4f}")
        print(f"  ||L_hat - L*||_F    / ||L*||_F          = {Lfe:.4f}")
        print(f"  ||S_hat - S*||_F    / ||S*||_F          = {Sfe:.4f}")
        print(f"  因子空间最大主角度  = {ang:.2f} 度")
        print(f"  稀疏支撑 精确率/召回率 = {prec:.3f} / {rec:.3f}")

    return res


# ============================================================
# 共享绘图工具
# ============================================================

def plot_heatmaps(Sigma_star, Sigma_hat, fig, gs_row=0):
    """上排三张热图: 真实 / 估计 / 误差"""
    vmax = np.abs(Sigma_star).max()

    ax1 = fig.add_subplot(gs_row[0])
    im1 = ax1.imshow(Sigma_star, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax1.set_title('True Sigma*', fontsize=11)
    ax1.set_xlabel('Asset'); ax1.set_ylabel('Asset')
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    ax2 = fig.add_subplot(gs_row[1])
    if Sigma_hat is not None:
        im2 = ax2.imshow(Sigma_hat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        plt.colorbar(im2, ax=ax2, fraction=0.046)
    else:
        ax2.text(0.5, 0.5, 'Solver Failed', ha='center', va='center',
                 transform=ax2.transAxes, color='red', fontsize=12)
    ax2.set_title('Estimated Sigma_hat', fontsize=11)
    ax2.set_xlabel('Asset'); ax2.set_ylabel('Asset')

    ax3 = fig.add_subplot(gs_row[2])
    if Sigma_hat is not None:
        err = Sigma_hat - Sigma_star
        ve  = np.abs(err).max()
        re  = np.linalg.norm(err, 'fro') / np.linalg.norm(Sigma_star, 'fro')
        im3 = ax3.imshow(err, cmap='RdBu_r', vmin=-ve, vmax=ve, aspect='auto')
        ax3.set_title(f'Error  (rel={re:.3f})', fontsize=11)
        plt.colorbar(im3, ax=ax3, fraction=0.046)
    ax3.set_xlabel('Asset'); ax3.set_ylabel('Asset')


def plot_sweep_results(results, sweep_W_type, fig, gs_row):
    """下排三张扫描结果图: 误差 vs T / alpha / m"""
    colors = {'random': '#2196F3', 'clo': '#4CAF50', 'degenerate': '#F44336'}
    labels = {'random': 'Random W', 'clo': 'CLO-style W', 'degenerate': 'Degenerate W'}

    def grp(results, wt, key, metric):
        ks = sorted(set(r[key] for r in results if r['W_type'] == wt))
        ms, ss = [], []
        for k in ks:
            vs = [r[metric] for r in results
                  if r['W_type'] == wt and r[key] == k
                  and not np.isnan(r.get(metric, np.nan))]
            ms.append(np.mean(vs) if vs else np.nan)
            ss.append(np.std(vs)  if vs else 0.0)
        return ks, ms, ss

    # 误差 vs T
    ax4 = fig.add_subplot(gs_row[0])
    for wt in sweep_W_type:
        ks, ms, ss = grp(results, wt, 'T', 'rel_frob_error')
        if not ks: continue
        ax4.plot(ks, ms, 'o-', color=colors[wt], label=labels[wt], linewidth=2)
        ax4.fill_between(ks, [m-s for m, s in zip(ms, ss)],
                         [m+s for m, s in zip(ms, ss)],
                         color=colors[wt], alpha=0.15)
    ax4.set_xlabel('T (sample size)', fontsize=10)
    ax4.set_ylabel('Rel. Frob. Error', fontsize=10)
    ax4.set_title('Recovery Error vs. T', fontsize=11)
    ax4.legend(fontsize=8); ax4.set_xscale('log'); ax4.grid(True, alpha=0.3)

    # 误差 vs alpha(W) — Theorem 2 验证
    ax5 = fig.add_subplot(gs_row[1])
    for wt in sweep_W_type:
        pts = [(r['alpha'], r['rel_frob_error']) for r in results
               if r['W_type'] == wt
               and not np.isnan(r.get('rel_frob_error', np.nan))
               and not np.isnan(r.get('alpha', np.nan))]
        if not pts: continue
        xs, ys = zip(*pts)
        ax5.scatter(xs, ys, color=colors[wt], label=labels[wt], alpha=0.65, s=45)
    ax5.set_xlabel('alpha(W)', fontsize=10)
    ax5.set_ylabel('Rel. Frob. Error', fontsize=10)
    ax5.set_title('Error vs. alpha(W)\n(Theorem 2 verification)', fontsize=11)
    ax5.legend(fontsize=8); ax5.grid(True, alpha=0.3)

    # 误差 vs m
    ax6 = fig.add_subplot(gs_row[2])
    for wt in sweep_W_type:
        ks, ms, ss = grp(results, wt, 'm', 'rel_frob_error')
        if not ks: continue
        ax6.plot(ks, ms, 'o-', color=colors[wt], label=labels[wt], linewidth=2)
        ax6.fill_between(ks, [m-s for m, s in zip(ms, ss)],
                         [m+s for m, s in zip(ms, ss)],
                         color=colors[wt], alpha=0.15)
    ax6.set_xlabel('m (portfolios)', fontsize=10)
    ax6.set_ylabel('Rel. Frob. Error', fontsize=10)
    ax6.set_title('Recovery Error vs. m', fontsize=11)
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.3)
