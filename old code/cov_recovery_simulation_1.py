"""
Covariance Recovery from Portfolio Observations — Simulation Study
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import product as iproduct
import time, sys, os, warnings
warnings.filterwarnings('ignore')

# ============================================================
# MODULE 0 — 参数设置
# ============================================================
#
# 切换运行模式 (终端):
#   python cov_recovery_simulation.py             # 使用下方 PRESET 默认值
#   MODE=test python cov_recovery_simulation.py   # 小样本测试 (~1-3 分钟)
#   MODE=full python cov_recovery_simulation.py   # 正式计算  (~30-90 分钟)
#
# 或者直接修改下方 PRESET = 'test' 或 'full'
# ============================================================

PRESET = os.environ.get('MODE', 'test')

# ---- 预设 A: 小样本测试 (~1-3 分钟) ----
TEST_CONFIG = dict(
    p=20, r=2, s_density=2,
    signal_strength=5.0, eigen_decay=2.0,
    sparse_magnitude=0.3, mu_incoherence=2.0,
    T=150, m=8, W_type='clo',
    clo_loans_per_deal=10, clo_overlap_rate=0.3,
    lambda_L=None, lambda_S=None, lambda_scale=1.0,
    run_sweep=True,
    sweep_T=[50, 150],
    sweep_m=[5, 8],
    sweep_W_type=['random', 'clo', 'degenerate'],
    n_trials=2,
    seed=42,
    output_path='cov_recovery_results_test.png',
)

# ---- 预设 B: 正式计算 (~30-90 分钟) ----
FULL_CONFIG = dict(
    p=50, r=4, s_density=4,
    signal_strength=5.0, eigen_decay=2.0,
    sparse_magnitude=0.3, mu_incoherence=2.0,
    T=300, m=15, W_type='clo',
    clo_loans_per_deal=20, clo_overlap_rate=0.3,
    lambda_L=None, lambda_S=None, lambda_scale=1.0,
    run_sweep=True,
    sweep_T=[50, 100, 200, 500],
    sweep_m=[5, 10, 15, 30],
    sweep_W_type=['random', 'clo', 'degenerate'],
    n_trials=5,
    seed=42,
    output_path='cov_recovery_results_full.png',
)

_cfg_dict = TEST_CONFIG if PRESET == 'test' else FULL_CONFIG

class Config:
    pass

for _k, _v in _cfg_dict.items():
    setattr(Config, _k, _v)

np.random.seed(Config.seed)

print(f"\n{'='*60}")
print(f"运行模式: {'小样本测试 (test)' if PRESET=='test' else '正式计算 (full)'}")
print(f"  p={Config.p}, r={Config.r}, s={Config.s_density}")
print(f"  sweep_T={Config.sweep_T}, sweep_m={Config.sweep_m}")
print(f"  n_trials={Config.n_trials}, run_sweep={Config.run_sweep}")
print(f"  输出文件: {Config.output_path}")
print(f"{'='*60}\n")


# ============================================================
# 进度条工具
# ============================================================

class ProgressBar:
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
            f"\r{self.prefix} [{bar}] {pct:5.1f}% ({current}/{self.total})"
            f"  用时{elapsed:.0f}s  剩余≈{eta:.0f}s  {suffix}"
        )
        sys.stdout.flush()

    def done(self):
        sys.stdout.write(f"\n完成! 总用时 {time.time()-self.start:.1f}s\n")
        sys.stdout.flush()


# ============================================================
# MODULE 1 — 生成真实协方差矩阵 Sigma* = L* + S*
# ============================================================

def generate_true_covariance(p, r, s_density, signal_strength,
                              eigen_decay, sparse_magnitude,
                              mu_incoherence, seed=None, verbose=True):
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    U_raw = rng.randn(p, r)
    U, _  = np.linalg.qr(U_raw)
    U     = U[:, :r]
    incoherence = np.max(np.sum(U**2, axis=1)) * p / r
    eigenvalues = signal_strength * np.array([(k+1)**(-eigen_decay) for k in range(r)])
    L_star = U @ np.diag(eigenvalues) @ U.T

    S_star = np.zeros((p, p))
    for i in range(p):
        cols = rng.choice([j for j in range(p) if j != i],
                          size=min(s_density, p-1), replace=False)
        for j in cols:
            v = rng.uniform(-sparse_magnitude, sparse_magnitude)
            S_star[i, j] = v; S_star[j, i] = v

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
    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    if W_type == 'random':
        W_raw = np.abs(rng.randn(m, p))
        W = W_raw / W_raw.sum(axis=1, keepdims=True)

    elif W_type == 'clo':
        W = np.zeros((m, p))
        lpd  = min(clo_loans_per_deal, p)
        pool = rng.choice(p, size=lpd, replace=False)
        for i in range(m):
            if i > 0:
                n_keep = int(lpd * clo_overlap_rate)
                kept   = pool[rng.choice(len(pool), size=n_keep, replace=False)]
                rem    = list(set(range(p)) - set(kept.tolist()))
                n_new  = lpd - n_keep
                new    = rng.choice(rem, size=n_new, replace=False) if len(rem) >= n_new else np.array(rem)
                pool   = np.concatenate([kept, new])
            wts = rng.uniform(0.5, 2.0, size=len(pool))
            W[i, pool] = wts
        rs = W.sum(axis=1, keepdims=True)
        W  = W / np.where(rs == 0, 1, rs)

    elif W_type == 'degenerate':
        base = np.abs(rng.randn(p)); base /= base.sum()
        W    = np.abs(np.tile(base, (m, 1)) + rng.randn(m, p) * 0.01)
        W    = W / W.sum(axis=1, keepdims=True)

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
        print(f"  ||E||_op={np.linalg.norm(E,2):.4f}, sqrt(m/T)={np.sqrt(W.shape[0]/T):.4f}")
    return S_Y, Sigma_Y, E


# ============================================================
# MODULE 4 — 求解估计量 (CVXPY)
# ============================================================

def solve_estimator(S_Y, W, lambda_L, lambda_S, verbose=True):
    try:
        import cvxpy as cp
    except ImportError:
        raise ImportError("pip install cvxpy")

    m, p = W.shape
    L = cp.Variable((p, p), symmetric=True)
    S = cp.Variable((p, p), symmetric=True)
    S_od = S - cp.diag(cp.diag(S))
    obj  = cp.Minimize(
        0.5 * cp.sum_squares(S_Y - W @ (L+S) @ W.T)
        + lambda_L * cp.trace(L)
        + lambda_S * cp.norm1(S_od)
    )
    prob = cp.Problem(obj, [L >> 0, L + S >> 0])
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
    m, p = W.shape

    phi_fac = np.linalg.svd(W @ U_true, compute_uv=False).min()

    rng0 = np.random.RandomState(0)
    phi_exp = min(
        np.any(W[:, rng0.choice(p, size=min(s,p), replace=False)] > 1e-8, axis=1).sum() / min(s,p)
        for _ in range(50)
    )

    rng1, cohs, pairs = np.random.RandomState(1), [], set()
    while len(cohs) < min(200, p*(p-1)//2):
        a, b = rng1.choice(p, 2, replace=False)
        if (a,b) in pairs or (b,a) in pairs: continue
        pairs.add((a,b))
        c, d = rng1.choice(p, 2, replace=False)
        Ca, Cc = W[:,a]*W[:,b], W[:,c]*W[:,d]
        na, nc = np.linalg.norm(Ca), np.linalg.norm(Cc)
        if na > 1e-10 and nc > 1e-10:
            cohs.append(abs(Ca@Cc)/(na*nc))
    mu_kron = np.mean(cohs) if cohs else 1.0

    gs = m // n_groups
    G  = np.array([W[g*gs:(g+1)*gs if g<n_groups-1 else m].mean(0) for g in range(n_groups)])
    phi_fam = np.sqrt(np.linalg.eigvalsh(G @ G.T).min())

    diag = {'phi_fac': phi_fac, 'phi_exp': phi_exp, 'mu_kron': mu_kron, 'phi_fam': phi_fam}
    if verbose:
        print(f"[Module 5] 可恢复性诊断:")
        print(f"  phi_fac={phi_fac:.4f} (>大好)  phi_exp={phi_exp:.4f} (>大好)")
        print(f"  mu_kron={mu_kron:.4f} (<小好)  phi_fam={phi_fam:.4f} (>大好)")
    return diag


def compute_alpha_numerical(W, r, s, n_trials=200, seed=0):
    rng = np.random.RandomState(seed)
    m, p = W.shape
    min_r = np.inf
    for _ in range(n_trials):
        rd  = rng.randint(1, 2*r+1)
        Ud  = rng.randn(p, rd)
        DL  = Ud @ np.diag(rng.randn(rd)) @ Ud.T
        DS  = np.zeros((p,p))
        for i in range(p):
            cols = rng.choice([j for j in range(p) if j!=i], size=min(2*s,p-1), replace=False)
            for j,v in zip(cols, rng.randn(len(cols))):
                DS[i,j]=v; DS[j,i]=v
        D   = DL + DS
        nm  = np.linalg.norm(D,'fro')
        if nm < 1e-10: continue
        D  /= nm
        min_r = min(min_r, np.linalg.norm(W @ D @ W.T,'fro'))
    return min_r


# ============================================================
# MODULE 6 — 评估恢复质量
# ============================================================

def evaluate_recovery(Sigma_hat, L_hat, S_hat,
                       Sigma_star, L_star, S_star, U_true, verbose=True):
    _nan = {k: np.nan for k in ['rel_frob_error','frob_error','subspace_angle',
                                  'support_precision','support_recall',
                                  'L_frob_error','S_frob_error']}
    if Sigma_hat is None: return _nan

    p, r = Sigma_star.shape[0], U_true.shape[1]
    fe   = np.linalg.norm(Sigma_hat - Sigma_star, 'fro')
    rfe  = fe / np.linalg.norm(Sigma_star, 'fro')
    Lfe  = np.linalg.norm(L_hat - L_star, 'fro') / np.linalg.norm(L_star, 'fro')
    Sfe  = np.linalg.norm(S_hat - S_star, 'fro') / np.linalg.norm(S_star, 'fro')

    ev, evec = np.linalg.eigh(L_hat)
    Uh   = evec[:, np.argsort(ev)[::-1][:r]]
    sv   = np.clip(np.linalg.svd(U_true.T @ Uh, compute_uv=False), -1, 1)
    ang  = np.arccos(sv).max() * 180 / np.pi

    thr  = 1e-3
    dm   = ~np.eye(p, dtype=bool)
    ts   = (np.abs(S_star) > thr) & dm
    es   = (np.abs(S_hat)  > thr) & dm
    tp   = (ts & es).sum(); fp = (~ts & es).sum(); fn = (ts & ~es).sum()
    prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
    rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0

    res = dict(frob_error=fe, rel_frob_error=rfe, L_frob_error=Lfe,
               S_frob_error=Sfe, subspace_angle=ang,
               support_precision=prec, support_recall=rec)
    if verbose:
        print(f"[Module 6] 恢复质量评估:")
        print(f"  ||Sigma_hat-Sigma*||_F / ||Sigma*||_F = {rfe:.4f}")
        print(f"  ||L_hat-L*||_F / ||L*||_F = {Lfe:.4f}")
        print(f"  ||S_hat-S*||_F / ||S*||_F = {Sfe:.4f}")
        print(f"  因子空间最大主角度 = {ang:.2f} 度")
        print(f"  稀疏支撑 精确率/召回率 = {prec:.3f} / {rec:.3f}")
    return res


# ============================================================
# MODULE 7 — 参数扫描
# ============================================================

def run_parameter_sweep(cfg):
    print(f"\n{'='*60}\nMODULE 7 — 参数扫描实验\n{'='*60}")

    Sigma_star, L_star, S_star, U_true = generate_true_covariance(
        cfg.p, cfg.r, cfg.s_density, cfg.signal_strength,
        cfg.eigen_decay, cfg.sparse_magnitude, cfg.mu_incoherence,
        seed=cfg.seed, verbose=True)

    tasks = [(wt, m, T, tr)
             for wt, m, T in iproduct(cfg.sweep_W_type, cfg.sweep_m, cfg.sweep_T)
             if m < cfg.p
             for tr in range(cfg.n_trials)]
    total = len(tasks)
    print(f"\n共 {total} 个任务\n")

    bar         = ProgressBar(total, prefix='扫描进度')
    results     = []
    alpha_cache = {}
    diag_cache  = {}

    for count, (wt, m, T, tr) in enumerate(tasks, 1):
        ck   = (wt, m)
        tsed = cfg.seed + count * 97
        bar.update(count, suffix=f'W={wt} m={m} T={T} trial={tr+1}')
        try:
            W = generate_W(m, cfg.p, wt, cfg.clo_loans_per_deal,
                           cfg.clo_overlap_rate, seed=tsed, verbose=False)
            S_Y, _, _ = generate_observations(Sigma_star, W, T, seed=tsed+1, verbose=False)
            lam = np.sqrt(m/T) * cfg.lambda_scale
            lam_L = cfg.lambda_L or lam
            lam_S = cfg.lambda_S or lam
            if ck not in alpha_cache:
                alpha_cache[ck] = compute_alpha_numerical(W, cfg.r, cfg.s_density, n_trials=100)
                diag_cache[ck]  = compute_diagnostics(W, U_true, cfg.s_density, verbose=False)
            L_hat, S_hat, Sig_hat, status = solve_estimator(S_Y, W, lam_L, lam_S, verbose=False)
            metrics = evaluate_recovery(Sig_hat, L_hat, S_hat,
                                        Sigma_star, L_star, S_star, U_true, verbose=False)
            results.append({'W_type': wt, 'm': m, 'T': T, 'trial': tr,
                             'alpha': alpha_cache[ck], 'lambda': lam_L, 'status': status,
                             **metrics, **diag_cache[ck]})
        except Exception as e:
            sys.stdout.write(f"\n  [跳过] {wt} m={m} T={T}: {e}\n")
            sys.stdout.flush()

    bar.done()
    print(f"有效记录: {len(results)} / {total}")
    return results, Sigma_star, L_star, S_star, U_true


# ============================================================
# MODULE 8 — 可视化
# ============================================================

def plot_results(results, Sigma_star, L_star, S_star,
                 L_hat, S_hat, Sigma_hat, cfg):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Covariance Recovery from Portfolio Observations — Simulation Results',
                 fontsize=13, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
    vmax = np.abs(Sigma_star).max()

    ax1 = fig.add_subplot(gs[0,0])
    im1 = ax1.imshow(Sigma_star, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax1.set_title('True Sigma*', fontsize=11)
    ax1.set_xlabel('Asset'); ax1.set_ylabel('Asset')
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    ax2 = fig.add_subplot(gs[0,1])
    if Sigma_hat is not None:
        im2 = ax2.imshow(Sigma_hat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
        plt.colorbar(im2, ax=ax2, fraction=0.046)
    else:
        ax2.text(0.5, 0.5, 'Solver Failed', ha='center', va='center',
                 transform=ax2.transAxes, color='red')
    ax2.set_title('Estimated Sigma_hat', fontsize=11)
    ax2.set_xlabel('Asset'); ax2.set_ylabel('Asset')

    ax3 = fig.add_subplot(gs[0,2])
    if Sigma_hat is not None:
        err = Sigma_hat - Sigma_star
        ve  = np.abs(err).max()
        re  = np.linalg.norm(err,'fro') / np.linalg.norm(Sigma_star,'fro')
        im3 = ax3.imshow(err, cmap='RdBu_r', vmin=-ve, vmax=ve, aspect='auto')
        ax3.set_title(f'Error Sigma_hat-Sigma*  (rel={re:.3f})', fontsize=11)
        plt.colorbar(im3, ax=ax3, fraction=0.046)
    ax3.set_xlabel('Asset'); ax3.set_ylabel('Asset')

    colors = {'random': '#2196F3', 'clo': '#4CAF50', 'degenerate': '#F44336'}
    labels = {'random': 'Random W', 'clo': 'CLO-style W', 'degenerate': 'Degenerate W'}

    def grp(results, wt, key, metric):
        ks = sorted(set(r[key] for r in results if r['W_type']==wt))
        ms, ss = [], []
        for k in ks:
            vs = [r[metric] for r in results
                  if r['W_type']==wt and r[key]==k and not np.isnan(r.get(metric, np.nan))]
            ms.append(np.mean(vs) if vs else np.nan)
            ss.append(np.std(vs)  if vs else 0.0)
        return ks, ms, ss

    if results:
        ax4 = fig.add_subplot(gs[1,0])
        for wt in cfg.sweep_W_type:
            ks,ms,ss = grp(results,wt,'T','rel_frob_error')
            if not ks: continue
            ax4.plot(ks,ms,'o-',color=colors[wt],label=labels[wt],linewidth=2)
            ax4.fill_between(ks,[m-s for m,s in zip(ms,ss)],[m+s for m,s in zip(ms,ss)],
                             color=colors[wt],alpha=0.15)
        ax4.set_xlabel('T (sample size)',fontsize=10); ax4.set_ylabel('Rel. Frob. Error',fontsize=10)
        ax4.set_title('Recovery Error vs. T',fontsize=11)
        ax4.legend(fontsize=8); ax4.set_xscale('log'); ax4.grid(True,alpha=0.3)

        ax5 = fig.add_subplot(gs[1,1])
        for wt in cfg.sweep_W_type:
            pts = [(r['alpha'],r['rel_frob_error']) for r in results
                   if r['W_type']==wt
                   and not np.isnan(r.get('rel_frob_error',np.nan))
                   and not np.isnan(r.get('alpha',np.nan))]
            if not pts: continue
            xs,ys = zip(*pts)
            ax5.scatter(xs,ys,color=colors[wt],label=labels[wt],alpha=0.65,s=45)
        ax5.set_xlabel('alpha(W)',fontsize=10); ax5.set_ylabel('Rel. Frob. Error',fontsize=10)
        ax5.set_title('Error vs. alpha(W)\n(Theorem 2 verification)',fontsize=11)
        ax5.legend(fontsize=8); ax5.grid(True,alpha=0.3)

        ax6 = fig.add_subplot(gs[1,2])
        for wt in cfg.sweep_W_type:
            ks,ms,ss = grp(results,wt,'m','rel_frob_error')
            if not ks: continue
            ax6.plot(ks,ms,'o-',color=colors[wt],label=labels[wt],linewidth=2)
            ax6.fill_between(ks,[m-s for m,s in zip(ms,ss)],[m+s for m,s in zip(ms,ss)],
                             color=colors[wt],alpha=0.15)
        ax6.set_xlabel('m (portfolios)',fontsize=10); ax6.set_ylabel('Rel. Frob. Error',fontsize=10)
        ax6.set_title('Recovery Error vs. m',fontsize=11)
        ax6.legend(fontsize=8); ax6.grid(True,alpha=0.3)
    else:
        for pos in [gs[1,0],gs[1,1],gs[1,2]]:
            ax = fig.add_subplot(pos)
            ax.text(0.5,0.5,'(run_sweep=False, no sweep data)',
                    ha='center',va='center',transform=ax.transAxes,color='gray')

    plt.savefig(cfg.output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n[Module 8] 图像已保存: {cfg.output_path}")
    plt.close()


# ============================================================
# 主函数
# ============================================================

def main():
    cfg = Config()
    print(f"\n--- 单点运行 (W={cfg.W_type}, m={cfg.m}, T={cfg.T}) ---")

    Sigma_star, L_star, S_star, U_true = generate_true_covariance(
        cfg.p, cfg.r, cfg.s_density, cfg.signal_strength,
        cfg.eigen_decay, cfg.sparse_magnitude, cfg.mu_incoherence,
        seed=cfg.seed, verbose=True)

    W = generate_W(cfg.m, cfg.p, cfg.W_type, cfg.clo_loans_per_deal,
                   cfg.clo_overlap_rate, seed=cfg.seed+1, verbose=True)

    S_Y, _, _ = generate_observations(Sigma_star, W, cfg.T, seed=cfg.seed+2, verbose=True)

    lam = np.sqrt(cfg.m / cfg.T) * cfg.lambda_scale
    lam_L = cfg.lambda_L or lam
    lam_S = cfg.lambda_S or lam
    print(f"\n  惩罚参数: lambda_L = lambda_S = {lam_L:.4f}")

    L_hat, S_hat, Sigma_hat, status = solve_estimator(S_Y, W, lam_L, lam_S, verbose=True)
    diag  = compute_diagnostics(W, U_true, cfg.s_density, verbose=True)
    alpha = compute_alpha_numerical(W, cfg.r, cfg.s_density)
    print(f"  alpha(W) 数值估计: {alpha:.4f}")
    metrics = evaluate_recovery(Sigma_hat, L_hat, S_hat,
                                 Sigma_star, L_star, S_star, U_true, verbose=True)

    results = []
    if cfg.run_sweep:
        results, Sigma_star, L_star, S_star, U_true = run_parameter_sweep(cfg)

    plot_results(results, Sigma_star, L_star, S_star, L_hat, S_hat, Sigma_hat, cfg)

    print(f"\n{'='*60}\n模拟完毕\n{'='*60}")
    return results, metrics, diag


if __name__ == '__main__':
    main()
