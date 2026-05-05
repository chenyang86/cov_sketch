"""
Covariance Recovery from Portfolio Observations — Simulation Study
==================================================================
Paper: "Covariance Recovery from Portfolio Observations: A Structured Sketching Approach"

Structure:
  Module 0 : 参数设置 (所有参数集中在此处修改)
  Module 1 : 生成真实协方差矩阵 Σ* = L* + S*
  Module 2 : 构造观测矩阵 W (三种设计)
  Module 3 : 生成模拟观测数据并计算样本协方差 S_Y
  Module 4 : 求解估计量 (CVXPY)
  Module 5 : 计算可恢复性诊断指标 (φ_fac, φ_exp, μ⊗, φ_fam)
  Module 6 : 评估恢复质量
  Module 7 : 参数扫描实验 (T, m, W类型)
  Module 8 : 可视化与结果输出

依赖: numpy, scipy, cvxpy, matplotlib, scikit-learn
安装: pip install numpy scipy cvxpy matplotlib scikit-learn
"""

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import product as iproduct
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# MODULE 0 — 参数设置 (所有参数在此处修改)
# ============================================================

class Config:
    # ---- 潜在资产空间维度 ----
    p = 20          # 资产数量 (CLO场景建议50-200; 调试阶段用50)
    
    # ---- 真实协方差矩阵结构参数 ----
    r = 2           # 低秩部分的秩 (共同因子数量, 建议 2-8)
    s_density = 2   # 稀疏部分每行的非零元数量 (行稀疏度)
    signal_strength = 5.0   # 低秩部分的信号强度 (特征值量级)
    eigen_decay = 2.0       # 特征值衰减速率 (幂律: λ_k ∝ k^{-decay})
    sparse_magnitude = 0.3  # 稀疏部分非零元的幅度
    mu_incoherence = 2.0    # 非相干性参数 μ (越小越满足Assumption 3)
    
    # ---- 观测设置 ----
    T = 150         # 时间序列长度 (观测期数)
    m = 8         # 观测组合数量 (tranches/ETFs 数量, 需 m << p)
    
    # ---- 估计量惩罚参数 ----
    # 设为 None 时自动按理论校准: λ ≍ sqrt(m/T)
    lambda_L = None
    lambda_S = None
    lambda_scale = 1.0      # 自动校准时的比例系数 (可微调)
    
    # ---- W 矩阵设计 ----
    # 'random'    : 随机高斯权重 (理论 baseline)
    # 'clo'       : CLO 风格 (非负、稀疏、行归一化、不同 deal 有重叠)
    # 'degenerate': 退化设计 (所有组合高度相似, 测试 recoverability 崩溃)
    W_type = 'clo'
    
    # CLO 风格 W 的额外参数
    clo_loans_per_deal = 10     # 每个 CLO deal 持仓的贷款数 (占p的比例)
    clo_overlap_rate  = 0.3     # 相邻 deal 之间的持仓重叠率
    
    # ---- 参数扫描设置 ----
    # 扫描模式下会覆盖上面的 T, m, W_type 单点设置
    run_sweep = False            # True: 运行参数扫描; False: 只跑单点
    
    sweep_T      = [50, 100, 200, 500]          # 时间序列长度扫描
    sweep_m      = [5, 10, 15, 30]              # 组合数量扫描
    sweep_W_type = ['random', 'clo', 'degenerate']  # W 类型扫描
    n_trials     = 2            # 每组参数重复试验次数 (增加稳定性)
    
    # ---- 随机种子 ----
    seed = 42

np.random.seed(Config.seed)


# ============================================================
# MODULE 1 — 生成真实协方差矩阵 Σ* = L* + S*
# ============================================================

def generate_true_covariance(p, r, s_density, signal_strength,
                              eigen_decay, sparse_magnitude,
                              mu_incoherence, seed=None):
    """
    生成满足 POET 结构假设的真实协方差矩阵 Σ* = L* + S*

    L* : 低秩正半定矩阵, 特征值按幂律衰减, 满足非相干性条件
    S* : 稀疏对称矩阵, 行稀疏 (每行至多 s_density 个非零元)
    
    返回:
        Sigma_star : (p, p) ndarray, 真实协方差矩阵
        L_star     : (p, p) ndarray, 低秩分量
        S_star     : (p, p) ndarray, 稀疏分量
        U_true     : (p, r) ndarray, L* 的真实因子空间
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    
    # ---- 构造低秩部分 L* ----
    # 生成满足非相干性的因子矩阵 U
    # 非相干性: max_j ||U^T e_j||^2 <= μr/p
    U_raw = rng.randn(p, r)
    U, _ = np.linalg.qr(U_raw)          # 正交化
    U = U[:, :r]
    
    # 验证并调整非相干性 (简单版本: 直接用 QR 分解结果)
    incoherence = np.max(np.sum(U**2, axis=1)) * p / r
    # (incoherence 值越接近 1 越好, 实际应 <= mu_incoherence)
    
    # 特征值按幂律衰减: λ_k = signal_strength / k^{decay}
    eigenvalues = signal_strength * np.array([
        (k+1)**(-eigen_decay) for k in range(r)
    ])
    L_star = U @ np.diag(eigenvalues) @ U.T
    
    # ---- 构造稀疏部分 S* ----
    S_star = np.zeros((p, p))
    for i in range(p):
        # 随机选择 s_density 个列作为非零元
        n_nonzero = min(s_density, p - 1)
        cols = rng.choice([j for j in range(p) if j != i],
                          size=n_nonzero, replace=False)
        for j in cols:
            val = rng.uniform(-sparse_magnitude, sparse_magnitude)
            S_star[i, j] = val
            S_star[j, i] = val     # 对称
    
    # ---- 保证 Σ* = L* + S* 正定 ----
    Sigma_star = L_star + S_star
    min_eig = np.min(np.linalg.eigvalsh(Sigma_star))
    if min_eig <= 0:
        # 加对角扰动保证正定性
        Sigma_star += (abs(min_eig) + 0.1) * np.eye(p)
        S_star     += (abs(min_eig) + 0.1) * np.eye(p)
    
    print(f"[Module 1] Σ* 生成完毕")
    print(f"  维度: p={p}, 秩 r={r}, 行稀疏度 s={s_density}")
    print(f"  L* 特征值 (前5个): {eigenvalues[:5].round(3)}")
    print(f"  S* 非零率: {(S_star != 0).sum() / p**2:.3f}")
    print(f"  非相干性 μ̂: {incoherence:.3f} (参数设置: {mu_incoherence})")
    print(f"  Σ* 最小特征值: {np.min(np.linalg.eigvalsh(Sigma_star)):.4f}")
    
    return Sigma_star, L_star, S_star, U


# ============================================================
# MODULE 2 — 构造观测矩阵 W (三种设计)
# ============================================================

def generate_W(m, p, W_type, clo_loans_per_deal=30,
               clo_overlap_rate=0.3, seed=None):
    """
    生成观测矩阵 W ∈ R^{m×p}

    三种设计:
    - 'random'    : 高斯随机权重 (理论 baseline, 满足 RIP)
    - 'clo'       : CLO 风格 (非负、稀疏、行归一化、deal 间有重叠)
    - 'degenerate': 退化设计 (所有行近似相同, recoverability ≈ 0)
    
    返回:
        W : (m, p) ndarray
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    
    if W_type == 'random':
        # 高斯随机权重, 行归一化
        W_raw = np.abs(rng.randn(m, p))
        W = W_raw / W_raw.sum(axis=1, keepdims=True)
    
    elif W_type == 'clo':
        # CLO 风格: 每个 deal 持仓 clo_loans_per_deal 个贷款
        # 相邻 deal 共享约 clo_overlap_rate 比例的贷款
        W = np.zeros((m, p))
        loans_per_deal = min(clo_loans_per_deal, p)
        
        # 第一个 deal 随机选贷款
        current_pool = rng.choice(p, size=loans_per_deal, replace=False)
        
        for i in range(m):
            if i > 0:
                # 保留部分上一个 deal 的贷款 (重叠)
                n_keep = int(loans_per_deal * clo_overlap_rate)
                n_new  = loans_per_deal - n_keep
                keep_idx = rng.choice(len(current_pool), size=n_keep, replace=False)
                kept = current_pool[keep_idx]
                
                # 从剩余贷款中选新贷款
                remaining = list(set(range(p)) - set(kept.tolist()))
                if len(remaining) >= n_new:
                    new_loans = rng.choice(remaining, size=n_new, replace=False)
                else:
                    new_loans = np.array(remaining)
                current_pool = np.concatenate([kept, new_loans])
            
            # 赋予随机正权重 (模拟 par amount)
            weights = rng.uniform(0.5, 2.0, size=len(current_pool))
            W[i, current_pool] = weights
        
        # 行归一化 (模拟组合权重)
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        W = W / row_sums
    
    elif W_type == 'degenerate':
        # 退化设计: 所有行几乎相同 (测试 recoverability 崩溃)
        base = np.abs(rng.randn(p))
        base = base / base.sum()
        W = np.tile(base, (m, 1))
        # 加微小扰动
        noise = rng.randn(m, p) * 0.01
        W = np.abs(W + noise)
        W = W / W.sum(axis=1, keepdims=True)
    
    else:
        raise ValueError(f"未知 W_type: {W_type}. 请选择 'random', 'clo', 或 'degenerate'")
    
    print(f"[Module 2] W 矩阵生成完毕 (类型: {W_type})")
    print(f"  维度: m={m}, p={p}, 压缩比 p/m={p/m:.1f}")
    print(f"  W 稀疏率: {(W == 0).mean():.3f}")
    print(f"  W 奇异值 (前5个): {np.linalg.svd(W, compute_uv=False)[:5].round(4)}")
    
    return W


# ============================================================
# MODULE 3 — 生成模拟观测数据并计算样本协方差
# ============================================================

def generate_observations(Sigma_star, W, T, seed=None):
    """
    生成观测数据并计算样本协方差

    数据生成过程:
        X_t ~ N(0, Σ*),  t = 1,...,T    (潜在资产收益)
        Y_t = W X_t                      (观测的组合收益)

    返回:
        S_Y    : (m, m) ndarray, 观测样本协方差
        Sigma_Y: (m, m) ndarray, 真实观测协方差 = W Σ* W^T
        noise  : (m, m) ndarray, 噪声矩阵 E = S_Y - Σ_Y
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    
    p = Sigma_star.shape[0]
    m = W.shape[0]
    
    # 生成潜在资产收益 X_t
    L_chol = np.linalg.cholesky(Sigma_star + 1e-10 * np.eye(p))
    X = (L_chol @ rng.randn(p, T))   # shape: (p, T)
    
    # 计算观测组合收益 Y_t = W X_t
    Y = W @ X                          # shape: (m, T)
    
    # 样本协方差 S_Y = (1/T) Σ Y_t Y_t^T  (已去均值化)
    Y_centered = Y - Y.mean(axis=1, keepdims=True)
    S_Y = (Y_centered @ Y_centered.T) / T
    
    # 真实观测协方差
    Sigma_Y = W @ Sigma_star @ W.T
    
    # 噪声
    E = S_Y - Sigma_Y
    noise_level = np.linalg.norm(E, ord=2)  # 算子范数
    
    print(f"[Module 3] 观测数据生成完毕")
    print(f"  T={T} 期观测, m={m} 个组合")
    print(f"  噪声水平 ||E||_op = {noise_level:.4f}")
    print(f"  理论基准 sqrt(m/T) = {np.sqrt(m/T):.4f}")
    
    return S_Y, Sigma_Y, E


# ============================================================
# MODULE 4 — 求解估计量 (CVXPY)
# ============================================================

def solve_estimator(S_Y, W, lambda_L, lambda_S):
    """
    求解低秩+稀疏协方差估计量:

        min_{L, S}  (1/2) ||S_Y - W(L+S)W^T||_F^2
                    + λ_L tr(L) + λ_S ||S||_{1,off}
        s.t.  L ⪰ 0,  L + S ⪰ 0

    返回:
        L_hat     : (p, p) ndarray, 低秩估计
        S_hat     : (p, p) ndarray, 稀疏估计
        Sigma_hat : (p, p) ndarray, 总估计 = L_hat + S_hat
        status    : str, 求解状态
    """
    try:
        import cvxpy as cp
    except ImportError:
        raise ImportError("请安装 CVXPY: pip install cvxpy")
    
    m, p = W.shape
    
    # 优化变量
    L = cp.Variable((p, p), symmetric=True)
    S = cp.Variable((p, p), symmetric=True)
    
    # 残差
    residual = S_Y - W @ (L + S) @ W.T
    
    # 目标函数
    # off-diagonal l1: ||S||_{1,off} = sum_{i≠j} |S_{ij}|
    S_offdiag = S - cp.diag(cp.diag(S))
    objective = cp.Minimize(
        0.5 * cp.sum_squares(residual)
        + lambda_L * cp.trace(L)
        + lambda_S * cp.norm1(S_offdiag)
    )
    
    # 约束: L ⪰ 0, L+S ⪰ 0 (>> 表示半正定)
    constraints = [L >> 0, L + S >> 0]
    
    # 求解 (SCS 对大规模问题更稳定; ECOS 对中小规模更精确)
    prob = cp.Problem(objective, constraints)
    
    solver_kwargs = dict(
        solver=cp.SCS,
        eps=1e-4,           # 收敛精度
        max_iters=5000,
        verbose=False
    )
    
    try:
        prob.solve(**solver_kwargs)
    except Exception as e:
        print(f"  [警告] 主求解器失败: {e}, 尝试备用求解器...")
        try:
            prob.solve(solver=cp.ECOS, verbose=False)
        except Exception as e2:
            print(f"  [错误] 求解失败: {e2}")
            return None, None, None, 'failed'
    
    if L.value is None or S.value is None:
        return None, None, None, prob.status
    
    L_hat = L.value
    S_hat = S.value
    Sigma_hat = L_hat + S_hat
    
    print(f"[Module 4] 求解完毕 (状态: {prob.status})")
    print(f"  L_hat 秩 (数值): {np.sum(np.linalg.eigvalsh(L_hat) > 1e-4)}")
    print(f"  S_hat 非零率: {(np.abs(S_hat) > 1e-4).mean():.3f}")
    
    return L_hat, S_hat, Sigma_hat, prob.status


# ============================================================
# MODULE 5 — 可恢复性诊断指标
# ============================================================

def compute_diagnostics(W, U_true, s, n_groups=4):
    """
    计算四个可恢复性诊断指标:

    φ_fac : 因子空间覆盖 = σ_min(WU)
    φ_exp : 稀疏支撑可辨别性 (expander 近似)
    μ⊗    : Kronecker 相干性
    φ_fam : 跨类别异质性 = σ_min of group mean matrix

    返回:
        dict 包含四个诊断值
    """
    m, p = W.shape
    r = U_true.shape[1]
    
    # ---- φ_fac: 因子空间覆盖 ----
    WU = W @ U_true          # shape: (m, r)
    phi_fac = np.linalg.svd(WU, compute_uv=False).min()
    
    # ---- φ_exp: 稀疏支撑可辨别性 ----
    # 近似计算: 对随机子集 A ⊆ [p] (|A| = s), 计算 |N(A)|/|A|
    # N(A) = ETF 集合中至少持有 A 中一个资产的 ETF
    n_trials_exp = 50
    expansion_scores = []
    rng = np.random.RandomState(0)
    for _ in range(n_trials_exp):
        k = min(s, p)
        A = rng.choice(p, size=k, replace=False)
        # N(A): 对 A 中任意资产有正权重的 ETF 数量
        neighborhood = np.any(W[:, A] > 1e-8, axis=1).sum()
        expansion_scores.append(neighborhood / k)
    phi_exp = np.min(expansion_scores)
    
    # ---- μ⊗: Kronecker 相干性 ----
    # 计算 W⊗W 的列相干性 (对随机样本对近似)
    n_pairs = min(200, p * (p - 1) // 2)
    rng2 = np.random.RandomState(1)
    coherences = []
    pairs = set()
    while len(coherences) < n_pairs:
        a, b = rng2.choice(p, size=2, replace=False)
        if (a, b) in pairs or (b, a) in pairs:
            continue
        pairs.add((a, b))
        c, d = rng2.choice(p, size=2, replace=False)
        if (a, b) == (c, d):
            continue
        # C_{ab} = w_a ⊗ w_b (Kronecker column)
        # 近似: 只用 W 的对应列计算内积
        C_ab = (W[:, a] * W[:, b])   # shape: (m,)
        C_cd = (W[:, c] * W[:, d])
        norm_ab = np.linalg.norm(C_ab)
        norm_cd = np.linalg.norm(C_cd)
        if norm_ab > 1e-10 and norm_cd > 1e-10:
            coh = abs(C_ab @ C_cd) / (norm_ab * norm_cd)
            coherences.append(coh)
    mu_kron = np.mean(coherences) if coherences else 1.0
    
    # ---- φ_fam: 跨类别异质性 ----
    # 将 m 个 ETF 均匀分成 n_groups 组 (模拟 broad/sector/style/thematic)
    group_size = m // n_groups
    group_means = []
    for g in range(n_groups):
        start = g * group_size
        end = start + group_size if g < n_groups - 1 else m
        group_means.append(W[start:end, :].mean(axis=0))
    G = np.array(group_means)    # shape: (n_groups, p)
    GtG = G @ G.T
    phi_fam = np.sqrt(np.linalg.eigvalsh(GtG).min())
    
    diagnostics = {
        'phi_fac': phi_fac,
        'phi_exp': phi_exp,
        'mu_kron': mu_kron,
        'phi_fam': phi_fam
    }
    
    print(f"[Module 5] 可恢复性诊断:")
    print(f"  φ_fac (因子覆盖)       = {phi_fac:.4f}  (越大越好)")
    print(f"  φ_exp (支撑可辨别性)   = {phi_exp:.4f}  (越大越好)")
    print(f"  μ⊗   (Kronecker相干性) = {mu_kron:.4f}  (越小越好)")
    print(f"  φ_fam (类别异质性)     = {phi_fam:.4f}  (越大越好)")
    
    return diagnostics


def compute_alpha_numerical(W, r, s, n_trials=200, seed=0):
    """
    数值估计可恢复性常数 α(W; T):
        α = inf_{Δ∈T, ||Δ||_F=1} ||WΔW^T||_F

    T 中的 Δ: 低秩(秩≤2r) + 稀疏(每行≤2s非零) 的对称矩阵

    用蒙特卡洛方法从 T 中随机采样 Δ 来近似下确界
    """
    rng = np.random.RandomState(seed)
    m, p = W.shape
    min_ratio = np.inf
    
    for _ in range(n_trials):
        # 随机生成 Δ = Δ_L + Δ_S
        # Δ_L: 低秩对称
        rank_delta = rng.randint(1, 2 * r + 1)
        U_d = rng.randn(p, rank_delta)
        vals = rng.randn(rank_delta)
        Delta_L = U_d @ np.diag(vals) @ U_d.T
        
        # Δ_S: 稀疏对称 (每行 2s 个非零)
        Delta_S = np.zeros((p, p))
        for i in range(p):
            n_nz = min(2 * s, p - 1)
            cols = rng.choice([j for j in range(p) if j != i],
                              size=n_nz, replace=False)
            vals_s = rng.randn(n_nz)
            for j, v in zip(cols, vals_s):
                Delta_S[i, j] = v
                Delta_S[j, i] = v
        
        Delta = Delta_L + Delta_S
        norm_Delta = np.linalg.norm(Delta, 'fro')
        if norm_Delta < 1e-10:
            continue
        Delta = Delta / norm_Delta
        
        # 计算 ||WΔW^T||_F / ||Δ||_F  (Δ 已归一化)
        WDW = W @ Delta @ W.T
        ratio = np.linalg.norm(WDW, 'fro')
        min_ratio = min(min_ratio, ratio)
    
    return min_ratio


# ============================================================
# MODULE 6 — 评估恢复质量
# ============================================================

def evaluate_recovery(Sigma_hat, L_hat, S_hat,
                       Sigma_star, L_star, S_star, U_true):
    """
    计算恢复质量的多维度指标

    返回:
        dict 包含各项误差指标
    """
    if Sigma_hat is None:
        return {k: np.nan for k in [
            'rel_frob_error', 'frob_error',
            'subspace_angle', 'support_precision',
            'support_recall', 'L_frob_error', 'S_frob_error'
        ]}
    
    p = Sigma_star.shape[0]
    
    # ---- 整体 Frobenius 误差 ----
    frob_error = np.linalg.norm(Sigma_hat - Sigma_star, 'fro')
    rel_frob_error = frob_error / np.linalg.norm(Sigma_star, 'fro')
    
    # ---- 分量误差 ----
    L_frob_error = np.linalg.norm(L_hat - L_star, 'fro') / np.linalg.norm(L_star, 'fro')
    S_frob_error = np.linalg.norm(S_hat - S_star, 'fro') / np.linalg.norm(S_star, 'fro')
    
    # ---- 因子空间对齐 (principal angle) ----
    r = U_true.shape[1]
    eigvals, eigvecs = np.linalg.eigh(L_hat)
    idx = np.argsort(eigvals)[::-1]
    U_hat = eigvecs[:, idx[:r]]
    
    # 计算两个子空间之间的最大 principal angle
    M = U_true.T @ U_hat
    singular_vals = np.linalg.svd(M, compute_uv=False)
    singular_vals = np.clip(singular_vals, -1, 1)
    angles = np.arccos(singular_vals) * 180 / np.pi
    subspace_angle = angles.max()   # 最大 principal angle (度)
    
    # ---- 稀疏支撑集恢复 (精确率/召回率) ----
    threshold = 1e-3
    true_support  = (np.abs(S_star) > threshold) & ~np.eye(p, dtype=bool)
    est_support   = (np.abs(S_hat)  > threshold) & ~np.eye(p, dtype=bool)
    
    tp = (true_support & est_support).sum()
    fp = (~true_support & est_support).sum()
    fn = (true_support & ~est_support).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    results = {
        'frob_error'       : frob_error,
        'rel_frob_error'   : rel_frob_error,
        'L_frob_error'     : L_frob_error,
        'S_frob_error'     : S_frob_error,
        'subspace_angle'   : subspace_angle,
        'support_precision': precision,
        'support_recall'   : recall,
    }
    
    print(f"[Module 6] 恢复质量评估:")
    print(f"  ||Σ̂ - Σ*||_F / ||Σ*||_F = {rel_frob_error:.4f}")
    print(f"  ||L̂ - L*||_F / ||L*||_F = {L_frob_error:.4f}")
    print(f"  ||Ŝ - S*||_F / ||S*||_F = {S_frob_error:.4f}")
    print(f"  因子空间最大主角度       = {subspace_angle:.2f}°")
    print(f"  稀疏支撑 精确率/召回率   = {precision:.3f} / {recall:.3f}")
    
    return results


# ============================================================
# MODULE 7 — 参数扫描实验
# ============================================================

def run_parameter_sweep(cfg):
    """
    系统扫描 (T, m, W_type) 三个维度
    
    固定 Σ* 不变, 在不同参数组合下重复 n_trials 次试验
    记录恢复误差、可恢复性常数 α、以及诊断指标

    返回:
        results_df: list of dict, 每条记录对应一次试验
    """
    print("\n" + "="*60)
    print("MODULE 7 — 参数扫描实验")
    print("="*60)
    
    # 生成固定的真实协方差矩阵
    Sigma_star, L_star, S_star, U_true = generate_true_covariance(
        cfg.p, cfg.r, cfg.s_density,
        cfg.signal_strength, cfg.eigen_decay,
        cfg.sparse_magnitude, cfg.mu_incoherence,
        seed=cfg.seed
    )
    
    results = []
    total = len(cfg.sweep_T) * len(cfg.sweep_m) * len(cfg.sweep_W_type) * cfg.n_trials
    count = 0
    
    for W_type, m, T in iproduct(cfg.sweep_W_type, cfg.sweep_m, cfg.sweep_T):
        # 跳过不合理的组合
        if m >= cfg.p:
            continue
        
        for trial in range(cfg.n_trials):
            count += 1
            trial_seed = cfg.seed + count * 97
            
            print(f"\n[{count}/{total}] W={W_type}, m={m}, T={T}, trial={trial+1}")
            
            try:
                # 生成 W
                W = generate_W(m, cfg.p, W_type,
                               cfg.clo_loans_per_deal,
                               cfg.clo_overlap_rate,
                               seed=trial_seed)
                
                # 生成观测数据
                S_Y, Sigma_Y, E = generate_observations(
                    Sigma_star, W, T, seed=trial_seed + 1)
                
                # 自动校准惩罚参数
                noise_est = np.sqrt(m / T) * cfg.lambda_scale
                lam_L = cfg.lambda_L if cfg.lambda_L else noise_est
                lam_S = cfg.lambda_S if cfg.lambda_S else noise_est
                
                # 计算 α (数值近似, 只在第一个 trial 计算)
                if trial == 0:
                    alpha = compute_alpha_numerical(
                        W, cfg.r, cfg.s_density, n_trials=100, seed=0)
                    diag = compute_diagnostics(
                        W, U_true, cfg.s_density)
                else:
                    alpha = results[-1]['alpha'] if results else np.nan
                    diag = {k: results[-1][k] for k in
                            ['phi_fac', 'phi_exp', 'mu_kron', 'phi_fam']
                            if k in (results[-1] if results else {})}
                
                # 求解估计量
                L_hat, S_hat, Sigma_hat, status = solve_estimator(
                    S_Y, W, lam_L, lam_S)
                
                # 评估
                metrics = evaluate_recovery(
                    Sigma_hat, L_hat, S_hat,
                    Sigma_star, L_star, S_star, U_true)
                
                # 记录结果
                record = {
                    'W_type': W_type,
                    'm': m,
                    'T': T,
                    'trial': trial,
                    'alpha': alpha,
                    'lambda': lam_L,
                    'status': status,
                    **metrics,
                    **(diag if isinstance(diag, dict) else {})
                }
                results.append(record)
                
            except Exception as e:
                print(f"  [错误] 跳过此组合: {e}")
                continue
    
    print(f"\n参数扫描完毕, 共 {len(results)} 条有效记录")
    return results, Sigma_star, L_star, S_star, U_true


# ============================================================
# MODULE 8 — 可视化与结果输出
# ============================================================

def plot_results(results, Sigma_star, L_star, S_star,
                 L_hat, S_hat, Sigma_hat, cfg):
    """
    生成四张核心图:
    
    图1: 协方差矩阵热图 (真实 vs 估计)
    图2: 恢复误差 vs T (按 W 类型分组)
    图3: 恢复误差 vs α(W) (验证理论 Theorem 2)
    图4: 恢复误差 vs m (按 W 类型分组)
    """
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle('Covariance Recovery from Portfolio Observations — Simulation Results',
                 fontsize=14, fontweight='bold', y=0.98)
    
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.4, wspace=0.35)
    
    # ---- 图1a: 真实 Σ* ----
    ax1 = fig.add_subplot(gs[0, 0])
    vmax = np.abs(Sigma_star).max()
    im1 = ax1.imshow(Sigma_star, cmap='RdBu_r',
                     vmin=-vmax, vmax=vmax, aspect='auto')
    ax1.set_title('True $\\Sigma^*$', fontsize=11)
    ax1.set_xlabel('Asset index'); ax1.set_ylabel('Asset index')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    
    # ---- 图1b: 估计 Σ̂ ----
    ax2 = fig.add_subplot(gs[0, 1])
    if Sigma_hat is not None:
        im2 = ax2.imshow(Sigma_hat, cmap='RdBu_r',
                         vmin=-vmax, vmax=vmax, aspect='auto')
        ax2.set_title('Estimated $\\hat{\\Sigma}$', fontsize=11)
    else:
        ax2.text(0.5, 0.5, 'Solver Failed',
                 ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Estimated $\\hat{\\Sigma}$', fontsize=11)
    ax2.set_xlabel('Asset index'); ax2.set_ylabel('Asset index')
    if Sigma_hat is not None:
        plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    # ---- 图1c: 误差 Σ̂ - Σ* ----
    ax3 = fig.add_subplot(gs[0, 2])
    if Sigma_hat is not None:
        err_mat = Sigma_hat - Sigma_star
        vmax_err = np.abs(err_mat).max()
        im3 = ax3.imshow(err_mat, cmap='RdBu_r',
                         vmin=-vmax_err, vmax=vmax_err, aspect='auto')
        rel_err = np.linalg.norm(err_mat, 'fro') / np.linalg.norm(Sigma_star, 'fro')
        ax3.set_title(f'Error $\\hat{{\\Sigma}} - \\Sigma^*$\n(rel. Frob = {rel_err:.3f})',
                      fontsize=11)
        plt.colorbar(im3, ax=ax3, fraction=0.046)
    else:
        ax3.set_title('Error (N/A)', fontsize=11)
    ax3.set_xlabel('Asset index'); ax3.set_ylabel('Asset index')
    
    if results:
        import pandas as pd
        df = pd.DataFrame(results)
        
        colors = {'random': '#2196F3', 'clo': '#4CAF50', 'degenerate': '#F44336'}
        labels = {'random': 'Random W', 'clo': 'CLO-style W', 'degenerate': 'Degenerate W'}
        
        # ---- 图2: 误差 vs T ----
        ax4 = fig.add_subplot(gs[1, 0])
        for wtype in cfg.sweep_W_type:
            sub = df[df['W_type'] == wtype]
            if sub.empty:
                continue
            grp = sub.groupby('T')['rel_frob_error']
            means = grp.mean()
            stds  = grp.std().fillna(0)
            ax4.plot(means.index, means.values,
                     'o-', color=colors[wtype],
                     label=labels[wtype], linewidth=2)
            ax4.fill_between(means.index,
                             means.values - stds.values,
                             means.values + stds.values,
                             color=colors[wtype], alpha=0.15)
        ax4.set_xlabel('T (sample size)', fontsize=10)
        ax4.set_ylabel('Relative Frob. Error', fontsize=10)
        ax4.set_title('Recovery Error vs. T', fontsize=11)
        ax4.legend(fontsize=8)
        ax4.set_xscale('log')
        ax4.grid(True, alpha=0.3)
        
        # ---- 图3: 误差 vs α(W) (Theorem 2 验证) ----
        ax5 = fig.add_subplot(gs[1, 1])
        for wtype in cfg.sweep_W_type:
            sub = df[(df['W_type'] == wtype) & df['rel_frob_error'].notna()]
            if sub.empty or 'alpha' not in sub.columns:
                continue
            ax5.scatter(sub['alpha'], sub['rel_frob_error'],
                        color=colors[wtype], label=labels[wtype],
                        alpha=0.6, s=40)
        ax5.set_xlabel('Recoverability constant $\\alpha(W)$', fontsize=10)
        ax5.set_ylabel('Relative Frob. Error', fontsize=10)
        ax5.set_title('Error vs. $\\alpha(W)$\n(Theorem 2 验证)', fontsize=11)
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # ---- 图4: 误差 vs m ----
        ax6 = fig.add_subplot(gs[1, 2])
        for wtype in cfg.sweep_W_type:
            sub = df[df['W_type'] == wtype]
            if sub.empty:
                continue
            grp = sub.groupby('m')['rel_frob_error']
            means = grp.mean()
            stds  = grp.std().fillna(0)
            ax6.plot(means.index, means.values,
                     'o-', color=colors[wtype],
                     label=labels[wtype], linewidth=2)
            ax6.fill_between(means.index,
                             means.values - stds.values,
                             means.values + stds.values,
                             color=colors[wtype], alpha=0.15)
        ax6.set_xlabel('m (number of portfolios)', fontsize=10)
        ax6.set_ylabel('Relative Frob. Error', fontsize=10)
        ax6.set_title('Recovery Error vs. m', fontsize=11)
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)
    
    plt.savefig('/mnt/user-data/outputs/cov_recovery_results.png',
                dpi=150, bbox_inches='tight',
                facecolor='white')
    print("\n[Module 8] 图像已保存至 cov_recovery_results.png")
    plt.close()


# ============================================================
# 主函数 — 串联所有模块
# ============================================================

def main():
    cfg = Config()
    
    print("="*60)
    print("Covariance Recovery Simulation")
    print(f"p={cfg.p}, r={cfg.r}, s={cfg.s_density}")
    print("="*60)
    
    # ---- 单点运行 (用于调试和可视化) ----
    print("\n--- 单点运行 (W_type={}, m={}, T={}) ---".format(
        cfg.W_type, cfg.m, cfg.T))
    
    # Module 1: 生成真实协方差矩阵
    Sigma_star, L_star, S_star, U_true = generate_true_covariance(
        cfg.p, cfg.r, cfg.s_density,
        cfg.signal_strength, cfg.eigen_decay,
        cfg.sparse_magnitude, cfg.mu_incoherence,
        seed=cfg.seed
    )
    
    # Module 2: 生成 W
    W = generate_W(cfg.m, cfg.p, cfg.W_type,
                   cfg.clo_loans_per_deal,
                   cfg.clo_overlap_rate,
                   seed=cfg.seed + 1)
    
    # Module 3: 生成观测数据
    S_Y, Sigma_Y, E = generate_observations(
        Sigma_star, W, cfg.T, seed=cfg.seed + 2)
    
    # Module 4: 求解估计量
    noise_est = np.sqrt(cfg.m / cfg.T) * cfg.lambda_scale
    lam_L = cfg.lambda_L if cfg.lambda_L else noise_est
    lam_S = cfg.lambda_S if cfg.lambda_S else noise_est
    print(f"\n  惩罚参数: λ_L = λ_S = {lam_L:.4f}")
    
    L_hat, S_hat, Sigma_hat, status = solve_estimator(S_Y, W, lam_L, lam_S)
    
    # Module 5: 诊断
    diag = compute_diagnostics(W, U_true, cfg.s_density)
    alpha = compute_alpha_numerical(W, cfg.r, cfg.s_density)
    print(f"  α(W) 数值估计: {alpha:.4f}")
    
    # Module 6: 评估
    metrics = evaluate_recovery(
        Sigma_hat, L_hat, S_hat,
        Sigma_star, L_star, S_star, U_true)
    
    # ---- 参数扫描 ----
    results = []
    if cfg.run_sweep:
        results, Sigma_star, L_star, S_star, U_true = run_parameter_sweep(cfg)
    
    # Module 8: 可视化
    plot_results(results, Sigma_star, L_star, S_star,
                 L_hat, S_hat, Sigma_hat, cfg)
    
    print("\n" + "="*60)
    print("模拟完毕")
    print("="*60)
    
    return results, metrics, diag


if __name__ == '__main__':
    main()
