"""
DFBC: Distribution-Free Boundary Calibration for Semi-supervised Local Outlier Detection.

按修订后的 proposal（见 `DFBC_方法改进方案.md`）实现：核心机制由"异常支持度
核函数"改为"边界冲突校准"。逐条公式都在代码里标注了来源（§4.1 - 4.8）。

修订要点（A_i → C_i）
--------------------
旧方案把少量标注异常通过距离衰减高斯核转成连续的 anomaly support A_i，并同时
用于 (a) 收缩边界 和 (b) 直接给分数加成 (+η A_i)。这隐含"越靠近已知异常越异常"
的异常原型假设，与异常的开放性/异质性不符。

修订后：标注异常 = 局部边界形成的"反例约束"，不再是异常原型。
  1. §4.3 边界冲突度
        d_i^A = min_{x_j^A ∈ X_A} d(x_i, x_j^A)        # 到最近标注异常的距离
        C_i   = [1 - d_i^A / (r_i^(0) + ε)]_+          # 已知异常对初始边界的侵入度
  2. §4.4 conflict-guided 边界校准
        λ_i = clip(λ_0 (1 - β C_i), λ_min, λ_max);  r_i = λ_i σ
  3. §4.5/4.7 密度稀有性评分（主式不含 +η 项）
        s_i = s_i^dens(r_i) = log(median(ρ)+ε) - log(ρ_i+ε)
     可选增强（score-plus 变体）：s_i = s_i^dens(r_i) + η C_i。

性能说明（距离矩阵缓存）
----------------------
距离矩阵 D 与局部尺度 σ 只依赖数据本身、**不依赖校准超参** (λ_0, β, η)。因此
把"算 D / σ"（`_estimate_sigma`）与"由 D / σ 算分数"（`_score_from_distances`）
拆成两个纯函数：网格选参（`_select_hp`）时对全数据只算一次 D / σ，所有超参组合
复用，避免在 |grid|×2 折里反复做最贵的 O(n²d) pairwise（对 score-plus 的 27×2
网格尤其关键，可数十倍提速）。该重构是纯加速，数值结果与逐组重算完全一致。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 与超参无关 / 相关的两段计算（拆分以便选参时复用 D、σ）
# ============================================================

def _estimate_sigma(D, X_train, sigma_mode, k, epsilon):
    """由距离矩阵 D 估计局部尺度 σ（不依赖校准超参 λ_0/β/η，可被选参复用）。

    Args:
        D:          (n_query, n_train) 距离矩阵；exclude_self 时对角已置 inf
        X_train:    (n_train, d) 标准化后的参照集（local_feature_std 需要）
        sigma_mode: 'global' | 'knn_mean' | 'knn_std' | 'local_feature_std'
    """
    n_query, n_train = D.shape
    if sigma_mode == 'global':
        # BLDOD 全局半径：σ = ‖std(X_train, axis=0)‖（所有点同一个，不依赖 k）
        g = float(np.linalg.norm(X_train.std(axis=0)))
        return np.maximum(np.full(n_query, g, dtype=np.float32), epsilon)

    k_eff = min(k, n_train - 1)
    idx_knn = np.argpartition(D, k_eff, axis=1)[:, :k_eff]
    D_knn = np.take_along_axis(D, idx_knn, axis=1)
    if sigma_mode == 'knn_std':
        sigma = D_knn.std(axis=1).astype(np.float32)
    elif sigma_mode == 'knn_mean':
        sigma = D_knn.mean(axis=1).astype(np.float32)
    elif sigma_mode == 'local_feature_std':
        sigma = np.empty(n_query, dtype=np.float32)
        for i in range(n_query):
            neigh = X_train[idx_knn[i]]                # (k, d)
            sigma[i] = np.linalg.norm(neigh.std(axis=0))
    else:
        raise ValueError(f'Unknown sigma_mode: {sigma_mode}')
    return np.maximum(sigma, epsilon)


def _score_from_distances(D, sigma, anom_idx, lambda_0, beta, eta,
                          lambda_min, lambda_max, density, score_combine,
                          epsilon, d_dim):
    """由（已按 exclude_self 处理对角的）距离矩阵 D 与尺度 σ 算 §4.3-4.7 分数。

    D 与 σ 不依赖 (λ_0, β, η)，故选参时只需算一次、各超参组合复用本函数。
    边界冲突度 C 改从 D[:, anom_idx] 取列计算（等价于原先对 X_A 单独算 pairwise：
    D[:, anom_idx] = pairwise(X, X_train)[:, anom_idx] = pairwise(X, X_A)）。
    exclude_self 时 D 对角为 inf，自动让 C / σ / 密度都排除自身。
    """
    n_query = D.shape[0]
    # §4.2 初始边界 r0 = λ_0 σ；§4.3 边界冲突度 C_i = [1 - d_i^A/(r0+ε)]_+
    r0 = lambda_0 * sigma
    if len(anom_idx) > 0:
        d_anom = D[:, anom_idx].min(axis=1)             # 到最近标注异常（自身列已 inf）
        C = np.maximum(1.0 - d_anom / (r0 + epsilon), 0.0).astype(np.float32)
    else:
        C = np.zeros(n_query, dtype=np.float32)

    # §4.4 λ_i = clip(λ_0 (1 - β C_i), λ_min, min(λ_max, λ_0)); r_i = λ_i σ
    # 命题2（边界非扩张）：上界取 min(λ_max, λ_0)=λ_0，因 1-βC_i≤1 恒有 λ_i≤λ_0，
    # 故 r_i = λ_i σ ≤ λ_0 σ = r_i^(0)，监督信息只收缩、不扩张边界（导师意见 §4）。
    ub = min(float(lambda_max), float(lambda_0))
    lambdas = np.clip(lambda_0 * (1.0 - beta * C),
                      lambda_min, ub).astype(np.float32)
    r = lambdas * sigma

    # §4.5 校准边界下的局部 density ρ_i
    if density == 'count_raw':
        rho = (D <= r[:, None]).sum(axis=1).astype(np.float32)
    elif density == 'kernelized':
        r_sq_2 = 2.0 * r ** 2 + epsilon
        kernel_vals = np.exp(-D ** 2 / r_sq_2[:, None])
        mask = (D <= r[:, None]).astype(np.float32)
        rho = (kernel_vals * mask).sum(axis=1)
    elif density == 'count':
        mask = (D <= r[:, None]).astype(np.float32)
        rho = mask.sum(axis=1) / (r ** d_dim + epsilon)
    else:
        raise ValueError(f'Unknown density: {density}')
    rho = np.maximum(rho, epsilon)

    # §4.6 density-rarity score；§4.7（修订版）主式 s = s_dens，η>0 时可选 +η C_i
    median_rho = float(np.median(rho))
    s_dens = (np.log(median_rho + epsilon)
              - np.log(rho + epsilon)).astype(np.float32)
    if eta == 0.0:
        s = s_dens
    elif score_combine == 'additive':
        s = s_dens + eta * C
    elif score_combine == 'multiplicative':
        s = s_dens * (1.0 + eta * C)
    else:
        raise ValueError(f'Unknown score_combine: {score_combine}')
    return s.astype(np.float32)


def compute_boundary_diagnostics(D, sigma, anom_idx, lambda_0, beta,
                                 lambda_min, lambda_max, density, epsilon,
                                 d_dim):
    """诊断：给出校准前(r0)与校准后(r)的边界/密度/分数中间量。

    用与 `_score_from_distances` 完全一致的公式（含 min(λ_max, λ_0) 上界），
    供导师意见 §7 的"边界侵入率"与"局部密度变化"实验统计使用。
    返回 dict：d_anom, C, r0, r, rho0, rho, s0, s（均为 (n,) 数组）。
    """
    n = D.shape[0]
    r0 = lambda_0 * sigma
    if len(anom_idx) > 0:
        d_anom = D[:, anom_idx].min(axis=1).astype(np.float32)
        C = np.maximum(1.0 - d_anom / (r0 + epsilon), 0.0).astype(np.float32)
    else:
        d_anom = np.full(n, np.inf, dtype=np.float32)
        C = np.zeros(n, dtype=np.float32)
    ub = min(float(lambda_max), float(lambda_0))
    lambdas = np.clip(lambda_0 * (1.0 - beta * C),
                      lambda_min, ub).astype(np.float32)
    r = lambdas * sigma

    def _density(radius):
        if density == 'kernelized':
            r_sq_2 = 2.0 * radius ** 2 + epsilon
            kv = np.exp(-D ** 2 / r_sq_2[:, None])
            mask = (D <= radius[:, None]).astype(np.float32)
            rho = (kv * mask).sum(axis=1)
        elif density == 'count_raw':
            rho = (D <= radius[:, None]).sum(axis=1).astype(np.float32)
        elif density == 'count':
            mask = (D <= radius[:, None]).astype(np.float32)
            rho = mask.sum(axis=1) / (radius ** d_dim + epsilon)
        else:
            raise ValueError(f'Unknown density: {density}')
        return np.maximum(rho, epsilon)

    rho0, rho = _density(r0), _density(r)
    s0 = (np.log(float(np.median(rho0)) + epsilon)
          - np.log(rho0 + epsilon)).astype(np.float32)
    s = (np.log(float(np.median(rho)) + epsilon)
         - np.log(rho + epsilon)).astype(np.float32)

    # 标注异常对每个样本局部密度的核加权贡献（与 kernelized 密度同核，仅对 X_A 求和）。
    # 用于导师意见 §7.1 的"加权侵入率"：边界收缩后异常落在邻域内的核权重衰减，
    # 其贡献占总密度的比例随之下降（体现监督信号减少了异常对密度估计的侵入影响）。
    def _anom_contrib(radius):
        if len(anom_idx) == 0:
            return np.zeros(n, dtype=np.float32)
        Da = D[:, anom_idx]
        r_sq_2 = 2.0 * radius ** 2 + epsilon
        kv = np.exp(-Da ** 2 / r_sq_2[:, None])
        mask = (Da <= radius[:, None]).astype(np.float32)
        return (kv * mask).sum(axis=1).astype(np.float32)

    A0, A = _anom_contrib(r0), _anom_contrib(r)
    return dict(d_anom=d_anom, C=C, r0=r0, r=r,
                rho0=rho0, rho=rho, s0=s0, s=s, A0=A0, A=A)


# ============================================================
# 核心 DFBC 计算（proposal §4.1 - 4.8，修订版）
# ============================================================

class _DFBCCore:
    """单一 (beta, eta) 配置下的完整 DFBC 计算。

    构造参数对应 proposal §4 各节超参；fit + predict_score 接口跟
    其它 baseline wrapper 一致。
    """

    def __init__(
        self,
        seed: int = 0,
        # §4.2 distribution-free initial boundary
        k: int = 20,
        lambda_0: float = 2.0,
        # σ 的估计方式（proposal §4.2 称 σ 为 "local scale parameter"）：
        #   'global'            = ‖std(X)‖（全局常数）—— = BLDOD 半径（默认）
        #   'local_feature_std' = ‖std(N_k(x_i), axis=0)‖     —— BLDOD σ_X 局部化版
        #   'knn_mean'          = mean(到 k-NN 的距离)         —— LOF k-distance 风格
        #   'knn_std'           = std(到 k-NN 的距离)          —— proposal §4.2 字面公式
        # ⚠️ 默认 'global'：DFBC-base ≡ BLDOD，监督性来自 §4.4 的 β·C_i 边界校准而非 σ。
        #    'global' 模式下 σ 不依赖 k（论文已据此移除 k 作为核心超参）。
        sigma_mode: str = 'global',
        # §4.4 conflict-guided boundary calibration
        beta: float = 1.0,
        lambda_min: float = 0.3,
        lambda_max: float = 5.0,
        # §4.5 density formulation（默认核版，配 global σ 精确复现 BLDOD 骨架）
        density: str = 'kernelized',
        # §4.7 score calibration（可选 +η C_i；主方法 eta=0）
        eta: float = 0.0,
        score_combine: str = 'additive',   # 'additive' | 'multiplicative'
        # §4.8 threshold quantile（仅影响 binary prediction，不影响 ranking）
        q: float = 0.1,
        # 数值稳定性
        epsilon: float = 1e-9,
    ):
        self.seed = seed
        self.k = k
        self.lambda_0 = lambda_0
        self.sigma_mode = sigma_mode
        self.beta = beta
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.density = density
        self.eta = eta
        self.score_combine = score_combine
        self.q = q
        self.epsilon = epsilon

    # -------- fit --------

    def fit(self, X_train, y_train):
        """proposal §4.1 min-max 规范化 + 准备所有 fit-time 状态。

        y_train: 0/1 数组。1 = 标注异常 (X_A)；0 = 未标注（含真实正常 +
                  未标注异常）。
        """
        np.random.seed(self.seed)

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)

        # §4.1: 特征 min-max 规范化（每维缩放到 [0,1]；clip=True 防 query 点越界）。
        # 用 min-max 而非 z-score：z-score 后各维 std≈1 → σ=‖std‖≈√d 只反映维度，
        # 边界失去解释性；min-max 保留各维相对离散度，使全局尺度 σ 有意义（导师意见 §1）。
        self._scaler = MinMaxScaler(clip=True).fit(X_train)
        self._X_train = self._scaler.transform(X_train).astype(np.float32)
        self._y_train = y_train
        self._anom_idx = np.where(y_train == 1)[0]          # X_A 在 X_train 中的下标

        # §4.8: τ* = Q_q(S_A)，从训练 score 里抽出标注异常的 q-quantile
        #       仅影响 binary prediction（DFBC-threshold / DFBC-full 用到）
        self._tau: float | None = None
        if len(self._anom_idx) >= 1:
            train_scores = self._compute_scores(self._X_train, exclude_self=True)
            anom_scores = train_scores[y_train == 1]
            if len(anom_scores) >= 1:
                self._tau = float(np.quantile(anom_scores, self.q))

        return self

    # -------- predict --------

    def predict_score(self, X) -> np.ndarray:
        """对查询点 X 计算 anomaly score（inductive，相对 fit 时的 X_train）。"""
        X = np.asarray(X, dtype=np.float32)
        X_scaled = self._scaler.transform(X).astype(np.float32)
        return self._compute_scores(X_scaled, exclude_self=False)

    def get_tau(self) -> float | None:
        """proposal §4.8 的 τ*（用于 binary prediction）。"""
        return self._tau

    # -------- 核心计算 §4.2 → 4.7 --------

    def _compute_scores(self, X, exclude_self: bool = False) -> np.ndarray:
        """对 X 中每个点 x_i，按 proposal §4.2 → 4.7（修订版）计算 score s_i。

        距离矩阵 D 与尺度 σ 经 `_estimate_sigma` / `_score_from_distances` 计算，
        与 `_select_hp` 共用同一套核函数（后者预计算 D/σ 复用以加速网格选参）。

        Args:
            X:            shape (n_query, d)，已标准化的查询点
            exclude_self: 当 X == X_train 时（fit 内部 / 网格选参），把对角距离置
                          inf 以排除自身（σ / 密度 / 边界冲突都随之排除自身）。
        """
        D = pairwise_distances(X, self._X_train).astype(np.float32)
        n_query, n_train = D.shape
        if exclude_self and n_query == n_train:
            np.fill_diagonal(D, np.inf)
        sigma = _estimate_sigma(D, self._X_train, self.sigma_mode,
                                self.k, self.epsilon)
        return _score_from_distances(
            D, sigma, self._anom_idx,
            self.lambda_0, self.beta, self.eta,
            self.lambda_min, self.lambda_max, self.density,
            self.score_combine, self.epsilon, self._X_train.shape[1])


# ============================================================
# 变体 wrapper（用验证集自动选最优超参）
# ============================================================

# 网格范围依据超参敏感性实验（analysis_out/sensitivity_*.csv）的峰值区间设定：
#   λ_0 峰值 ≈ 0.8（0.5~1.0 区间都好）；β 峰值 ≈ 0.5；η 峰值 ≈ 0.1
_GRID_LAMBDA0 = [0.5, 0.8, 1.0]
_GRID_BETA = [0.3, 0.5, 0.7]
_GRID_ETA = [0.1, 0.3, 0.5]

# 6 个变体（修订后 proposal §5.7 消融设计）
_VARIANTS = ('base', 'threshold', 'conflict', 'boundary', 'full', 'score-plus')


def _variant_grid(variant: str) -> list[dict]:
    """每个变体调它"自己定义的"自由超参，保持消融结构清晰：

      base / threshold : 仅调 λ_0（无监督密度骨架；β=η=0）
      conflict         : 调 λ_0 × η（C_i 只进分数，不校准边界；β=0, η>0）
      boundary / full  : 调 λ_0 × β（C_i 只校准边界，不进分数；β>0, η=0；主方法）
      score-plus       : 调 λ_0 × β × η（边界校准 + 额外 +η C_i）
    """
    grid = []
    for l0 in _GRID_LAMBDA0:
        if variant in ('base', 'threshold'):
            grid.append({'lambda_0': l0, 'beta': 0.0, 'eta': 0.0})
        elif variant == 'conflict':
            for e in _GRID_ETA:
                grid.append({'lambda_0': l0, 'beta': 0.0, 'eta': e})
        elif variant in ('boundary', 'full'):
            for b in _GRID_BETA:
                grid.append({'lambda_0': l0, 'beta': b, 'eta': 0.0})
        elif variant == 'score-plus':
            for b in _GRID_BETA:
                for e in _GRID_ETA:
                    grid.append({'lambda_0': l0, 'beta': b, 'eta': e})
    return grid


class _DFBCVariant:
    """单个 DFBC 变体；用"留出部分标注异常作验证集"自动选最优超参。

    验证方式（内部标签 CV）：
      把 n_a 个标注异常对半分成 A-source / held-out 两部分；
      用 A-source 计算边界冲突 C_i、训练打分；
      用 held-out 标注异常在"非 A-source 样本"中的平均排名分位作为验证分；
      取多折平均，选验证分最高的超参；最后用全部标注异常 refit。
    """

    def __init__(self, seed: int, variant: str):
        if variant not in _VARIANTS:
            raise ValueError(f'Unknown DFBC variant: {variant}')
        self.seed = seed
        self.variant = variant
        self.grid = _variant_grid(variant)
        self.model: _DFBCCore | None = None
        self.best_params: dict | None = None

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)

        if len(self.grid) == 1:
            best = self.grid[0]
        else:
            best = self._select_hp(X, y)

        self.best_params = best
        self.model = _DFBCCore(seed=self.seed, **best).fit(X, y)
        return self

    def predict_score(self, X) -> np.ndarray:
        if self.model is None:
            raise RuntimeError('Call fit() before predict_score()')
        return self.model.predict_score(X)

    def get_tau(self) -> float | None:
        return self.model.get_tau() if self.model is not None else None

    def get_selected_hp(self) -> dict:
        return self.best_params or {}

    # -------- 内部：验证集选参（预计算 D / σ 复用以加速） --------

    def _select_hp(self, X: np.ndarray, y: np.ndarray) -> dict:
        y = np.asarray(y, dtype=np.int64)
        anom_idx = np.where(y == 1)[0]
        n_anom = len(anom_idx)

        # —— 关键加速：D 与 σ 不依赖超参 (λ_0, β, η)，对（标准化后的）全数据只算
        #    一次，所有 hp / 折复用。把最贵的 O(n²d) pairwise 从 |grid|×2 次降到 1 次。
        ref = _DFBCCore(seed=self.seed)                 # 仅用于取固定默认超参
        Xf = np.asarray(X, dtype=np.float32)
        scaler = MinMaxScaler(clip=True).fit(Xf)        # §4.1 min-max（与 fit 一致）
        Xs = scaler.transform(Xf).astype(np.float32)
        D = pairwise_distances(Xs, Xs).astype(np.float32)
        np.fill_diagonal(D, np.inf)                     # exclude_self
        sigma = _estimate_sigma(D, Xs, ref.sigma_mode, ref.k, ref.epsilon)
        d_dim = Xs.shape[1]

        def _score(hp, src_idx):
            return _score_from_distances(
                D, sigma, src_idx,
                hp['lambda_0'], hp['beta'], hp['eta'],
                ref.lambda_min, ref.lambda_max, ref.density,
                ref.score_combine, ref.epsilon, d_dim)

        # 标注异常太少无法切分：退化为用全部标注、按已标注异常排名分位选参
        if n_anom < 4:
            best, best_score = self.grid[0], -np.inf
            for hp in self.grid:
                s = _score(hp, anom_idx)
                v = self._rank_pct(s, y == 1, pool=np.ones(len(y), bool))
                if v > best_score:
                    best_score, best = v, hp
            return best

        # 2 折标签 CV
        rng = np.random.RandomState(self.seed)
        shuffled = rng.permutation(anom_idx)
        half = n_anom // 2
        folds = [(shuffled[:half], shuffled[half:]),
                 (shuffled[half:], shuffled[:half])]

        best, best_score = self.grid[0], -np.inf
        for hp in self.grid:
            fold_scores = []
            for a_src, held in folds:
                s = _score(hp, a_src)                   # 只用 A-source 当标注
                held_mask = np.zeros(len(y), bool); held_mask[held] = True
                # 评分池：排除 A-source（它们被 C_i 影响，不公平）
                pool = np.ones(len(y), bool); pool[a_src] = False
                fold_scores.append(self._rank_pct(s, held_mask, pool))
            v = float(np.mean(fold_scores))
            if v > best_score:
                best_score, best = v, hp
        return best

    @staticmethod
    def _rank_pct(scores: np.ndarray, target_mask: np.ndarray,
                  pool: np.ndarray) -> float:
        """target 样本在 pool 内的平均排名分位（1=最高分，越大越好）。"""
        idx = np.where(pool)[0]
        if target_mask[idx].sum() == 0 or len(idx) < 2:
            return 0.0
        s = scores[idx]
        ranks = np.argsort(np.argsort(s)).astype(np.float64)   # 0..len-1
        pct = ranks / (len(idx) - 1)
        tgt = target_mask[idx]
        return float(pct[tgt].mean())


# ============================================================
# builder 工厂（给 algorithms.__init__.py 用；接受 **kwargs 兼容统一调用）
# ============================================================

def build_dfbc_base():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='base')
    return _b


def build_dfbc_threshold():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='threshold')
    return _b


def build_dfbc_conflict():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='conflict')
    return _b


def build_dfbc_boundary():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='boundary')
    return _b


def build_dfbc_full():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='full')
    return _b


def build_dfbc_score_plus():
    def _b(seed: int, **_): return _DFBCVariant(seed=seed, variant='score-plus')
    return _b
