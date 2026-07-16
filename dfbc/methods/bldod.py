"""
BLDOD: Boundary-aware Local Density-based Outlier Detection (Aydın, 2023).

实现严格按论文 Algorithm 1（MATLAB 参考实现 baselines_ref/BLDOD/MATLAB/BLDOD.m）。

⚠️ 不要参照 baselines_ref/BLDOD/Python/BLDOD.py —— 它有两处 bug:
  1. 用 X.std(1) 按行算 std（应该是 X.std(0) 按列）
  2. 用 sqrt(D*D).sum(axis=1) = L1 距离（应该是 sqrt((D*D).sum(axis=1)) = L2）

算法 (Algorithm 1)
------------------
  Input:  X ∈ R^{m × d}, λ ∈ R^+
  γ ← λ * ‖σ_X‖_2          # σ_X 是按列的标准差向量 (d,)
  for i in 1..m:
      D ← X - x_i           # 减去当前点
      N_i ← #{j : ‖D_j‖_2 ≤ γ}   # 计数 γ 球内的点
  F ← (max(N) - N_i) / (max(N) - min(N))    # 归一化
  return F                  # 大 = 更异常

接口跟其它 baseline wrapper 一致：fit(X, y=None) + predict_score(X)。
BLDOD 是无监督算法，y_train 被忽略。

向量化实现避免 m 次 Python 循环（论文里是 O(m²d)，向量化后用 sklearn
pairwise_distances 算一次距离矩阵）。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances


class _BLDOD:
    """Boundary-aware Local Density-based Outlier Detection.

    Args:
        seed: 用于复现（BLDOD 是确定性算法，seed 主要用于一致性）
        lambda_p: λ 参数，论文推荐 ≈ 1（默认）；λ ∈ [0.4, 1.4] 在多数
                  ODDS 数据集上是最优区间
    """

    def __init__(self, seed: int = 0, lambda_p: float = 1.0):
        self.seed = seed
        self.lambda_p = float(lambda_p)
        self._X_train: np.ndarray | None = None
        self._gamma: float | None = None

    def fit(self, X_train, y_train=None):
        """无监督算法：y_train 忽略。

        BLDOD 是 transductive：fit 时存训练集；predict 时对每个 query
        点计算它跟训练集的密度（按论文 Algorithm 1 改造 inductive 版本）。
        """
        X = np.asarray(X_train, dtype=np.float64)
        self._X_train = X

        # 按列标准差 σ_X (shape d,)
        std_per_col = X.std(axis=0, ddof=0)
        # γ = λ * ||σ||_2
        self._gamma = self.lambda_p * float(np.linalg.norm(std_per_col, ord=2))
        return self

    def predict_score(self, X):
        """对 query 点 X 计算 BLDOD anomaly score。

        论文 Algorithm 1 是 transductive 的（对 X 自身计算）。这里改造为
        inductive：对每个 query 点 x，N(x) = #{j ∈ X_train : ‖x - X_train_j‖ ≤ γ}。
        当 X = X_train 时退化为原算法。

        Returns:
            scores: shape (n_query,)，越大越异常
        """
        if self._X_train is None or self._gamma is None:
            raise RuntimeError('Call fit() before predict_score()')

        X = np.asarray(X, dtype=np.float64)

        # pairwise L2 距离：每个 query 点到所有训练点
        D = pairwise_distances(X, self._X_train, metric='euclidean')   # (n_query, m_train)
        # 每个 query 点：γ 球内的训练点数
        N = (D <= self._gamma).sum(axis=1).astype(np.float64)

        # 归一化到 [0, 1]；max(N) - min(N) 是 N 自身的极差
        n_max, n_min = N.max(), N.min()
        if n_max > n_min:
            F = (n_max - N) / (n_max - n_min)
        else:
            F = np.zeros_like(N)   # 所有点 N 相同 → 都不是 outlier
        return F


# BLDOD 的 λ 超参网格（对齐导师论文 §3.3.2 WFRDA：0.1~2.0 步长 0.1）
# 无监督方法在公平协议下用标注异常作验证集从这个网格选最优 λ。
BLDOD_HP_GRID: list[dict] = [
    {'lambda_p': round(0.1 * i, 1)} for i in range(1, 21)
]


def build_bldod(lambda_p: float = 1.0):
    """工厂：返回 build(seed, **hp) -> _BLDOD。

    默认 λ=1（论文 §5/§7 推荐）；公平协议下 worker 会从 BLDOD_HP_GRID
    用验证集选最优 λ，覆盖此默认。
    """
    def _b(seed: int, **hp):
        return _BLDOD(seed=seed, lambda_p=hp.get('lambda_p', lambda_p))
    return _b
