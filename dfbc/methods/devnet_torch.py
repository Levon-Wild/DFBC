"""
DevNet PyTorch 复现。

参考：Pang et al., "Deep Anomaly Detection with Deviation Networks"
      KDD 2019. 原作者 Keras 实现见 _external/anoonly/baseline/DevNet/run.py

复现要点（跟原版逐项对齐）:
  1. 架构：3 选 1
       network_depth=4: 1000→250→20→1（"deeper"）
       network_depth=2: 20→1（默认）
       network_depth=1: 1（无隐层）
  2. Deviation loss:
       ref ~ N(0,1), 5000 个样本
       dev = (score - mean(ref)) / std(ref) ≈ score
       inlier_loss = dev
       outlier_loss = confidence_margin (=5) - dev
       loss = (1-y) * |inlier_loss| + y * |outlier_loss|
  3. L2 regularization 0.01 加在隐层权重上（手动加，跟 Keras l2(0.01) 等价）
  4. 训练: 50 epoch × 20 batch/epoch × batch_size 64
  5. 平衡采样: 每个 batch 一半正常一半异常（即使数据不平衡）
  6. 优化器: RMSprop, lr=0.001（Keras 默认）
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 模型架构
# ============================================================

class _DevNet1(nn.Module):
    """network_depth=1：无隐层（线性映射）。"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.score = nn.Linear(input_dim, 1)
        self.hidden_layers = []   # 没有 L2 regularized 的隐层

    def forward(self, x):
        return self.score(x).squeeze(-1)


class _DevNet2(nn.Module):
    """network_depth=2：单隐层（默认）。"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.h1 = nn.Linear(input_dim, 20)
        self.score = nn.Linear(20, 1)
        self.hidden_layers = [self.h1]

    def forward(self, x):
        x = F.relu(self.h1(x))
        return self.score(x).squeeze(-1)


class _DevNet4(nn.Module):
    """network_depth=4：3 隐层 deeper architecture。"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.h1 = nn.Linear(input_dim, 1000)
        self.h2 = nn.Linear(1000, 250)
        self.h3 = nn.Linear(250, 20)
        self.score = nn.Linear(20, 1)
        self.hidden_layers = [self.h1, self.h2, self.h3]

    def forward(self, x):
        x = F.relu(self.h1(x))
        x = F.relu(self.h2(x))
        x = F.relu(self.h3(x))
        return self.score(x).squeeze(-1)


def _build_arch(input_dim: int, network_depth: int) -> nn.Module:
    if network_depth == 1: return _DevNet1(input_dim)
    if network_depth == 2: return _DevNet2(input_dim)
    if network_depth == 4: return _DevNet4(input_dim)
    raise ValueError(f'network_depth 必须是 1/2/4，给了 {network_depth}')


# ============================================================
# Deviation Loss
# ============================================================

def _deviation_loss(score: torch.Tensor, y: torch.Tensor,
                    ref: torch.Tensor, confidence_margin: float = 5.0) -> torch.Tensor:
    """Z-score 形式的 deviation loss（跟 Keras 原版 deviation_loss 一致）。

    Args:
        score: shape (batch,) 模型输出的 anomaly score
        y:     shape (batch,) 标签 (0=normal, 1=anomaly)
        ref:   shape (5000,)  从 N(0,1) 抽的参考分布
    """
    # Keras 原版里 `dev = (y_pred - mean(ref)) / std(ref)` 后紧接着
    # `dev = y_pred` 把它覆盖了——所以实际生效的是直接 score。
    # mean(N(0,1)) ≈ 0, std ≈ 1, 所以两者数值上几乎一致。这里跟原版一致用 score。
    dev = score
    inlier_loss = dev                                # 正常希望 score → 0
    outlier_loss = confidence_margin - dev           # 异常希望 score ≥ 5
    return ((1.0 - y) * torch.abs(inlier_loss) +
            y * torch.abs(outlier_loss)).mean()


# ============================================================
# Main DevNet class（与其它 wrapper 一致的 fit/predict_score 接口）
# ============================================================

class DevNetTorch:
    """DevNet PyTorch 复现，接口跟其它 dfbc baseline 一致。"""

    def __init__(self,
                 seed: int,
                 network_depth: int = 2,
                 epochs: int = 50,
                 batch_size: int = 64,
                 nb_batch: int = 20,
                 lr: float = 1e-3,
                 l2_lambda: float = 0.01,
                 confidence_margin: float = 5.0,
                 ref_size: int = 5000,
                 device: str | None = None):
        self.seed = seed
        self.network_depth = network_depth
        self.epochs = epochs
        self.batch_size = batch_size
        self.nb_batch = nb_batch
        self.lr = lr
        self.l2_lambda = l2_lambda
        self.confidence_margin = confidence_margin
        self.ref_size = ref_size
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model: nn.Module | None = None

    def _seed_all(self) -> None:
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def _balanced_batch(self, X: np.ndarray,
                        outlier_idx: np.ndarray, inlier_idx: np.ndarray,
                        rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
        """每 batch 偶数位放 normal，奇数位放 anomaly。跟 Keras 原版逻辑等价。"""
        dim = X.shape[1]
        ref = np.empty((self.batch_size, dim), dtype=np.float32)
        labels = np.empty(self.batch_size, dtype=np.float32)
        n_in, n_out = len(inlier_idx), len(outlier_idx)
        for i in range(self.batch_size):
            if i % 2 == 0:
                sid = rng.choice(n_in)
                ref[i] = X[inlier_idx[sid]]
                labels[i] = 0.0
            else:
                sid = rng.choice(n_out)
                ref[i] = X[outlier_idx[sid]]
                labels[i] = 1.0
        return ref, labels

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self._seed_all()
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)

        outlier_idx = np.where(y == 1)[0]
        inlier_idx = np.where(y == 0)[0]
        if len(outlier_idx) == 0:
            # 无标注异常的极端情况：退化为只有 inlier_loss 的训练
            # 这种场景 DevNet 论文不支持；返回一个 score=0 的恒等模型
            # 但 worker 在 n_a >= 1 时不会触发这条路径。
            print('[DevNetTorch] warning: 训练集没有任何 anomaly label，'
                  '模型退化为只能给 normal 区域低分。')

        # 参考分布：5000 个 N(0,1)
        rng = np.random.RandomState(self.seed)
        ref_np = rng.normal(loc=0., scale=1., size=self.ref_size)
        ref = torch.tensor(ref_np, dtype=torch.float32, device=self.device)

        # 模型 + 优化器
        input_dim = X.shape[1]
        self.model = _build_arch(input_dim, self.network_depth).to(self.device)
        optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.lr)

        # 训练循环
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for _ in range(self.nb_batch):
                # 平衡采样
                if len(outlier_idx) > 0:
                    xb, yb = self._balanced_batch(X, outlier_idx, inlier_idx, rng)
                else:
                    # 全 inlier 退化
                    sid = rng.choice(len(inlier_idx), self.batch_size, replace=True)
                    xb = X[inlier_idx[sid]]
                    yb = np.zeros(self.batch_size, dtype=np.float32)

                xb_t = torch.from_numpy(xb).to(self.device)
                yb_t = torch.from_numpy(yb).to(self.device)

                optimizer.zero_grad()
                score = self.model(xb_t)
                loss = _deviation_loss(score, yb_t, ref,
                                        confidence_margin=self.confidence_margin)
                # L2 regularization on hidden layer weights（手动加，跟 Keras 一致）
                for layer in self.model.hidden_layers:
                    loss = loss + self.l2_lambda * (layer.weight ** 2).sum()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            # 默认不打印每 epoch 的 loss，避免日志爆炸

        return self

    @torch.no_grad()
    def predict_score(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError('请先调 fit')
        self.model.eval()
        X = np.asarray(X, dtype=np.float32)
        X_t = torch.from_numpy(X).to(self.device)
        scores = self.model(X_t).cpu().numpy()
        return scores
