"""
3 个已有的半监督深度 baseline wrapper（proposal 6.2）。

来自 adbench 包：
  - DeepSAD: torch 实现，在主 env 跑
  - PReNet:  torch 实现，在主 env 跑
  - DevNet:  Keras 2.x 时代实现 → 必须在 adbench-legacy env 跑

统一接口与 PyOD wrapper 一致：fit(X_train, y_train) + predict_score(X_test)。
"""

from __future__ import annotations


class _DeepSAD:
    """adbench 的 DeepSAD wrapper。

    注意：adbench 内部 DeepSAD.pretrain() 把 batch_size=128 硬编码 +
    DataLoader drop_last=True。要求 n_train >= 128，否则触发
    ZeroDivisionError。我们 dataset registry 里已避开 n < 256 的数据集，
    所以这里不再做样本复制。
    """
    def __init__(self, seed: int):
        from adbench.baseline.DeepSAD.src.run import DeepSAD as _DeepSADImpl
        self.model = _DeepSADImpl(seed=seed)

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict_score(self, X_test):
        return self.model.predict_score(X_test)


class _DevNet:
    """DevNet 使用 PyTorch 复现版（见 devnet_torch.py），不再依赖 Keras。"""
    def __init__(self, seed: int):
        from dfbc.methods.devnet_torch import DevNetTorch
        self.model = DevNetTorch(seed=seed)

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict_score(self, X_test):
        return self.model.predict_score(X_test)


class _PReNet:
    def __init__(self, seed: int):
        from adbench.baseline.PReNet.run import PReNet as _PReNetImpl
        self.model = _PReNetImpl(seed=seed)

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict_score(self, X_test):
        return self.model.predict_score(X_test)


def build_deepsad():
    def _b(seed: int): return _DeepSAD(seed)
    return _b


def build_devnet():
    def _b(seed: int): return _DevNet(seed)
    return _b


def build_prenet():
    def _b(seed: int): return _PReNet(seed)
    return _b
