"""
3 个新 baseline wrapper（proposal Section 6.2）。

源代码位于 `dfbc/methods/_external/`，从导师提供的本地参考代码 baselines_ref/ 复制：
  - rosas/    Xu et al., RoSAS (EMNLP 2023)
  - anoonly/  Wang et al., AnoOnly: Half-Supervised Anomaly Detection (2023)
  - nngmix/   Cao et al., NNG-Mix (2024) —— 仅参考；wrapper 内部把核心
              augmentation 逻辑直接实现成函数，避免 import 它的 argparse 脚本

接口统一为 fit(X_train, y_train) + predict_score(X_test)，跟其它 baseline 一致。
半监督设定下，y_train 是 worker 在 _mask_labels 之后的 0/1 向量：
  1 = 暴露给模型的 n_a 个标注异常
  0 = 未标注（包括其它真实异常 + 所有正常样本）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_EXT = Path(__file__).resolve().parent / '_external'


def _add_path(rel: str) -> None:
    """把 _external 下某子目录加进 sys.path（用于让 baseline 的相对 import 生效）。"""
    p = str(_EXT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


# ============================================================
# RoSAS
# ============================================================

class _RoSAS:
    """RoSAS (EDOSNet + 三元组对比 + score loss) wrapper。

    原项目代码位置: _external/rosas/RoSAS.py
    参数从 _external/rosas/configs.yaml 读取，并覆盖 seed/device。

    关键修正：RoSAS 用 lr=0.005 训练 EDOSNet 但内部没做特征标准化；
    在业务数据集（如 NASA kc1/kc2 的软件指标，不同特征量级差 1000x）上
    会导致第 1 个 epoch 就梯度爆炸 loss=NaN。我们在 wrapper 这层加
    StandardScaler，跟其它 baseline（adbench 的 DeepSAD/PReNet 内部都
    做了 scaling）行为一致。
    """

    def __init__(self, seed: int):
        import torch
        import yaml

        _add_path('rosas')
        from RoSAS import RoSAS as _Impl

        cfg_path = _EXT / 'rosas' / 'configs.yaml'
        params = yaml.safe_load(cfg_path.read_text())['model_params']['rosas']
        params['seed'] = seed
        params['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
        params.setdefault('use_es', True)
        self._params = params
        self._Impl = _Impl
        self.model = None
        self._scaler = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        from sklearn.preprocessing import StandardScaler

        # 特征标准化（修 NaN loss 的关键）
        self._scaler = StandardScaler()
        X_train = self._scaler.fit_transform(X_train).astype(np.float32)

        # RoSAS 需要验证集做 early stopping。从训练集分 10% 做 val。
        rng = np.random.RandomState(int(self._params['seed']))
        n = len(X_train)
        idx = rng.permutation(n)
        val_n = max(int(0.1 * n), 1)
        val_idx, tr_idx = idx[:val_n], idx[val_n:]

        X_tr = X_train[tr_idx]
        y_tr = np.asarray(y_train[tr_idx], dtype=np.int64)
        X_val = X_train[val_idx]
        y_val = np.asarray(y_train[val_idx], dtype=np.int64)

        # 实例化
        try:
            self.model = self._Impl(**self._params)
        except TypeError:
            # 配置里可能有版本不认的字段，剔掉重试
            safe = {k: v for k, v in self._params.items()
                    if k in ('device', 'nbatch_per_epoch', 'epochs', 'batch_size',
                             'lr', 'n_emb', 'alpha', 'margin', 'beta',
                             'score_loss', 'seed', 'use_es')}
            self.model = self._Impl(**safe)

        self.model.fit(X_tr, y_tr, val_x=X_val, val_y=y_val)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        # 测试集用 fit 阶段同样的 scaler transform
        X = self._scaler.transform(X).astype(np.float32)
        return np.asarray(self.model.predict(X))


def build_rosas():
    def _b(seed: int): return _RoSAS(seed)
    return _b


# ============================================================
# AnoOnly  (paper default: PReNet + anomaly_only loss)
# ============================================================

class _AnoOnly:
    """AnoOnly with PReNet base learner.

    AnoOnly 本质是把 base learner（DeepSAD/DevNet/PReNet/FEAWAD）训练
    损失中的 normal 部分剔除（anomaly_only=True）。论文里 PReNet-AnoOnly
    通常是默认配置；这里也跟随。

    AnoOnly 自带改造过的 PReNet 在 _external/anoonly/baseline/PReNet/。

    实现注意：原版 PReNet 默认 batch_size=512，每个 batch 要采样 256 个
    unlabeled 样本 (replace=False)。在小数据集上（如 14_glass, 21_Lymphography）
    训练集只有 100-200 样本，会触发 "Cannot take a larger sample than population"。
    我们 lazy 构造 model，在 fit() 时根据数据集大小动态降 batch_size。
    """

    def __init__(self, seed: int, base: str = 'PReNet'):
        self.seed = seed
        self.base = base
        self.model = None   # lazy 构造，要等 fit() 拿到训练集大小

    def _build_model(self, n_train: int):
        # AnoOnly 的相对 import 'from baseline.PReNet.model import prenet'
        # 需要 _external/anoonly 在 sys.path 的最前面
        _add_path('anoonly')
        # 原版默认 512；动态降到 ≤ n_train * 2 // 3（留余地给标签采样）
        # PReNet 的 sampler 需要 batch_size // 2 个 unlabeled，所以 batch_size 不能
        # 超过 unlabeled 数 × 2。保守降到 min(512, n_train // 4 * 2)。
        batch_size = min(512, max(8, (n_train // 4) * 2))
        if self.base == 'PReNet':
            from baseline.PReNet.run import PReNet as _PReNet
            self.model = _PReNet(seed=self.seed, anomaly_only=True,
                                  batch_size=batch_size)
        elif self.base == 'DeepSAD':
            from baseline.DeepSAD.src.run import DeepSAD as _DeepSAD
            self.model = _DeepSAD(seed=self.seed, anomaly_only=True)
        else:
            raise ValueError(f'AnoOnly 不支持的 base learner: {self.base}')

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self._build_model(n_train=len(X_train))
        self.model.fit(X_train, y_train)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_score(X))


def build_anoonly():
    def _b(seed: int): return _AnoOnly(seed)
    return _b


# ============================================================
# NNG-Mix  (NN-guided mixup augmentation + DeepSAD)
# ============================================================

class _NNGMix:
    """NNG-Mix: 通过最近邻引导的 mixup 生成合成异常，再用 DeepSAD 训练。

    我们不直接 import NNG-Mix 的 argparse 脚本，而是把它 nng_mix 方法的
    augmentation 逻辑重写为函数（更可控、不依赖它的 myutils/data_generator）。
    DeepSAD 用 adbench 包里那份（跟其它 baseline 一致）。

    参数取自 NNG-Mix 论文默认：
      - num_times = 10         （每个真实异常生成 10 个合成）
      - nn_k = 10              （labeled anomaly → unlabeled 的 NN 数）
      - nn_k_anomaly = 10      （labeled anomaly → labeled anomaly 的 NN 数）
      - mixup α = β = 0.2
    """

    def __init__(self, seed: int, num_times: int = 10,
                 nn_k: int = 10, nn_k_anomaly: int = 10,
                 mixup_alpha: float = 0.2, mixup_beta: float = 0.2):
        self.seed = seed
        self.num_times = num_times
        self.nn_k = nn_k
        self.nn_k_anomaly = nn_k_anomaly
        self.mixup_alpha = mixup_alpha
        self.mixup_beta = mixup_beta
        self.deepsad = None

    @staticmethod
    def _nng_mix(anomaly_data: np.ndarray, unlabeled_data: np.ndarray,
                 n_gen: int, nn_k: int, nn_k_anomaly: int,
                 alpha: float, beta: float, seed: int) -> np.ndarray:
        """复现 NNG-Mix `nng_mix` 方法的核心增强逻辑。

        以 50% 概率在 (anomaly, 该 anomaly 的 NN unlabeled) 之间 mixup，
        50% 概率在 (anomaly, 该 anomaly 的 NN anomaly) 之间 mixup。
        """
        from scipy import spatial
        rng = np.random.RandomState(seed)
        n_a = anomaly_data.shape[0]
        n_u = unlabeled_data.shape[0]
        if n_a == 0 or n_u == 0:
            return np.empty((0, anomaly_data.shape[1] if n_a > 0 else
                             unlabeled_data.shape[1]))

        tree_u = spatial.KDTree(unlabeled_data)
        tree_a = spatial.KDTree(anomaly_data) if n_a >= 1 else None

        out = []
        for _ in range(n_gen):
            i1 = int(rng.choice(n_a))
            if rng.uniform() > 0.5:
                # mix labeled anomaly ↔ NN unlabeled
                k = min(nn_k, n_u)
                _, ind = tree_u.query(anomaly_data[i1], k=k)
                ind = np.atleast_1d(ind)
                i2 = int(rng.choice(ind))
                lam = rng.beta(alpha, beta)
                sample = lam * anomaly_data[i1] + (1 - lam) * unlabeled_data[i2]
            else:
                # mix labeled anomaly ↔ NN labeled anomaly
                k = max(min(nn_k_anomaly, n_a), 1)
                _, ind = tree_a.query(anomaly_data[i1], k=k)
                ind = np.atleast_1d(ind).reshape(-1)
                if len(ind) > 1:
                    i2 = int(rng.choice(ind))
                    tries = 0
                    while i2 == i1 and tries < 5:
                        i2 = int(rng.choice(ind))
                        tries += 1
                else:
                    i2 = int(ind[0])
                lam = rng.beta(alpha, beta)
                sample = lam * anomaly_data[i2] + (1 - lam) * anomaly_data[i1]
            out.append(np.asarray(sample).reshape(-1))
        return np.vstack(out)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        from adbench.baseline.DeepSAD.src.run import DeepSAD

        anomaly_data = X_train[y_train == 1]
        unlabeled_data = X_train[y_train == 0]

        if len(anomaly_data) == 0:
            # 没标签时退化为纯无监督的 DeepSAD（n_a=0 的极端情况会触发）
            self.deepsad = DeepSAD(seed=self.seed)
            self.deepsad.fit(X_train, y_train)
            return self

        # 1) 生成合成异常
        n_gen = anomaly_data.shape[0] * self.num_times
        synthetic = self._nng_mix(
            anomaly_data, unlabeled_data, n_gen,
            self.nn_k, self.nn_k_anomaly,
            self.mixup_alpha, self.mixup_beta, self.seed,
        )
        # 2) 合并：unlabeled + (真实+合成 anomaly)
        aug_anomaly = np.vstack([anomaly_data, synthetic]) if len(synthetic) else anomaly_data
        new_X = np.vstack([unlabeled_data, aug_anomaly])
        new_y = np.concatenate([
            np.zeros(len(unlabeled_data), dtype=int),
            np.ones(len(aug_anomaly), dtype=int),
        ])

        self.deepsad = DeepSAD(seed=self.seed)
        self.deepsad.fit(new_X, new_y)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.deepsad.predict_score(X))


def build_nngmix():
    def _b(seed: int): return _NNGMix(seed)
    return _b
