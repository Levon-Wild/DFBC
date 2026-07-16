"""
DFBC 实验数据集 registry：20 个数据集，覆盖 proposal Section 6.1 的全部 4 个来源。

  - ADBench 14 个（包含 ODDS + UCI 子集；ADBench 论文自述 collected from
    ODDS, UCI and Kaggle）
  - OpenML 6 个（跟 ADBench 完全不重叠，由 dfbc/data/openml_loader.py
    下载 + 转 AD 格式后缓存到本地 .npz）

避开样本数 ≥ 100k 的内存大户（10_cover/11_donors/13_fraud 等都被剔除）。

样本数范围: 148 - 7603（COF/LOF/SOD 在 7.6k 上的距离矩阵约 460 MB，安全）
特征数范围: 5 - 166
异常率范围: ~6% - 35%
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class DatasetInfo:
    name: str           # 用于结果文件名 / CLI 标识
    source: str         # 'adbench' / 'odds' / 'openml' / ...
    expected_n: int     # 期望样本数（用于校验）
    expected_d: int     # 期望特征数


# ADBench 14 个（精选自 47 个 Classical，避开内存大户 + 保持多样性）
_ADBENCH_14 = [
    DatasetInfo('4_breastw',          'adbench', 683,  9),
    DatasetInfo('6_cardio',           'adbench', 1831, 21),
    DatasetInfo('7_Cardiotocography', 'adbench', 2114, 21),
    DatasetInfo('14_glass',           'adbench', 214,  9),
    DatasetInfo('18_Ionosphere',      'adbench', 351,  33),
    DatasetInfo('20_letter',          'adbench', 1600, 32),
    # 21_Lymphography 移除：n=148 < DeepSAD 内部 batch_size=128 + drop_last=True
    # 触发 ZeroDivisionError；换成 43_WDBC，保留医疗领域代表，样本数安全
    DatasetInfo('43_WDBC',            'adbench', 367,  30),
    DatasetInfo('24_mnist',           'adbench', 7603, 100),
    DatasetInfo('25_musk',            'adbench', 3062, 166),
    DatasetInfo('28_pendigits',       'adbench', 6870, 16),
    DatasetInfo('30_satellite',       'adbench', 6435, 36),
    DatasetInfo('31_satimage-2',      'adbench', 5803, 36),
    DatasetInfo('38_thyroid',         'adbench', 3772, 6),
    DatasetInfo('41_Waveform',        'adbench', 3443, 21),
]

# OpenML 6 个（不跟 ADBench 重叠；one-hot 后维度不定，用 0 占位）
_OPENML_6 = [
    DatasetInfo('openml_31_credit_g',  'openml', 0, 0),
    DatasetInfo('openml_1063_kc2',     'openml', 0, 0),
    DatasetInfo('openml_1067_kc1',     'openml', 0, 0),
    DatasetInfo('openml_1487_ozone',   'openml', 0, 0),
    DatasetInfo('openml_1489_phoneme', 'openml', 0, 0),
    DatasetInfo('openml_40701_churn',  'openml', 0, 0),
]

DATASETS: dict[str, DatasetInfo] = {d.name: d for d in (_ADBENCH_14 + _OPENML_6)}


def list_datasets() -> list[str]:
    """返回 registry 中所有数据集名称。"""
    return list(DATASETS.keys())


def _adbench_root() -> Path:
    """ADBench .npz 文件所在目录。优先用 env var, 否则从已装的 adbench 包推断。"""
    env = os.environ.get('ADBENCH_DATA') or os.environ.get('ADBENCH_DATASET_ROOT')
    if env:
        return Path(env)
    # 兜底：从已 import 的 adbench 包推断
    try:
        import adbench
        return Path(adbench.__file__).parent / 'datasets' / 'Classical'
    except ImportError:
        raise RuntimeError(
            '找不到 ADBench 数据。请设置 ADBENCH_DATA 环境变量指向 '
            'Classical/ 目录，或在环境里 pip install adbench。'
        )


def load_dataset(name: str, root: Optional[Path] = None) -> tuple[np.ndarray, np.ndarray, DatasetInfo]:
    """加载数据集，返回 (X, y, info)。

    Args:
        name: registry 中的 dataset name
        root: 可选，数据集根目录；不指定则从环境变量推断（仅 source='adbench' 用）
    """
    if name not in DATASETS:
        raise KeyError(f'未注册的数据集: {name}; 可用: {list_datasets()}')
    info = DATASETS[name]

    if info.source == 'openml':
        from dfbc.data.openml_loader import load_openml
        X, y = load_openml(name)
        return _clean_features(X, name), y.astype(int), info

    if info.source == 'adbench':
        root = root or _adbench_root()
        path = root / f'{name}.npz'
        if not path.exists():
            raise FileNotFoundError(f'数据文件不存在: {path}')
        with np.load(path, allow_pickle=True) as d:
            X = np.asarray(d['X'])
            y = np.asarray(d['y']).astype(int)
        # 轻度校验：样本数/特征数对得上预期吗？
        if X.shape != (info.expected_n, info.expected_d):
            import warnings
            warnings.warn(
                f'{name} 实际 shape={X.shape}, 预期 ({info.expected_n}, {info.expected_d})。'
                ' 可能 ADBench 版本不同，继续使用。'
            )
        return _clean_features(X, name), y, info

    raise NotImplementedError(f'source={info.source!r} 暂未支持')


def _clean_features(X: np.ndarray, name: str, std_thresh: float = 1e-8) -> np.ndarray:
    """删掉零方差/近常数特征列。

    背景：ECOD/COPOD 对"几乎全同值"的特征列算偏度时会 catastrophic
    cancellation → score 全 NaN（如 24_mnist 的图像背景像素恒为 0）。
    常数列不含任何判别信息，删掉对所有算法都安全，且能让需要标准化的算法
    （DFBC/RoSAS）不会除以 ~0 的 std。
    """
    X = np.asarray(X, dtype=np.float64)
    std = X.std(axis=0)
    keep = std > std_thresh
    n_drop = int((~keep).sum())
    if n_drop > 0:
        import warnings
        warnings.warn(
            f'{name}: 删除 {n_drop} 个零方差/近常数特征列 '
            f'（{X.shape[1]} → {int(keep.sum())} 维），防止 ECOD/COPOD 出 NaN'
        )
        X = X[:, keep]
    return X
