"""
OpenML 数据集加载器（按 proposal Section 6.1 要求）。

设计:
  1. 启动时检查本地缓存（默认 cache 目录）有没有对应 .npz 文件；有就直接读
  2. 没有就用 `openml` 包从远端拉、做 AD 格式转换、存为 .npz
  3. AD 格式转换:
     - 特征: 数值列直接用；categorical 列做 one-hot encoding
     - 标签: 在 OpenML 上原本是多分类/二分类目标列；
             取**最少的那一类**作 anomaly (y=1)，其它合并为 normal (y=0)
     - 缺失值: 用列均值填补
     - 标准化: 这一步留给下游 worker.py 跟其它数据集一致处理

一次性下载用法（手动）:
  python -m dfbc.data.openml_loader --download-all

随后 worker.py 透明地 load_dataset('openml_31') 即可，不会重复联网。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OpenMLEntry:
    """OpenML 数据集元数据 + AD 转换规则。"""
    name: str                  # 我们 registry 里的名字，形如 'openml_31_credit_g'
    openml_id: int             # OpenML dataset id
    anomaly_value: str | int   # 取原标签列里这个值的样本作 anomaly
    description: str           # 简短描述


# 精选 6 个 OpenML AD-friendly 数据集（跟 ADBench 不重叠）
OPENML_DATASETS: list[OpenMLEntry] = [
    OpenMLEntry('openml_31_credit_g',  31,    'bad',
                'German Credit (Statlog), bad credit as anomaly'),
    OpenMLEntry('openml_1063_kc2',     1063,  'yes',
                'NASA software defect (kc2), yes=defect'),
    OpenMLEntry('openml_1067_kc1',     1067,  'True',
                'NASA software defect (kc1)'),
    OpenMLEntry('openml_1487_ozone',   1487,  '1',
                'Ozone level detection (8hr), 1=ozone'),
    OpenMLEntry('openml_1489_phoneme', 1489,  '2',
                'Phoneme (nasal vs oral), minority class=anomaly'),
    OpenMLEntry('openml_40701_churn',  40701, '1',
                'Customer churn, 1=churn'),
]


def _default_cache_dir() -> Path:
    env = os.environ.get('DFBC_OPENML_CACHE')
    if env:
        return Path(env)
    # 跟 ADBench 数据集放一起，方便统一管理
    return Path(__file__).resolve().parent / '_openml_cache'


def cache_path(name: str) -> Path:
    return _default_cache_dir() / f'{name}.npz'


def _convert_to_ad(X, y, anomaly_value, name: str) -> tuple[np.ndarray, np.ndarray]:
    """把 OpenML 的 (X DataFrame, y Series) 转成 AD 格式 (X np, y np)。"""
    import pandas as pd
    # 1. 特征：数值列保留；类别列 one-hot
    X_num = X.select_dtypes(include=[np.number])
    X_cat = X.select_dtypes(exclude=[np.number])
    # 缺失值用均值填补
    X_num = X_num.fillna(X_num.mean())
    if X_cat.shape[1] > 0:
        X_cat = pd.get_dummies(X_cat, drop_first=False).astype(float)
        X_full = pd.concat([X_num.reset_index(drop=True),
                            X_cat.reset_index(drop=True)], axis=1)
    else:
        X_full = X_num
    X_np = X_full.to_numpy(dtype=np.float32)

    # 2. 标签：anomaly_value 那类标 1，其它 0
    y_str = y.astype(str).str.strip()
    anom = str(anomaly_value).strip()
    if anom not in set(y_str.unique()):
        raise ValueError(
            f'{name}: 找不到 anomaly_value={anom!r}，y 列实际值: '
            f'{sorted(y_str.unique())[:10]}'
        )
    y_np = (y_str == anom).astype(np.int64).to_numpy()

    n_anom = int(y_np.sum())
    if n_anom == 0 or n_anom == len(y_np):
        raise ValueError(f'{name}: 标签转换后 anomaly 数量异常: {n_anom}/{len(y_np)}')
    if n_anom / len(y_np) > 0.5:
        # 异常率 > 50% 说明 anomaly_value 选反了，对调
        y_np = 1 - y_np
    return X_np, y_np


def download_and_cache(entry: OpenMLEntry, *, force: bool = False) -> Path:
    """从 OpenML 拉数据，转 AD 格式，存成 .npz。返回缓存路径。

    并发安全：多个 worker 子进程可能同时调用这个函数。我们用 fcntl 文件锁
    保证同一个数据集只有一个进程在下载，其他进程等它写完。否则 OpenML 自己
    的 parquet 缓存会被并发写覆盖（Could not open Parquet ... 0 bytes）。
    """
    import fcntl

    out = cache_path(entry.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        return out

    # 用 .lock 文件做进程间互斥，跟 .npz 同目录便于清理
    lock_path = out.with_suffix(out.suffix + '.lock')
    with open(lock_path, 'w') as lock_f:
        # 阻塞直到拿到独占锁；其他进程会在这里排队
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)

        # 拿到锁后再检查一次（双重检查）：可能其他进程已经下载完了
        if out.exists() and not force:
            return out

        try:
            import openml
        except ImportError:
            raise RuntimeError(
                "需要 openml 包：pip install openml\n"
                "或者跳过 OpenML 数据集，只用 ADBench"
            )

        print(f'[openml] 拉取 id={entry.openml_id} ({entry.name}) ...')
        ds = openml.datasets.get_dataset(
            entry.openml_id, download_data=True,
            download_qualities=False, download_features_meta_data=False,
        )
        X, y, _, _ = ds.get_data(target=ds.default_target_attribute,
                                  dataset_format='dataframe')
        if y is None:
            raise RuntimeError(f'{entry.name}: OpenML 数据集没有 default target')

        X_np, y_np = _convert_to_ad(X, y, entry.anomaly_value, entry.name)
        # 原子写：先写 .partial 再 rename，避免其他进程读到半成品。
        # 注意 np.savez_compressed 会自动给 path 加 .npz 后缀；所以我们传
        # `<name>.partial` 给它，它实际写 `<name>.partial.npz`，再 rename。
        tmp_prefix = out.with_suffix('.partial')        # 例: xxx.partial
        np.savez_compressed(tmp_prefix, X=X_np, y=y_np)  # 实际写 xxx.partial.npz
        actual_tmp = Path(str(tmp_prefix) + '.npz')     # xxx.partial.npz
        os.replace(actual_tmp, out)
        print(f'[openml] 已缓存 {out}  shape={X_np.shape}  '
              f'anomaly_ratio={y_np.mean()*100:.2f}%')

    # 锁随 with 块退出自动释放
    return out


def load_openml(name: str) -> tuple[np.ndarray, np.ndarray]:
    """从本地缓存加载 OpenML AD 数据。如果缓存不存在就触发下载。"""
    entry = next((e for e in OPENML_DATASETS if e.name == name), None)
    if entry is None:
        raise KeyError(f'未注册的 OpenML 数据集: {name}; '
                       f'可用: {[e.name for e in OPENML_DATASETS]}')
    path = download_and_cache(entry)
    with np.load(path, allow_pickle=True) as d:
        return np.asarray(d['X']), np.asarray(d['y'])


def main() -> int:
    """命令行：一次性下载所有 OpenML 数据集到缓存。"""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--download-all', action='store_true')
    p.add_argument('--force', action='store_true', help='覆盖现有缓存')
    p.add_argument('--cache-dir', type=Path, default=None,
                   help=f'缓存目录，默认 {_default_cache_dir()}')
    args = p.parse_args()

    if args.cache_dir:
        os.environ['DFBC_OPENML_CACHE'] = str(args.cache_dir)

    if args.download_all:
        for entry in OPENML_DATASETS:
            try:
                download_and_cache(entry, force=args.force)
            except Exception as e:
                print(f'[fail] {entry.name}: {e}')
        print(f'\n缓存目录: {_default_cache_dir()}')
        for f in sorted(_default_cache_dir().glob('*.npz')):
            print(f'  {f.name}  ({f.stat().st_size // 1024} KB)')
    else:
        p.print_help()
    return 0


if __name__ == '__main__':
    main()
