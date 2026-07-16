"""
σ_i 估计方式的 ablation 实验。

背景：proposal §4.2 把 σ_i 称为 "local scale parameter"，并明确 std-of-distances
只是 "one practical choice"。初次实现用字面的 'knn_std' 导致 DFBC-base 在多个
数据集上 AUCROC < 0.5（系统性反向），因为密集簇中心点的 k-NN 距离方差≈0 → r_i≈0
→ 被误判为异常。

本脚本在所有数据集上跑 DFBC-base（β=0, η=0, 纯无监督密度）× 4 种 σ_mode，
并与 BLDOD（DFBC 的无监督前身）对比。正确的 σ_mode 应该让 DFBC-base 的 AUCROC
回到 BLDOD/LOF/KNN 的合理区间（≈ 0.6-0.8），而不是 0.5。

用法
----
  python -m dfbc.scripts.sigma_ablation
  python -m dfbc.scripts.sigma_ablation --datasets 6_cardio 25_musk 43_WDBC
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dfbc.data import load_dataset, list_datasets
from dfbc.metrics import compute_all

SIGMA_MODES = ['knn_std', 'knn_mean', 'local_feature_std', 'global']
DENSITY_MODES = ['count_raw', 'kernelized']
SEEDS = [0, 1, 2]


def _dfbc_base_score(X_train, y_train, X_test, sigma_mode, density, seed):
    from dfbc.methods.dfbc import _DFBCCore
    # DFBC-base：β=0, η=0（纯无监督密度骨架），变 sigma_mode × density
    model = _DFBCCore(seed=seed, beta=0.0, eta=0.0, lambda_0=2.0,
                      sigma_mode=sigma_mode, density=density)
    model.fit(X_train, y_train)
    return model.predict_score(X_test)


def _bldod_score(X_train, y_train, X_test, seed):
    from dfbc.methods.bldod import _BLDOD
    model = _BLDOD(seed=seed, lambda_p=1.0)
    model.fit(X_train, y_train)
    return model.predict_score(X_test)


def run(datasets, output_dir: Path):
    rows = []
    for ds in datasets:
        try:
            X, y, info = load_dataset(ds)
        except Exception as exc:
            print(f'[skip] {ds}: {exc}')
            continue

        for seed in SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.3, random_state=seed, stratify=y)

            # BLDOD 参照
            try:
                s = _bldod_score(Xtr, ytr, Xte, seed)
                rows.append({'dataset': ds, 'method': 'BLDOD', 'seed': seed,
                             'aucroc': compute_all(yte, s)['aucroc']})
            except Exception as exc:
                print(f'[err] {ds} BLDOD: {exc}')

            # sigma_mode × density 的 2D grid（DFBC-base）
            for mode in SIGMA_MODES:
                for dens in DENSITY_MODES:
                    try:
                        s = _dfbc_base_score(Xtr, ytr, Xte, mode, dens, seed)
                        rows.append({
                            'dataset': ds,
                            'method': f'DFBC-base[{mode}|{dens}]',
                            'seed': seed,
                            'aucroc': compute_all(yte, s)['aucroc']})
                    except Exception as exc:
                        print(f'[err] {ds} {mode}|{dens}: {exc}')
        print(f'[ok] {ds}')

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'sigma_ablation_raw.csv', index=False,
              encoding='utf-8-sig')

    # 汇总：每个 method 跨数据集 × seed 的平均 AUCROC
    pivot = df.pivot_table(index='method', values='aucroc',
                           aggfunc='mean').round(4).sort_values(
        'aucroc', ascending=False)
    pivot.to_csv(output_dir / 'sigma_ablation_summary.csv', encoding='utf-8-sig')

    print('\n' + '=' * 60)
    print('σ_mode ablation：DFBC-base 各模式 vs BLDOD（平均 AUCROC）')
    print('=' * 60)
    print(pivot.to_string())

    # 每数据集对比矩阵
    mat = df.pivot_table(index='dataset', columns='method',
                         values='aucroc', aggfunc='mean').round(3)
    mat.to_csv(output_dir / 'sigma_ablation_per_dataset.csv',
               encoding='utf-8-sig')
    print('\n每数据集对比（行=数据集）:')
    print(mat.to_string())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--output-dir', type=Path, default=Path('analysis'))
    args = p.parse_args()
    datasets = args.datasets or list_datasets()
    run(datasets, args.output_dir)
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
