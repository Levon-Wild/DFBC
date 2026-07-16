"""
超参敏感性扫描脚本（参照 BLDOD 论文 Fig. 6 / Fig. 10 的做法）。

对每个数据集 × 每个超参：扫描多个值，记录 AUCROC / F-measure 曲线，并
标注最优点。

扫描的超参（每个独立扫，固定其它为默认）：
  - BLDOD's λ:   ∈ [0.1, 5.0] 步长 0.1（51 个采样点）跟 BLDOD 原论文一致
  - DFBC's λ_0: ∈ [0.4, 3.0] 步长 0.1（27 点）
  - DFBC's β:    ∈ [0.0, 2.0] 步长 0.1（21 点）
  - DFBC's η:    ∈ [0.0, 3.0] 步长 0.1（31 点）

设计要点
--------
1. 直接调用算法内核（不走 worker.py + scheduler.py），因为这是简单串行扫
   不需要重型基础设施。
2. 每个数据集 × 每个超参点 × 1 seed（固定 seed=0 保证可比；多 seed 影响
   不大，且代价线性增）
3. 结果存 CSV，供 generate_paper_figures.py 画曲线

用法
----
  python -m dfbc.scripts.sensitivity --hyperparam all
  python -m dfbc.scripts.sensitivity --hyperparam lambda_p  # 只扫 BLDOD λ
  python -m dfbc.scripts.sensitivity --datasets 6_cardio 14_glass
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dfbc.data import load_dataset, list_datasets
from dfbc.metrics import compute_all


# ============================================================
# 扫描配置
# ============================================================

SENSITIVITY_GRIDS = {
    'lambda_p_bldod': {
        'algo': 'BLDOD',
        'param_name': 'lambda_p',
        'values': np.round(np.arange(0.1, 5.01, 0.1), 2),
        'description': "BLDOD 的 λ 参数（标准差系数）",
    },
    # 采样点精简到 5-8 个（导师意见 §10：横轴采样过密不利于展示鲁棒性）。
    # 关键：每个超参的扫描点必须【包含】主方法选参网格的每个点，再向两侧外扩，
    # 否则敏感性图上会缺少实际选参用到的点，成为审稿抨击点。
    #   选参网格：λ_0∈{0.5,0.8,1.0}, β∈{0.3,0.5,0.7}, η∈{0.1,0.3,0.5}
    'lambda_0_dfbc': {
        'algo': 'DFBC',
        'param_name': 'lambda_0',
        'values': np.array([0.3, 0.5, 0.8, 1.0, 1.5, 2.0]),   # ⊇ {0.5,0.8,1.0}
        'description': "DFBC 的 λ_0 初始 deviation 参数（§4.2）",
    },
    'beta_dfbc': {
        'algo': 'DFBC',
        'param_name': 'beta',
        'values': np.array([0.0, 0.3, 0.5, 0.7, 1.0]),        # ⊇ {0.3,0.5,0.7}
        'description': "DFBC 的 β conflict-guided 边界校准强度（§4.4）",
    },
    'eta_dfbc': {
        'algo': 'DFBC',
        'param_name': 'eta',
        'values': np.array([0.0, 0.1, 0.3, 0.5, 1.0]),        # ⊇ {0.1,0.3,0.5}
        'description': "DFBC 的 η 边界冲突度分数加成强度（§4.7，可选项）",
    },
}


# ============================================================
# 单次实验
# ============================================================

def _run_one(X, y, algo: str, param_name: str, value, seed: int,
             n_a: int = 30, test_size: float = 0.3):
    """对一个 (dataset, hyperparam value, seed) 跑一次，返回 metrics dict。"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y,
    )

    if algo == 'BLDOD':
        from dfbc.methods.bldod import _BLDOD
        model = _BLDOD(seed=seed, **{param_name: float(value)})
        model.fit(X_train, y_train)
        scores = model.predict_score(X_test)
    elif algo == 'DFBC':
        from dfbc.methods.dfbc import _DFBCCore
        # 半监督：mask y_train 到 n_a 个标注异常
        rng = np.random.RandomState(seed)
        anomaly_idx = np.where(y_train == 1)[0]
        if n_a < len(anomaly_idx):
            keep = rng.choice(anomaly_idx, n_a, replace=False)
            y_masked = np.zeros_like(y_train)
            y_masked[keep] = 1
        else:
            y_masked = y_train.copy()
        # 扫某参数时固定其它为主方法配置 (λ_0=0.8, β=0.5, η=0)，被扫描的参数覆盖默认。
        # 主方法 DFBC-full 取 η=0；扫 η 时该默认被扫描点覆盖，以观察其边际效应。
        kwargs = {'seed': seed, 'beta': 0.5, 'eta': 0.0,
                  'lambda_0': 0.8, **{param_name: float(value)}}
        model = _DFBCCore(**kwargs)
        model.fit(X_train, y_masked)
        scores = model.predict_score(X_test)
    else:
        raise ValueError(f'Unsupported algo: {algo}')

    return compute_all(y_test, scores)


# ============================================================
# 主流程
# ============================================================

def run(hyperparam: str, datasets: list[str], output_dir: Path,
        seed: int = 0, n_a: int = 30):
    cfg = SENSITIVITY_GRIDS[hyperparam]
    algo = cfg['algo']
    param_name = cfg['param_name']
    values = cfg['values']

    print(f'\n=== Sensitivity scan: {hyperparam} ({cfg["description"]}) ===')
    print(f'Algorithm: {algo}, parameter: {param_name}, '
          f'{len(values)} values × {len(datasets)} datasets × 1 seed')

    rows = []
    for ds in datasets:
        try:
            X, y, info = load_dataset(ds)
        except Exception as exc:
            print(f'  [skip] {ds}: {exc}')
            continue
        for v in values:
            try:
                metrics = _run_one(X, y, algo, param_name, float(v),
                                    seed=seed, n_a=n_a)
            except Exception as exc:
                print(f'  [err] {ds} @ {param_name}={v}: {exc}')
                metrics = {'aucroc': float('nan'), 'aucpr': float('nan'),
                            'f1': float('nan'),
                            'detection_rate_top_n': float('nan')}
            row = {'dataset': ds, 'algo': algo, 'param': param_name,
                   'value': float(v), 'seed': seed}
            row.update({k: v for k, v in metrics.items()
                        if isinstance(v, (int, float))})
            rows.append(row)
        print(f'  [ok] {ds} ({len(values)} 个点跑完)')

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / f'sensitivity_{hyperparam}.csv'
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'\n[ok] {len(df)} 条记录 → {out_csv}')

    # 给每个数据集打出 best value（论文 Fig. 10 用）
    best = df.dropna(subset=['aucroc']).loc[
        df.dropna(subset=['aucroc']).groupby('dataset')['aucroc'].idxmax()
    ][['dataset', 'value', 'aucroc']]
    best_csv = output_dir / f'sensitivity_{hyperparam}_optimal.csv'
    best.to_csv(best_csv, index=False, encoding='utf-8-sig')
    print(f'[ok] 每个数据集最优 {param_name} → {best_csv}')


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--hyperparam', default='all',
                   choices=['all'] + list(SENSITIVITY_GRIDS.keys()))
    p.add_argument('--datasets', nargs='+', default=None,
                   help='默认全部 20 个')
    p.add_argument('--output-dir', type=Path, default=Path('analysis'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-a', type=int, default=30,
                   help='DFBC 扫描时的固定 n_a（BLDOD 无监督忽略）')
    args = p.parse_args()

    datasets = args.datasets or list_datasets()
    hyperparams = (list(SENSITIVITY_GRIDS.keys())
                   if args.hyperparam == 'all' else [args.hyperparam])

    for hp in hyperparams:
        run(hp, datasets, args.output_dir, seed=args.seed, n_a=args.n_a)
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
