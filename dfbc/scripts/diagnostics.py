"""边界侵入率 + 局部密度变化诊断实验（导师意见 §7）。

对若干代表性数据集，用主方法配置（λ_0=0.8, β=0.5, η=0）计算：
  §7.1 加权边界侵入率 = 标注异常对局部密度的核加权贡献占比
       R_in = Σ_i A_i / Σ_i ρ_i，其中 A_i = Σ_{j∈X_A} 1[d_ij≤r_i]·K(d_ij, r_i)；
       校准收缩边界后，异常落在邻域内的核权重衰减，该占比随之下降。
       （用二值侵入率 1[d^A≤r] 在 β<1 时数学上恒不变，故改用加权占比体现效果。）
  §7.2 受冲突样本（C_i>0）的局部密度变化 Δρ = ρ_i - ρ_i^(0) 与分数变化 Δs。

输出：diagnostics.csv（逐数据集统计）+ diag_intrusion_rate.png（侵入率柱状图）
      + diag_density_change.png（受冲突样本 Δρ 箱线图）。

用法
----
  python -m dfbc.scripts.diagnostics --output-dir analysis_out
  python -m dfbc.scripts.diagnostics --datasets 6_cardio 38_thyroid --n-a 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import MinMaxScaler

from dfbc.data import load_dataset
from dfbc.methods.dfbc import _estimate_sigma, compute_boundary_diagnostics


# 代表性数据集（覆盖不同规模 / 维度 / 异常率）与主方法配置
_DEFAULT_DATASETS = ['6_cardio', '18_Ionosphere', '25_musk',
                     '30_satellite', '38_thyroid']
_LAMBDA0, _BETA, _LAMBDA_MIN = 0.8, 0.5, 0.3


def _split_labeled(y, n_a, seed):
    """与 worker._split_labeled 一致：随机抽 n_a 个真实异常作标注集。"""
    rng = np.random.RandomState(seed)
    anom = np.where(y == 1)[0]
    n_lab = min(max(n_a, 0), len(anom) - 1)
    mask = np.zeros(len(y), dtype=bool)
    if n_lab > 0:
        mask[rng.choice(anom, size=n_lab, replace=False)] = True
    return mask


def run_one(dataset, n_a, seed, lambda_0=_LAMBDA0, beta=_BETA):
    X, y, _ = load_dataset(dataset)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    # min-max（与 DFBC 内核一致）
    Xs = MinMaxScaler(clip=True).fit_transform(X).astype(np.float32)
    labeled = _split_labeled(y, n_a, seed)
    anom_idx = np.where(labeled)[0]

    D = pairwise_distances(Xs, Xs).astype(np.float32)
    np.fill_diagonal(D, np.inf)                    # exclude_self（leave-one-out）
    sigma = _estimate_sigma(D, Xs, 'global', 20, 1e-9)
    diag = compute_boundary_diagnostics(
        D, sigma, anom_idx, lambda_0, beta,
        _LAMBDA_MIN, lambda_0, 'kernelized', 1e-9, Xs.shape[1])

    C = diag['C']
    rho0, rho, s0, s = diag['rho0'], diag['rho'], diag['s0'], diag['s']
    A0, A = diag['A0'], diag['A']
    conf = C > 0                                    # 受冲突样本集合
    n_conf = int(conf.sum())
    d_rho = rho - rho0
    # §7.1 加权侵入率 = 标注异常核贡献占总局部密度的比例（校准后应下降）
    R_in0 = float(A0.sum() / (rho0.sum() + 1e-12))
    R_in = float(A.sum() / (rho.sum() + 1e-12))
    return {
        'dataset': dataset, 'n': int(len(y)), 'n_a': int(labeled.sum()),
        'R_in0': R_in0, 'R_in': R_in, 'delta_R_in': R_in - R_in0,
        'n_conflict': n_conf,
        'mean_rho0_conf': float(rho0[conf].mean()) if n_conf else float('nan'),
        'mean_rho_conf': float(rho[conf].mean()) if n_conf else float('nan'),
        # Δρ 的均值/标准差/负占比（供论文表 tab:diag_density）
        'mean_delta_rho_conf': (float(d_rho[conf].mean())
                                if n_conf else float('nan')),
        'std_delta_rho_conf': (float(d_rho[conf].std())
                               if n_conf else float('nan')),
        'median_delta_rho_conf': (float(np.median(d_rho[conf]))
                                  if n_conf else float('nan')),
        'pct_delta_rho_neg': (float((d_rho[conf] < 0).mean() * 100.0)
                              if n_conf else float('nan')),
        'mean_delta_s_conf': (float((s - s0)[conf].mean())
                              if n_conf else float('nan')),
        '_delta_rho_conf': d_rho[conf],            # 供箱线图（不写入 CSV）
    }


def _plot(results, out_dir):
    import matplotlib.pyplot as plt
    from dfbc.plotting.style import apply_style
    apply_style()
    names = [r['dataset'] for r in results]
    x = np.arange(len(names))

    # §7.1 侵入率柱状图（字体对齐图4 na_sensitivity：轴 24 / 图例 14）
    fig, ax = plt.subplots(figsize=(10, 6.5))
    w = 0.38
    ax.bar(x - w / 2, [r['R_in0'] for r in results], w,
           label=r'Before calib. $R_{in}^{\mathrm{wt},(0)}$', color='#d95f5f')
    ax.bar(x + w / 2, [r['R_in'] for r in results], w,
           label=r'After calib. $R_{in}^{\mathrm{wt}}$', color='#5f8fd9')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=20)
    ax.set_ylabel('Weighted intrusion rate', fontsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.legend(fontsize=14)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'diag_intrusion_rate.pdf', bbox_inches='tight')
    plt.close()

    # §7.2 受冲突样本密度变化箱线图（字体对齐图4：轴 24）
    fig, ax = plt.subplots(figsize=(10, 6.5))
    data = [r['_delta_rho_conf'] for r in results]
    ax.boxplot(data, showfliers=False)
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=20)
    ax.set_ylabel(r'$\Delta\rho = \rho - \rho^{(0)}$', fontsize=24)
    ax.tick_params(axis='y', labelsize=24)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'diag_density_change.pdf', bbox_inches='tight')
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=None,
                   help=f'默认 {_DEFAULT_DATASETS}')
    p.add_argument('--n-a', type=int, default=30)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output-dir', type=Path, default=Path('analysis_out'))
    args = p.parse_args()
    datasets = args.datasets or _DEFAULT_DATASETS
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for ds in datasets:
        try:
            r = run_one(ds, args.n_a, args.seed)
            results.append(r)
            print(f'  [ok] {ds}: R_in {r["R_in0"]:.3f}→{r["R_in"]:.3f} '
                  f'(Δ={r["delta_R_in"]:+.3f}), 受冲突样本 {r["n_conflict"]}, '
                  f'中位Δρ={r["median_delta_rho_conf"]:.4g}')
        except Exception as e:
            print(f'  [err] {ds}: {type(e).__name__}: {e}')

    if not results:
        print('没有成功的数据集，退出。')
        return 1

    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')}
                       for r in results])
    csv = args.output_dir / 'diagnostics.csv'
    df.to_csv(csv, index=False, encoding='utf-8-sig')
    print(f'\n[ok] 表 → {csv}')
    _plot(results, args.output_dir)
    print(f'[ok] 图 → {args.output_dir}/diag_intrusion_rate.pdf, '
          f'diag_density_change.pdf')
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
