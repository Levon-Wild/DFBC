"""超参敏感性曲线（BLDOD Fig 6/10 风格）。

输入 = dfbc.scripts.sensitivity 产生的 analysis*/sensitivity_*.csv。
每个超参一张图：每个数据集一条曲线，黑点标最优值。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dfbc.plotting.style import apply_style


def plot_sensitivity_file(csv_path: Path, out: Path) -> None:
    """画一个 sensitivity csv（一个超参）的曲线。"""
    apply_style()
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    param = df['param'].iloc[0] if 'param' in df.columns else 'value'

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for ds, sub in df.groupby('dataset'):
        sub = sub.sort_values('value')
        ax1.plot(sub['value'], sub['aucroc'], marker='o', ms=2, lw=1,
                 label=ds)
        # 标最优点
        if sub['aucroc'].notna().any():
            bi = sub['aucroc'].idxmax()
            ax1.scatter([sub.loc[bi, 'value']], [sub.loc[bi, 'aucroc']],
                        color='black', s=25, zorder=10)
        if 'f1' in sub.columns:
            ax2.plot(sub['value'], sub['f1'], marker='o', ms=2, lw=1)

    ax1.set_ylabel('AUC-ROC')
    ax1.set_title(f'Sensitivity to {param} (black dot = per-dataset optimum)')
    ax1.legend(fontsize=6, ncol=4, loc='lower right')
    ax1.grid(alpha=0.3)
    ax2.set_xlabel(param)
    ax2.set_ylabel('F1-score')
    ax2.grid(alpha=0.3)
    plt.savefig(out)
    plt.close()


# 图2敏感性展示用的代表性数据集：覆盖不同领域/规模/异常率，非按结果挑选
# （医学 breastw/cardio/thyroid、信号 Ionosphere、字符 letter/pendigits、
#   遥感 satellite、化学 musk），以体现参数鲁棒性在多样数据上的一致性。
_SENSITIVITY_DATASETS = [
    '4_breastw', '6_cardio', '18_Ionosphere', '20_letter',
    '25_musk', '28_pendigits', '30_satellite', '38_thyroid',
]


def plot_sensitivity_combined(sensitivity_dir: Path, out: Path,
                              select_datasets: list[str] | None = None) -> None:
    """把 λ_0/β/η 三个超参的敏感性曲线合并成一张图（论文图2）。

    导师意见 §10：只展示单一指标 AUC-ROC、精简数据集到 5--8 个、采样点 5--8 个；
    子图小标题置于下方并编号 (a)(b)。版面为 2 行 × 1 列（λ_0、β；η 行按投稿要求移除）。
    """
    apply_style()
    select = set(select_datasets or _SENSITIVITY_DATASETS)
    specs = [('lambda_0_dfbc', r'$\lambda_0$'),
             ('beta_dfbc',     r'$\beta$')]   # η 行按投稿要求移除
    dfs = []
    for key, disp in specs:
        p = sensitivity_dir / f'sensitivity_{key}.csv'
        if p.exists():
            d = pd.read_csv(p)
            if not d.empty:
                d = d[d['dataset'].isin(select)]
                if not d.empty:
                    dfs.append((disp, d))
    if not dfs:
        print('  [skip] 没找到 sensitivity_*.csv（或过滤后为空）')
        return
    nrow = len(dfs)

    # 统一数据集配色（跨行一致，共享 legend）
    all_ds = sorted({ds for _, d in dfs for ds in d['dataset'].unique()})
    cmap = plt.get_cmap('tab10')
    color = {ds: cmap(i % 10) for i, ds in enumerate(all_ds)}

    fig, axes = plt.subplots(nrow, 1, figsize=(8.5, 4.4 * nrow),
                             squeeze=False)
    seq = 'abcdefgh'
    line_by_ds = {}
    for r, (disp, d) in enumerate(dfs):
        ax = axes[r][0]
        for ds, sub in d.groupby('dataset'):
            sub = sub.sort_values('value')
            ln, = ax.plot(sub['value'], sub['aucroc'], marker='o', ms=6,
                          lw=1.8, color=color[ds], label=ds)
            line_by_ds.setdefault(ds, ln)
        ax.set_ylabel('AUC-ROC', fontsize=24)
        ax.set_xlabel(disp, fontsize=24)
        ax.grid(alpha=0.3)
        ax.margins(x=0.03)
        ax.tick_params(labelsize=24)   # 对齐图4 na_sensitivity
        # 子图小标题放到下方并编号（导师意见 §10）
        ax.text(0.5, -0.32, f'({seq[r]}) Sensitivity of DFBC-full to {disp}',
                transform=ax.transAxes, ha='center', va='top', fontsize=20)

    # ---- 底部共享数据集 legend ----
    labels = list(line_by_ds.keys())
    handles = [line_by_ds[l] for l in labels]
    fig.tight_layout(h_pad=3.5)
    fig.legend(handles, labels, loc='upper center', ncol=4,
               fontsize=14, frameon=False, handlelength=1.6,
               columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f'  [ok] {out.name}')


def plot_all(sensitivity_dir: Path, out_dir: Path) -> None:
    """对目录下所有 sensitivity_*.csv 画图（跳过 *_optimal.csv）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(sensitivity_dir.glob('sensitivity_*.csv'))
             if 'optimal' not in f.name]
    if not files:
        print('  [skip] 没找到 sensitivity_*.csv，先跑 '
              'python -m dfbc.scripts.sensitivity')
        return
    for f in files:
        name = f.stem.replace('sensitivity_', '')
        plot_sensitivity_file(f, out_dir / f'sensitivity_{name}.png')
        print(f'  [ok] sensitivity_{name}.png')
