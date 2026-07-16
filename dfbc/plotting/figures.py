"""常规论文图：boxplot / heatmap / n_a 灵敏度 / 检测 bar。

对应：
  ADBench Fig 4c   AUCROC boxplot
  ADBench Fig 4d   runtime boxplot
  ADBench Fig 4b   标签量灵敏度曲线（= 我们的 n_a 灵敏度，RQ3）
  BLDOD  Fig 7     前 n / 2n 检测 stacked bar
  (heatmap)        数据集 × 算法 AUCROC 矩阵
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dfbc.analysis.common import present_algos
from dfbc.plotting.style import apply_style, color, disp


def boxplot_metric(df_ok: pd.DataFrame, metric: str, out: Path,
                   ylabel: str | None = None, logy: bool = False) -> None:
    """某指标跨数据集×n_a×seed 的箱线图（ADBench Fig 4c/d 风格）。"""
    apply_style()
    algos = present_algos(df_ok)
    data = [df_ok[df_ok['algorithm'] == a][metric].dropna().values
            for a in algos]

    fig, ax = plt.subplots(figsize=(max(10, len(algos) * 0.7), 6))
    bp = ax.boxplot(data, labels=algos, patch_artist=True, showmeans=True,
                    showfliers=False,   # 不画离群点圆圈
                    meanprops={'marker': 'D', 'markerfacecolor': 'white',
                               'markeredgecolor': 'black', 'markersize': 5})
    for patch, a in zip(bp['boxes'], algos):
        patch.set_facecolor(color(a))
        patch.set_alpha(0.85)
    
    # ---- 字体大小设置 ----
    ax.set_ylabel(ylabel or metric, fontsize=24)               # y轴标签
    ax.set_title(f'{metric} distribution across datasets × n_a × seeds', 
                 fontsize=20)                                  # 图标题（题注）20
    ax.set_xticklabels(algos, rotation=45, ha='right', fontsize=24)  # x轴刻度标签
    ax.tick_params(axis='both', labelsize=24)                  # 所有刻度标签（包括y轴）
    
    if logy:
        ax.set_yscale('log')
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(out)
    plt.close()

def heatmap_aucroc(df_ok: pd.DataFrame, out: Path,
                   n_a: int | None = 30) -> None:
    """数据集 × 算法 的 AUCROC 热图（已按 n_a 过滤的 df 传进来即可）。"""
    apply_style()
    mat = df_ok.pivot_table(index='dataset', columns='algorithm',
                            values='aucroc', aggfunc='mean')
    order = [a for a in present_algos(df_ok) if a in mat.columns]
    mat = mat[order]

    fig, ax = plt.subplots(figsize=(max(10, len(order) * 0.65),
                                    max(6, len(mat) * 0.42)))
    im = ax.imshow(mat.values, cmap='RdYlGn', vmin=0.4, vmax=1.0, aspect='auto')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha='right')
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index)
    plt.colorbar(im, ax=ax, label='AUC-ROC')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=6.5)
    suffix = f'n_a={n_a}' if n_a is not None else 'all n_a'
    ax.set_title(f'AUC-ROC heatmap ({suffix})')
    plt.savefig(out)
    plt.close()


# 12 个半监督算法各分配一组（marker, 线型），配合颜色区分，避免颜色相近看不清
_LINE_STYLES = {
    # DFBC 系列：实线 + 大 marker + 粗，强调（论文主角）
    'DFBC-base':       dict(marker='o', ls='-',  lw=2.6, ms=7),
    'DFBC-threshold':  dict(marker='s', ls='-',  lw=2.6, ms=7),
    'DFBC-conflict':   dict(marker='D', ls='-',  lw=2.6, ms=7),
    'DFBC-boundary':   dict(marker='^', ls='-',  lw=2.6, ms=7),
    'DFBC-full':       dict(marker='*', ls='-',  lw=3.0, ms=12),
    'DFBC-score-plus': dict(marker='p', ls='-',  lw=2.6, ms=7),
    # baseline：虚线/点线 + 小 marker，弱化
    'DeepSAD':  dict(marker='v', ls='--', lw=1.6, ms=5),
    'DevNet':   dict(marker='<', ls='--', lw=1.6, ms=5),
    'PReNet':   dict(marker='>', ls='--', lw=1.6, ms=5),
    'RoSAS':    dict(marker='P', ls=':',  lw=1.8, ms=6),
    'AnoOnly':  dict(marker='X', ls=':',  lw=1.8, ms=6),
    'NNG-Mix':  dict(marker='h', ls='-.', lw=1.8, ms=6),
}


def na_sensitivity(df_ok: pd.DataFrame, out: Path) -> None:
    """半监督算法的 AUCROC vs n_a 折线图（ADBench Fig 4b / RQ3）。"""
    apply_style()
    semi = df_ok[df_ok['kind'] == 'semi_supervised']
    if semi.empty:
        return
    pivot = semi.pivot_table(index='n_a', columns='algorithm',
                             values='aucroc', aggfunc='mean')
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for a in pivot.columns:
        st = _LINE_STYLES.get(a, dict(marker='o', ls='-', lw=2, ms=5))
        ax.plot(pivot.index, pivot[a], color=color(a), label=disp(a),
                markeredgecolor='black', markeredgewidth=0.4, **st)
    
    # ---- 坐标轴标签 ----
    ax.set_xlabel('$n_a$', fontsize=24)
    ax.set_ylabel('AUC-ROC', fontsize=24)
    
    # ---- 刻度数字字体 ----
    ax.set_xticks(sorted(pivot.index))
    ax.tick_params(axis='both', labelsize=24)
    
    # ---- 图标题（题注），字体设为 16 ----
    # ax.set_title('Sensitivity to label scarcity (RQ3)', fontsize=16)
    
    # ---- 手动扩展 y 轴下限，为图例留出空间 ----
    ax.set_ylim(bottom=0.50)   # <--- 新增这一行
    
    ax.legend(ncol=2, fontsize=14, loc='lower right', framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.savefig(out)
    plt.close()


def detection_bars(df_ok: pd.DataFrame, out: Path) -> None:
    """前 n / 2n 点检测数 + 检测率（BLDOD Fig 7 风格，4 panel）。"""
    if 'detection_in_top_n' not in df_ok.columns:
        return
    apply_style()
    algos = present_algos(df_ok)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    specs = [
        ('detection_in_top_n', 'sum', '(a) Detection count in top n'),
        ('detection_in_top_2n', 'sum', '(b) Detection count in top 2n'),
        ('detection_rate_top_n', 'mean', '(c) Detection rate in top n'),
        ('detection_rate_top_2n', 'mean', '(d) Detection rate in top 2n'),
    ]
    for ax, (col, agg, title) in zip(axes.flat, specs):
        vals = (df_ok.groupby('algorithm')[col].agg(agg)
                .reindex(algos))
        ax.bar(range(len(algos)), vals.values,
               color=[color(a) for a in algos])
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels(algos, rotation=45, ha='right', fontsize=8)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)
    plt.suptitle('Detection criteria (BLDOD-style Fig. 7)', fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out)
    plt.close()


def ranking_bar(df_ok: pd.DataFrame, out: Path) -> None:
    """算法平均 AUCROC bar chart（排序）。"""
    apply_style()
    rank = (df_ok.groupby('algorithm')['aucroc'].mean()
            .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(rank)), rank.values,
           color=[color(a) for a in rank.index])
    ax.set_xticks(range(len(rank)))
    ax.set_xticklabels(rank.index, rotation=45, ha='right')
    ax.set_ylabel('Mean AUC-ROC')
    ax.set_ylim(0.4, 1.0)
    ax.axhline(0.5, color='gray', ls='--', alpha=0.4)
    ax.set_title('Algorithm ranking by mean AUC-ROC')
    for i, v in enumerate(rank.values):
        ax.text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(out)
    plt.close()
