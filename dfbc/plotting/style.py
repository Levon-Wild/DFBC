"""绘图共用配色 + 算法分组 + matplotlib 全局设置。"""

from __future__ import annotations

import matplotlib
matplotlib.use('Agg')   # headless（服务器无显示）
import matplotlib.pyplot as plt


# 算法配色：无监督=冷色，半监督 baseline=暖色，DFBC=品红强调
ALGO_COLORS = {
    'LOF': '#a6cee3', 'KNN': '#1f78b4', 'IForest': '#b2df8a',
    'HBOS': '#33a02c', 'ECOD': '#fb9a99', 'COPOD': '#e31a1c',
    'BLDOD': '#fdbf6f',
    'DeepSAD': '#ff7f00', 'DevNet': '#cab2d6', 'PReNet': '#6a3d9a',
    'RoSAS': '#bcbd22', 'AnoOnly': '#b15928', 'NNG-Mix': '#17becf',
    'DFBC-base': '#fcc5c0', 'DFBC-threshold': '#fa9fb5',
    'DFBC-conflict': '#f768a1', 'DFBC-boundary': '#dd3497',
    'DFBC-full': '#7a0177', 'DFBC-score-plus': '#ae017e',
}

# 分组背景色（ADBench Fig 4 用浅黄/绿/紫区分 un-/semi-/full-sup）
GROUP_BG = {
    'unsupervised': '#fffde7',
    'semi_sup_baseline': '#e8f5e9',
    'dfbc': '#fce4ec',
}


def color(algo: str) -> str:
    return ALGO_COLORS.get(algo, '#888888')


def apply_style() -> None:
    """统一论文风格。"""
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'figure.dpi': 100,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
    })


# 变体显示简称（图例/表格统一命名；投稿英文版）
DISPLAY_NAME = {
    'DFBC-base': 'DFBC-0',
    'DFBC-threshold': 'DFBC-T',
    'DFBC-conflict': 'DFBC-C',
    'DFBC-boundary': 'DFBC-B',
    'DFBC-full': 'DFBC',
    'DFBC-score-plus': 'DFBC+',
}


def disp(algo: str) -> str:
    """算法全名 → 图例/表格显示简称（未登记的原样返回）。"""
    return DISPLAY_NAME.get(algo, algo)
