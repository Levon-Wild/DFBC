"""analysis / plotting 共用工具：加载 summary、算法分组、指标定义。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# 算法分组（顺序也用于图表里的展示顺序）
ALGO_GROUPS = {
    'unsupervised': ['LOF', 'KNN', 'IForest', 'HBOS', 'ECOD', 'COPOD', 'BLDOD'],
    'semi_sup_baseline': ['DeepSAD', 'DevNet', 'PReNet',
                          'RoSAS', 'AnoOnly', 'NNG-Mix'],
    'dfbc': ['DFBC-base', 'DFBC-threshold', 'DFBC-conflict',
             'DFBC-boundary', 'DFBC-full', 'DFBC-score-plus'],
}

# 全部算法的展示顺序
ALGO_ORDER = (ALGO_GROUPS['unsupervised']
              + ALGO_GROUPS['semi_sup_baseline']
              + ALGO_GROUPS['dfbc'])

# 论文报告的指标（ADBench 主指标 + BLDOD 额外指标）
RANKING_METRICS = [
    'aucroc',                 # ADBench 主指标 1
    'aucpr',                  # ADBench 主指标 2
    'f1',                     # BLDOD F-measure
    'balanced_accuracy',
    'precision_at_k',
    'detection_rate_top_n',   # BLDOD 前 n 点检测率
    'detection_rate_top_2n',  # BLDOD 前 2n 点检测率
]
ALL_METRICS = RANKING_METRICS + ['time_total_sec']


def algo_group(name: str) -> str:
    for g, lst in ALGO_GROUPS.items():
        if name in lst:
            return g
    return 'other'


def load_summary(summary_csv: Path) -> pd.DataFrame:
    """读 summary.csv，返回全部行（含失败行）。"""
    df = pd.read_csv(summary_csv)
    return df


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    """只保留 status=ok 的行。"""
    return df[df['status'] == 'ok'].copy()


def filter_n_a(df: pd.DataFrame, n_a: int | None) -> pd.DataFrame:
    """固定半监督的某一档 n_a；无监督的 n_a=0 始终保留。

    n_a=None 时返回原 df（跨所有 n_a）。
    """
    if n_a is None:
        return df
    return df[df['n_a'].isin([0, n_a])].copy()


def present_algos(df: pd.DataFrame) -> list[str]:
    """按 ALGO_ORDER 返回 summary 里实际出现的算法。"""
    present = set(df['algorithm'].unique())
    return [a for a in ALGO_ORDER if a in present]
