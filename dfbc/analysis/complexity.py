"""时间复杂度表（对应 BLDOD Table 3）。

理论复杂度是查表（来自各算法原论文），实测时间从 summary.csv 聚合。
m = 样本数, d = 特征数, k = 邻居数, t = 树数, n_a = 标注异常数。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# 各算法理论时间复杂度（来自原论文）
THEORETICAL = {
    'LOF':      'O(m^2 d)',
    'KNN':      'O(m^2 d)',
    'IForest':  'O(t m log m)',
    'HBOS':     'O(m d)',
    'ECOD':     'O(m d)',
    'COPOD':    'O(m d)',
    'BLDOD':    'O(m^2 d)',
    'DeepSAD':  'O(E b L)',          # E epoch, b batch, L 层
    'DevNet':   'O(E b L)',
    'PReNet':   'O(E b^2 L)',        # pairwise
    'RoSAS':    'O(E b L)',
    'AnoOnly':  'O(E b^2 L)',
    'NNG-Mix':  'O(m_a k d + E b L)',  # KDTree 增强 + DeepSAD
    # DFBC 系列：距离矩阵 O(m^2 d) + 边界冲突度 O(m n_a d)
    'DFBC-base':       'O(m^2 d)',
    'DFBC-threshold':  'O(m^2 d)',
    'DFBC-conflict':   'O(m^2 d + m n_a d)',
    'DFBC-boundary':   'O(m^2 d + m n_a d)',
    'DFBC-full':       'O(m^2 d + m n_a d)',
    'DFBC-score-plus': 'O(m^2 d + m n_a d)',
}


def table_complexity(df_ok: pd.DataFrame, out: Path) -> pd.DataFrame:
    """理论复杂度 + 实测平均/中位 runtime。"""
    rt = df_ok.groupby('algorithm')['time_total_sec'].agg(
        runtime_mean='mean', runtime_median='median', runtime_max='max',
    ).round(4)
    rt['theoretical'] = rt.index.map(THEORETICAL).fillna('—')
    rt = rt[['theoretical', 'runtime_mean', 'runtime_median', 'runtime_max']]
    rt = rt.sort_values('runtime_mean')
    rt.to_csv(out, encoding='utf-8-sig')
    return rt
