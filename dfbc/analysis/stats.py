"""统计显著性检验：Friedman / Kruskal-Wallis / Nemenyi / Wilcoxon。

对应导师论文 §3.3.4（Paired Wilcoxon Signed-Rank Test）+ BLDOD Table 4
（Friedman + Kruskal-Wallis）+ ADBench（CD diagram）的报告维度。

Nemenyi 的平均排名 + critical difference 也供 plotting/cd_diagram.py 画图用。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import (
    friedmanchisquare, kruskal, studentized_range, wilcoxon,
)

from dfbc.analysis.common import RANKING_METRICS, present_algos


def _score_matrix(df_ok: pd.DataFrame, metric: str) -> pd.DataFrame:
    """构造 (dataset × seed) × algorithm 矩阵。

    用 (dataset, seed) 而非 (dataset, n_a, seed) 做索引：无监督算法只有
    n_a=0，半监督有多档 n_a；按 (dataset, seed) 聚合时 aggfunc='mean' 会把
    半监督的多档 n_a 平均成一个值，无监督本来就一个值。这样每个算法在每个
    (dataset, seed) 都有值，dropna 不会把行删光。
    """
    pivot = df_ok.pivot_table(
        index=['dataset', 'seed'], columns='algorithm',
        values=metric, aggfunc='mean',
    )
    return pivot.dropna(axis=0, how='any')


def friedman_kruskal(mat: pd.DataFrame) -> dict:
    """对矩阵的各 algorithm 列做 Friedman（配对）+ Kruskal（独立）检验。"""
    out = {'n_samples': mat.shape[0], 'n_algos': mat.shape[1]}
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        out.update(friedman_stat=np.nan, friedman_p=np.nan,
                   kruskal_stat=np.nan, kruskal_p=np.nan)
        return out
    samples = [mat[c].values for c in mat.columns]
    fs, fp = friedmanchisquare(*samples)
    ks, kp = kruskal(*samples)
    out.update(friedman_stat=float(fs), friedman_p=float(fp),
               kruskal_stat=float(ks), kruskal_p=float(kp))
    return out


def nemenyi(mat: pd.DataFrame) -> tuple[pd.Series, float, pd.DataFrame]:
    """Nemenyi 后验：返回 (平均排名, critical_difference, 两两 p 值矩阵)。

    平均排名 + CD 供 CD diagram 用。
    """
    n_samples, k = mat.shape
    # 每行内排名（1=最好；metric 越大越好 → ascending=False）
    ranks = mat.rank(axis=1, method='average', ascending=False)
    mean_ranks = ranks.mean(axis=0)

    # critical difference (CD) at α=0.05: q_α * sqrt(k(k+1)/(6N))
    # q_α = studentized range / sqrt(2)
    q_alpha = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_samples)))

    # 两两 p 值
    se = np.sqrt(k * (k + 1) / (6.0 * n_samples))
    p_mat = pd.DataFrame(np.eye(k), index=mat.columns, columns=mat.columns)
    mr = mean_ranks.values
    for i in range(k):
        for j in range(i + 1, k):
            q = abs(mr[i] - mr[j]) / se
            p = 1.0 - studentized_range.cdf(q, k, np.inf)
            p_mat.iloc[i, j] = p_mat.iloc[j, i] = float(p)

    return mean_ranks, cd, p_mat


def wilcoxon_vs_reference(df_ok: pd.DataFrame, metric: str,
                          reference: str = 'DFBC-full',
                          alternative: str = 'greater') -> pd.DataFrame:
    """配对 Wilcoxon 符号秩检验（导师论文 §3.3.4）：reference 方法 vs 其它每个方法。

    对每个 (dataset, seed) 上 reference 与 baseline 的成对分数差做检验。
    alternative='greater' = 单边，检验 "reference 是否显著优于 baseline"
    （对应导师论文 H1：差异中位数 > 0）。

    Returns:
        DataFrame：每行一个 baseline，列含 p_value、reference 胜的数据集数等。
    """
    mat = _score_matrix(df_ok, metric)          # (dataset×seed) × algorithm
    if reference not in mat.columns:
        return pd.DataFrame()

    ref = mat[reference].values
    rows = []
    for algo in mat.columns:
        if algo == reference:
            continue
        other = mat[algo].values
        diff = ref - other
        n_better = int((diff > 0).sum())
        n_worse = int((diff < 0).sum())
        # 全相等时 wilcoxon 会报错
        if np.allclose(diff, 0):
            p = float('nan'); stat = float('nan')
        else:
            try:
                stat, p = wilcoxon(ref, other, alternative=alternative,
                                   zero_method='wilcox')
            except ValueError:
                stat, p = float('nan'), float('nan')
        rows.append({
            'baseline': algo,
            f'{reference}_mean': round(float(np.mean(ref)), 4),
            'baseline_mean': round(float(np.mean(other)), 4),
            'mean_diff': round(float(np.mean(diff)), 4),
            'n_ref_better': n_better,
            'n_ref_worse': n_worse,
            'wilcoxon_stat': round(float(stat), 4) if stat == stat else stat,
            'p_value': round(float(p), 6) if p == p else p,
            'significant_0.05': (p < 0.05) if p == p else False,
        })
    out = pd.DataFrame(rows).sort_values('p_value')
    return out


def generate_all(df_ok: pd.DataFrame, out_dir: Path,
                 metrics: list[str] | None = None,
                 wilcoxon_reference: str = 'DFBC-full') -> dict:
    """对每个指标跑检验，写 CSV。返回 {metric: {mean_ranks, cd}} 供画 CD 图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics or RANKING_METRICS

    fk_rows = []
    cd_data = {}
    for metric in metrics:
        if metric not in df_ok.columns:
            continue
        mat = _score_matrix(df_ok, metric)
        if mat.empty or mat.shape[1] < 3:
            continue

        fk = friedman_kruskal(mat)
        fk['metric'] = metric
        fk_rows.append(fk)

        mean_ranks, cd, p_mat = nemenyi(mat)
        p_mat.round(6).to_csv(out_dir / f'nemenyi_{metric}.csv',
                              encoding='utf-8-sig')
        cd_data[metric] = {'mean_ranks': mean_ranks, 'cd': cd,
                           'n_samples': mat.shape[0]}

        # Wilcoxon：reference（默认 DFBC-full）vs 每个 baseline
        if wilcoxon_reference in mat.columns:
            wx = wilcoxon_vs_reference(df_ok, metric, wilcoxon_reference)
            if not wx.empty:
                wx.to_csv(out_dir / f'wilcoxon_{metric}.csv',
                          index=False, encoding='utf-8-sig')

    if fk_rows:
        fk_df = pd.DataFrame(fk_rows)[
            ['metric', 'friedman_stat', 'friedman_p',
             'kruskal_stat', 'kruskal_p', 'n_samples', 'n_algos']
        ].round(6)
        fk_df.to_csv(out_dir / 'friedman_kruskal.csv',
                     index=False, encoding='utf-8-sig')

    return cd_data
