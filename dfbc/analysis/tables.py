"""Table 数据生成（CSV）。对应论文 Table 1-5。

  table_datasets    Table 1：数据集统计
  table_algorithms  Table 2：算法 + 类型
  table_mean_std    Table 3-4：每算法×每数据集 均值±std（每个指标一组）
  table_ranking     算法跨数据集平均排名（ADBench Fig 4a 的数值部分）
  table_ablation    Table 5：DFBC 变体消融（base→…→score-plus 逐组件贡献）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfbc.analysis.common import (
    ALGO_GROUPS, ALL_METRICS, RANKING_METRICS, algo_group, ok_rows, present_algos,
)


def table_datasets(df_ok: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Table 1：每个数据集的样本数 / 特征数 / 异常数 / 异常率。"""
    # print("现有列名：", df_ok.columns.tolist()) 
    # 如果缺失训练集统计列，则通过总量-测试集计算
    if 'n_samples_train' not in df_ok.columns:
        df_ok['n_samples_train'] = df_ok['n_samples_total'] - df_ok['n_samples_test']
    if 'n_anomaly_train_total' not in df_ok.columns:
        df_ok['n_anomaly_train_total'] = df_ok['n_anomaly_total'] - df_ok['n_anomaly_test']

    g = df_ok.groupby('dataset').agg(
        n_train=('n_samples_train', 'first'),
        n_test=('n_samples_test', 'first'),
        n_features=('n_features', 'first'),
        n_anomaly_train=('n_anomaly_train_total', 'first'),
    )
    g['n_samples'] = g['n_train'] + g['n_test']
    g['anomaly_ratio_%'] = (g['n_anomaly_train'] /
                            g['n_train'] * 100).round(2)
    out_df = g[['n_samples', 'n_features',
                'n_anomaly_train', 'anomaly_ratio_%']].astype(
        {'n_samples': int, 'n_features': int, 'n_anomaly_train': int})
    out_df.to_csv(out, encoding='utf-8-sig')
    return out_df


def table_algorithms(df_ok: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Table 2：算法清单 + 类别 + 设备 + 分组。"""
    rows = []
    for a in present_algos(df_ok):
        sub = df_ok[df_ok['algorithm'] == a].iloc[0]
        rows.append({
            'algorithm': a,
            'kind': sub.get('kind'),
            'device': sub.get('device'),
            'group': algo_group(a),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out, index=False, encoding='utf-8-sig')
    return out_df


def table_mean_std(df_ok: pd.DataFrame, metric: str, out_dir: Path,
                   suffix: str = '') -> None:
    """Table 3-5：某指标的 均值 / std / '均值±std' 三种宽表。

    行=数据集，列=算法。聚合维度 = 跨 seed（df_ok 已按需过滤 n_a）。
    """
    long = (df_ok.groupby(['dataset', 'algorithm'])[metric]
            .agg(mean='mean', std='std', n='count').reset_index())
    long['std'] = long['std'].fillna(0.0)

    algos = [a for a in present_algos(df_ok)
             if a in set(long['algorithm'])]

    mean_w = long.pivot(index='dataset', columns='algorithm',
                        values='mean').reindex(columns=algos).round(4)
    std_w = long.pivot(index='dataset', columns='algorithm',
                       values='std').reindex(columns=algos).round(4)

    # 末行：跨数据集平均 ± 数据集间标准差（导师意见 §9：逐数据集展示后再给平均行）。
    # std 取各数据集 mean 的标准差，反映方法在不同数据集间的稳定性。
    avg_mean = mean_w.mean(axis=0).round(4)
    across_std = mean_w.std(axis=0).round(4)
    mean_w.loc['数据集平均'] = avg_mean
    std_w.loc['数据集平均'] = across_std

    pretty = mean_w.copy().astype(object)
    for ds in pretty.index:
        for a in pretty.columns:
            m, s = mean_w.loc[ds, a], std_w.loc[ds, a]
            pretty.loc[ds, a] = (f'{m:.3f}±{s:.3f}'
                                 if pd.notna(m) else '')

    mean_w.to_csv(out_dir / f'mean_{metric}{suffix}.csv', encoding='utf-8-sig')
    std_w.to_csv(out_dir / f'std_{metric}{suffix}.csv', encoding='utf-8-sig')
    pretty.to_csv(out_dir / f'meanstd_{metric}{suffix}.csv',
                  encoding='utf-8-sig')


def table_ranking(df_ok: pd.DataFrame, out: Path) -> pd.DataFrame:
    """算法跨数据集的总排行 + 平均排名。

    平均排名 = 每个 (dataset, n_a, seed) 内按 AUCROC 排名，再跨所有组合平均。
    （ADBench Fig 4a 的数值部分）
    """
    # 每个 (dataset, n_a, seed) 内的 AUCROC 排名（1=最好）
    df = df_ok.dropna(subset=['aucroc']).copy()
    df['rank'] = (df.groupby(['dataset', 'n_a', 'seed'])['aucroc']
                  .rank(ascending=False, method='average'))

    agg = {}
    for m in RANKING_METRICS + ['time_total_sec']:
        if m in df.columns:
            agg[f'{m}_mean'] = (m, 'mean')
            agg[f'{m}_std'] = (m, 'std')
    rank_df = df.groupby('algorithm').agg(
        avg_rank=('rank', 'mean'),
        **agg,
    ).round(4)
    rank_df = rank_df.sort_values('avg_rank')   # 排名越低越好
    rank_df.to_csv(out, encoding='utf-8-sig')
    return rank_df


def table_ablation(df_ok: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Table 5：DFBC 变体消融表（对应 proposal §5.7 / 初稿 X.3.5.2）。

    行=DFBC 各变体，按消融逻辑顺序（base → threshold → conflict → boundary →
    full → score-plus），便于读出"逐组件贡献"的递进；列=各指标的 mean±std
    （跨 dataset / n_a / seed 聚合）。末附 avg_rank（在**全体算法**中按 AUCROC
    的平均排名，口径与 table_ranking 一致，便于定位变体在整体中的位置）。
    """
    # 在全体算法内算 AUCROC 平均排名，再筛出 DFBC 变体（保证 rank 口径一致）
    df = df_ok.dropna(subset=['aucroc']).copy()
    df['rank'] = (df.groupby(['dataset', 'n_a', 'seed'])['aucroc']
                  .rank(ascending=False, method='average'))

    present = set(df['algorithm'])
    variants = [a for a in ALGO_GROUPS['dfbc'] if a in present]   # 逻辑顺序

    rows = []
    for v in variants:
        sub = df[df['algorithm'] == v]
        row: dict = {'variant': v, 'avg_rank': round(float(sub['rank'].mean()), 3)}
        for m in RANKING_METRICS:
            if m in sub.columns:
                row[m] = f'{sub[m].mean():.3f}±{sub[m].std():.3f}'
        rows.append(row)

    out_df = pd.DataFrame(rows).set_index('variant')
    out_df.to_csv(out, encoding='utf-8-sig')
    return out_df


def generate_all(df_ok: pd.DataFrame, out_dir: Path,
                 metrics: list[str] | None = None) -> None:
    """生成全部 table。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics or ALL_METRICS

    table_datasets(df_ok, out_dir / 'table1_datasets.csv')
    table_algorithms(df_ok, out_dir / 'table2_algorithms.csv')
    for m in metrics:
        if m in df_ok.columns:
            table_mean_std(df_ok, m, out_dir)
    table_ranking(df_ok, out_dir / 'table_ranking.csv')
    table_ablation(df_ok, out_dir / 'table_ablation.csv')
