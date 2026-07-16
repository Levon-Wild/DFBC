"""
把 results/*.json 聚合成 summary.csv。

新增字段 vs 旧 ADBench 版本:
  - n_a: 半监督标签数
  - f1, balanced_accuracy, precision_at_k: 新增的 3 个指标
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def aggregate(output_dir: Path, summary_csv: Path) -> int:
    rows = []
    for p in sorted(output_dir.glob('*.json')):
        if p.name == summary_csv.name:
            continue
        try:
            rows.append(json.loads(p.read_text()))
        except (json.JSONDecodeError, OSError) as e:
            print(f'[warn] 跳过损坏文件 {p}: {e}', file=sys.stderr)
    if not rows:
        print('[warn] results/ 里没有有效 JSON', file=sys.stderr)
        return 0

    df = pd.DataFrame(rows)

    # 多种子均值（按 dataset × algorithm × n_a）
    metric_cols = [c for c in ('aucroc', 'aucpr', 'f1',
                                'balanced_accuracy', 'precision_at_k')
                   if c in df.columns]
    if metric_cols:
        ok = df[df['status'] == 'ok']
        for m in metric_cols:
            mean = (ok.groupby(['dataset', 'algorithm', 'n_a'])[m]
                      .mean().round(6).rename(f'mean_{m}').reset_index())
            df = df.merge(mean, on=['dataset', 'algorithm', 'n_a'], how='left')

    # 字段顺序
    preferred = [
        'dataset', 'algorithm', 'kind', 'device', 'n_a', 'seed', 'status',
        'aucroc', 'aucpr', 'f1', 'balanced_accuracy', 'precision_at_k',
        'mean_aucroc', 'mean_aucpr', 'mean_f1',
        'mean_balanced_accuracy', 'mean_precision_at_k',
        'time_fit_sec', 'time_pred_sec', 'time_total_sec',
        'n_samples_train', 'n_samples_test', 'n_features',
        'n_anomaly_seen', 'n_anomaly_train_total',
        'error_type', 'error_msg',
    ]
    cols = [c for c in preferred if c in df.columns]
    cols += [c for c in df.columns if c not in cols and c != 'traceback']
    df = df[cols].sort_values(['dataset', 'algorithm', 'n_a', 'seed'])

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv, index=False, encoding='utf-8-sig')

    ok_n = (df['status'] == 'ok').sum() if 'status' in df else len(df)
    err_n = (df['status'] != 'ok').sum() if 'status' in df else 0
    print(f'[ok] 聚合 {len(df)} 条 → {summary_csv}  '
          f'（成功 {ok_n} / 失败 {err_n}）')

    # 简易排行：跨数据集 × 所有 n_a 的 AUCROC 均值
    if 'mean_aucroc' in df.columns:
        ok = df[df['status'] == 'ok'].drop_duplicates(['dataset', 'algorithm', 'n_a'])
        rank = (ok.groupby('algorithm')['mean_aucroc']
                  .mean().round(4)
                  .sort_values(ascending=False))
        print('\n[算法跨数据集 × 跨 n_a 平均 AUCROC]')
        print(rank.to_string())

    return len(df)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    p.add_argument('--summary', type=Path, default=None)
    args = p.parse_args()
    summary = args.summary or (args.output_dir / 'summary.csv')
    aggregate(args.output_dir, summary)
    return 0


if __name__ == '__main__':
    sys.exit(main())
