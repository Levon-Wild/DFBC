"""一键生成全部 table 数据（CSV）→ analysis_out/tables/。

用法
----
  python -m dfbc.analysis.make_tables
  python -m dfbc.analysis.make_tables --n-a 30        # 固定 n_a=30 那档
  python -m dfbc.analysis.make_tables --summary results/summary.csv \
                                       --output-dir analysis_out
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dfbc.analysis import tables, stats, complexity
from dfbc.analysis.common import load_summary, ok_rows, filter_n_a


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--summary', type=Path, default=Path('results/summary.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('analysis_out'))
    p.add_argument('--n-a', type=int, default=None,
                   help='固定半监督的某档 n_a（不指定则跨所有 n_a 平均）')
    args = p.parse_args()

    df = load_summary(args.summary)
    df_ok = filter_n_a(ok_rows(df), args.n_a)
    print(f'读入 {len(df)} 条，status=ok 且过滤后 {len(df_ok)} 条')

    tbl_dir = args.output_dir / 'tables'
    tbl_dir.mkdir(parents=True, exist_ok=True)

    print('生成 Table 1-5 + ranking ...')
    tables.generate_all(df_ok, tbl_dir)

    print('生成统计检验表（Friedman / Kruskal / Nemenyi）...')
    stats.generate_all(df_ok, tbl_dir)

    print('生成时间复杂度表 ...')
    complexity.table_complexity(df_ok, tbl_dir / 'table_complexity.csv')

    # 终端打印 ranking 速览
    import pandas as pd
    rank = pd.read_csv(tbl_dir / 'table_ranking.csv', index_col=0)
    print('\n=== 算法排行（按平均排名，越低越好）===')
    show_cols = [c for c in ['avg_rank', 'aucroc_mean', 'aucpr_mean',
                             'f1_mean'] if c in rank.columns]
    print(rank[show_cols].to_string())

    print(f'\n所有表写到 {tbl_dir.resolve()}/')
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
