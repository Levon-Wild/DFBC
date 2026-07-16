"""一键生成全部论文图（PNG）→ analysis_out/figures/。

用法
----
  python -m dfbc.plotting.make_figures
  python -m dfbc.plotting.make_figures --n-a 30
  python -m dfbc.plotting.make_figures --sensitivity-dir analysis_out
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dfbc.analysis import stats
from dfbc.analysis.common import load_summary, ok_rows, filter_n_a
from dfbc.plotting import cd_diagram, figures, hyperparam


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--summary', type=Path, default=Path('results/summary.csv'))
    p.add_argument('--output-dir', type=Path, default=Path('analysis_out'))
    p.add_argument('--n-a', type=int, default=30,
                   help='heatmap / mean±std 图用哪档 n_a（默认 30）')
    p.add_argument('--sensitivity-dir', type=Path, default=None,
                   help='sensitivity_*.csv 所在目录，默认 = output-dir')
    args = p.parse_args()

    fig_dir = args.output_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary(args.summary)
    df_all = ok_rows(df)                          # 跨所有 n_a（排行/boxplot 用）
    df_na = filter_n_a(df_all, args.n_a)          # 固定 n_a（heatmap 用）
    print(f'读入 {len(df)} 条，status=ok {len(df_all)} 条')

    # 1. CD diagram（核心，跨所有 n_a）
    print('CD diagram（Nemenyi）...')
    cd_data = stats.generate_all(df_all, args.output_dir / 'tables')
    cd_diagram.plot_from_cd_data(cd_data, fig_dir)

    # 2. boxplots
    print('boxplots（AUCROC / F1 / runtime）...')
    figures.boxplot_metric(df_all, 'aucroc', fig_dir / 'box_aucroc.png',
                           ylabel='AUC-ROC')
    figures.boxplot_metric(df_all, 'f1', fig_dir / 'box_f1.png',
                           ylabel='F1-score')
    figures.boxplot_metric(df_all, 'time_total_sec',
                           fig_dir / 'box_runtime.png',
                           ylabel='Runtime (s, log)', logy=True)

    # 3. heatmap（固定 n_a）
    print(f'heatmap（n_a={args.n_a}）...')
    figures.heatmap_aucroc(df_na, fig_dir / 'heatmap_aucroc.png', n_a=args.n_a)

    # 4. n_a 灵敏度曲线
    print('n_a 灵敏度曲线 ...')
    figures.na_sensitivity(df_all, fig_dir / 'na_sensitivity.pdf')

    # 5. 检测 bar
    print('检测计数 bar（BLDOD Fig 7）...')
    figures.detection_bars(df_all, fig_dir / 'detection_bars.png')

    # 6. 排行 bar
    print('排行 bar ...')
    figures.ranking_bar(df_all, fig_dir / 'ranking_bar.png')

    # 7. 超参敏感性曲线（依赖 sensitivity csv）
    print('超参敏感性曲线（BLDOD Fig 10）...')
    sens_dir = args.sensitivity_dir or args.output_dir
    hyperparam.plot_all(sens_dir, fig_dir)
    hyperparam.plot_sensitivity_combined(
        sens_dir, fig_dir / 'sensitivity_combined.pdf')

    print(f'\n所有图写到 {fig_dir.resolve()}/')
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
