"""DFBC 绘图包：把 results/summary.csv + sensitivity csv 画成论文图（PNG）。

子模块
------
  style       配色 / 算法分组 / matplotlib 全局设置
  cd_diagram  临界差异图（ADBench Fig 4a 核心图）
  figures     boxplot / heatmap / n_a 灵敏度 / 检测 bar
  hyperparam  超参敏感性曲线（BLDOD Fig 6/10）
  make_figures  一键生成全部图 → analysis_out/figures/

用法
----
  python -m dfbc.plotting.make_figures
"""
