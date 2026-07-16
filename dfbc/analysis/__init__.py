"""DFBC 结果分析包：把 results/summary.csv 整理成论文用的 table 数据（CSV）。

子模块
------
  common     加载 summary、过滤、算法分组等公用工具
  tables     数据集表 / 算法表 / 均值±std 表 / 算法排名
  stats      Friedman / Kruskal-Wallis / Nemenyi 检验
  complexity 各算法时间复杂度表
  make_tables  一键生成全部表 → analysis_out/tables/

用法
----
  python -m dfbc.analysis.make_tables
"""
