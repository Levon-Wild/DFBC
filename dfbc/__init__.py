"""DFBC research framework.

实验代码用于 proposal『DFBC: Distribution-Free Boundary Calibration
for Semi-supervised Local Outlier Detection』。

模块组织:
  data/       数据集加载（ADBench 子集，未来扩展 ODDS/OpenML）
  methods/    算法注册表 + 各算法 wrapper
  metrics.py  5 个评估指标（AUCROC / AUCPR / F1 / BalAcc / Precision@k）
  worker.py   单任务 runner（支持 --n-labeled-anomalies）
  scheduler.py CPU/GPU 并发调度（从旧 adbench_experiments 迁移并简化）
  aggregate.py 结果聚合
  run.py      主入口 CLI
"""
