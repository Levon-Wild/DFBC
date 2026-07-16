# DFBC 结果分析 + 绘图

两个包，分工明确：
- `dfbc/analysis/` —— 把 `results/summary.csv` 整理成论文 **table 数据（CSV）**
- `dfbc/plotting/` —— 把 `results/summary.csv` + sensitivity csv 画成论文 **图（PNG）**

实验运行器（要跑模型的）仍在 `dfbc/scripts/`：`sensitivity.py`、`sigma_ablation.py`。

## 一键出全部论文素材

```bash
cd /path/to/dfbc
conda activate adbench

# 0)（可选）先跑超参敏感性，产生 sensitivity_*.csv（给 Fig 10 用）
python -m dfbc.scripts.sensitivity --hyperparam all --output-dir analysis_out

# 1) 全部 table 数据 → analysis_out/tables/
python -m dfbc.analysis.make_tables --n-a 30

# 2) 全部图 → analysis_out/figures/
python -m dfbc.plotting.make_figures --n-a 30
```

## 输出对照（论文 Table/Fig ↔ 文件 ↔ 出处）

### Tables（`analysis_out/tables/`）

| 论文 | 文件 | 出处 |
| --- | --- | --- |
| Table 1 数据集 | `table1_datasets.csv` | ADBench / BLDOD Table 1 |
| Table 2 算法 | `table2_algorithms.csv` | ADBench / BLDOD Table 2 |
| Table 3 AUCROC 均值±std | `meanstd_aucroc.csv`（+ `mean_*`/`std_*`）| ADBench 主指标 |
| Table 4 AUCPR 均值±std | `meanstd_aucpr.csv` | ADBench 主指标 |
| Table 5 F1 均值±std | `meanstd_f1.csv` | BLDOD F-measure |
| 其它指标 | `meanstd_{balanced_accuracy,precision_at_k,detection_rate_top_n,top_2n}.csv` | BLDOD |
| 算法排名 | `table_ranking.csv`（avg_rank + 各指标均值/std）| ADBench Fig 4a 数值 |
| 统计检验 | `friedman_kruskal.csv` + `nemenyi_*.csv` | BLDOD Table 4 |
| 时间复杂度 | `table_complexity.csv` | BLDOD Table 3 |

### Figures（`analysis_out/figures/`）

| 论文 | 文件 | 出处 |
| --- | --- | --- |
| CD diagram（每指标 1 张）| `cd_diagram_*.png` | **ADBench Fig 4a 核心图** |
| AUCROC boxplot | `box_aucroc.png` | ADBench Fig 4c |
| F1 boxplot | `box_f1.png` | BLDOD Fig 9 |
| runtime boxplot | `box_runtime.png` | ADBench Fig 4d |
| n_a 灵敏度曲线 | `na_sensitivity.png` | ADBench Fig 4b（RQ3）|
| AUCROC heatmap | `heatmap_aucroc.png` | — |
| 前 n/2n 检测 bar | `detection_bars.png` | BLDOD Fig 7 |
| 排行 bar | `ranking_bar.png` | — |
| 超参敏感性曲线 | `sensitivity_*.png` | BLDOD Fig 6/10 |

## 聚合维度说明

- `--n-a 30`：半监督算法固定用 n_a=30 那档（论文主表推荐，公平对比）；
  无监督算法的 n_a=0 始终保留。
- 不加 `--n-a`：跨所有 n_a 平均（半监督的标签量被平均掉）。
- CD diagram / 统计检验：按 (dataset, seed) 聚合，半监督的多档 n_a 取均值，
  保证每个算法在每个 (数据集,种子) 都有值。

## 自定义

```bash
# 只出 aucroc 的表
python -m dfbc.analysis.make_tables --metrics aucroc

# 换数据源 / 输出目录
python -m dfbc.analysis.make_tables --summary results/summary.csv --output-dir myout
```
