"""
5 个评估指标，按 proposal Section 6.4 要求：

  - ROC-AUC      ranking 质量
  - PR-AUC       ranking 质量（异常率不平衡更敏感）
  - F1-score     thresholded 检测；阈值用真实异常率（top-k 模式）
  - Balanced Accuracy  TPR + TNR 均值，对类别不平衡稳健
  - Precision@k  Top-k 精度，k 默认为测试集真实异常数

所有指标都在测试集上计算。
F1/BalAcc 不依赖 threshold-from-labels 策略（proposal 4.8 只用于 final
prediction，但作为指标我们用 top-k 推 0/1 让对比公平）。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Top-k 精度：取分数最高的 k 个样本，计算其中真实异常的比例。"""
    if k <= 0 or k > len(scores):
        return float('nan')
    idx = np.argsort(scores)[::-1][:k]
    return float(y_true[idx].sum() / k)


def compute_all(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """计算 5 个指标。

    threshold-based 指标（F1, BalAcc）的阈值策略：
        取分数最高的 K 个样本预测为异常，其中 K = 测试集真实异常数。
    这是 "top-k" 阈值，公平地对比所有算法。
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    n_anomaly = int(y_true.sum())

    out = {}

    # 1. ROC-AUC
    try:
        out['aucroc'] = float(roc_auc_score(y_true, scores))
    except ValueError:
        out['aucroc'] = float('nan')

    # 2. PR-AUC
    try:
        out['aucpr'] = float(average_precision_score(y_true, scores))
    except ValueError:
        out['aucpr'] = float('nan')

    # threshold-based: top-K 法
    if n_anomaly > 0 and n_anomaly < len(scores):
        thr = np.partition(scores, -n_anomaly)[-n_anomaly]
        y_pred = (scores >= thr).astype(int)

        # 3. F1（按异常类，pos_label=1）
        out['f1'] = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        # 4. Balanced Accuracy
        out['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
    else:
        out['f1'] = float('nan')
        out['balanced_accuracy'] = float('nan')

    # 5. Precision@K（K = 真实异常数；如果异常太少会非常严格）
    out['precision_at_k'] = precision_at_k(y_true, scores, n_anomaly)

    # 6-9. BLDOD 风格的"前 n / 前 2n 点"检测计数 + 比例
    #     n = 测试集真实异常数；前 n 点 = score 最高的 n 个样本
    #     这是 BLDOD 论文 §4 的 4 个核心评价指标（论文 Fig. 7 用到）
    n_test = len(y_true)
    if n_anomaly > 0:
        # 前 n 点
        top_n_idx = np.argsort(scores)[::-1][:n_anomaly]
        det_n = int(y_true[top_n_idx].sum())
        out['detection_in_top_n'] = det_n
        out['detection_rate_top_n'] = det_n / n_anomaly

        # 前 2n 点
        top_2n = min(2 * n_anomaly, n_test)
        top_2n_idx = np.argsort(scores)[::-1][:top_2n]
        det_2n = int(y_true[top_2n_idx].sum())
        out['detection_in_top_2n'] = det_2n
        out['detection_rate_top_2n'] = det_2n / n_anomaly
    else:
        out['detection_in_top_n'] = 0
        out['detection_rate_top_n'] = float('nan')
        out['detection_in_top_2n'] = 0
        out['detection_rate_top_2n'] = float('nan')

    return out
