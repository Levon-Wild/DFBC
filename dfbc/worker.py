"""
单任务 worker。

被 scheduler 拉起为独立子进程。一个任务 = (dataset, algorithm, n_a, seed)。
n_a 是 proposal Section 6.3 的核心实验变量：训练时**只暴露 n_a 个异常标签**
给半监督算法，其余异常的标签被 mask 掉伪装成正常。

用法（一般由 scheduler 调起，手动调试也行）:

  python -m dfbc.worker <dataset> <algorithm> <n_a> <seed> <output_dir>

行为:
  - 已存在 status=ok 的结果 JSON 则跳过（断点续跑）
  - 任何异常都会写一份 status=error 的 JSON，便于聚合时统计
  - 写 atomic：先写 .tmp 再 rename
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from dfbc.data import load_dataset
from dfbc.methods import ALGORITHMS
from dfbc.metrics import compute_all


def _result_path(out_dir: Path, dataset: str, algorithm: str,
                 n_a: int, seed: int) -> Path:
    return out_dir / f'{dataset}__{algorithm}__na{n_a}__seed{seed}.json'


def _save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _split_labeled(y: np.ndarray, n_a: int, seed: int):
    """按导师论文 §3.3.3 协议划分：随机抽 n_a 个真实异常作"已标注集"，
    其余全部样本（所有正常 + 剩余异常）作"未标注集"（= 测试集）。

    至少给测试集留 1 个异常（否则 AUC 无法计算）。

    Returns:
        labeled_mask: bool 数组，True = 被标注的异常
        test_mask:    bool 数组，True = 未标注（测试）
    """
    rng = np.random.RandomState(seed)
    anomaly_idx = np.where(y == 1)[0]
    n_lab = min(max(n_a, 0), len(anomaly_idx) - 1)   # 留 ≥1 个异常给测试
    labeled_mask = np.zeros(len(y), dtype=bool)
    if n_lab > 0:
        chosen = rng.choice(anomaly_idx, size=n_lab, replace=False)
        labeled_mask[chosen] = True
    return labeled_mask, ~labeled_mask


def run_one(dataset: str, algorithm: str, n_a: int, seed: int) -> dict:
    """按导师论文 §3.3.3 的公平 transductive 协议运行单个实验。

    协议（无监督 vs 半监督公平对比）：
      1. 随机抽 n_a 个真实异常作"已标注集"，其余作"未标注集"（= 测试集）。
      2. 无监督方法：用 HP 网格逐个在全数据上 fit，用"已标注异常 vs 未标注
         （视为正常）"的验证 AUC 选最优超参；再在未标注集上输出测试分数。
      3. 半监督方法：把 n_a 个标注异常当监督信号（label=1，其余=0）在全数据
         上 fit，再在未标注集上输出测试分数。DFBC/半监督用固定默认超参
         （与导师论文 COD 固定 N_=100 一致）。
      4. 测试集 = 未标注集，用其真实标签评估 AUC-ROC/PR 等。
    """
    spec = ALGORITHMS[algorithm]
    t0 = time.time()

    X, y, info = load_dataset(dataset)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    labeled_mask, test_mask = _split_labeled(y, n_a, seed)
    n_labeled = int(labeled_mask.sum())
    X_test, y_test = X[test_mask], y[test_mask]

    selected_hp: dict = {}

    if spec.kind == 'unsupervised':
        # —— A：无监督用标注异常作验证集，在 HP 网格里选最优 ——
        # 验证标签：已标注异常=1，其余（含未标注的真异常，按协议"视为正常"）=0
        y_val = labeled_mask.astype(int)
        grid = spec.hp_grid if spec.hp_grid else [{}]
        best_val = -np.inf
        best_test_scores = None
        for hp in grid:
            model = spec.build(seed, **hp)
            model.fit(X, None)                       # transductive：全数据 fit
            s_all = np.asarray(model.predict_score(X), dtype=np.float64)
            if not np.isfinite(s_all).all():
                continue                              # 该 HP 退化，跳过
            # 只有当验证集里确实有标注异常时才用验证 AUC 选参
            if n_labeled >= 1 and len(np.unique(y_val)) == 2:
                val_auc = roc_auc_score(y_val, s_all)
            else:
                val_auc = 0.0                          # 无标签可用，退化为任选
            if val_auc > best_val:
                best_val = val_auc
                best_test_scores = s_all[test_mask]
                selected_hp = hp
        if best_test_scores is None:
            raise ValueError(f'所有 HP 都产生 NaN（{algorithm} on {dataset}）')
        scores = best_test_scores
        t1 = time.time()

    else:
        # —— 半监督：标注异常=1，其余=0，全数据 fit ——
        # DFBC 变体内部用验证集自动选超参；其它半监督 baseline 用固定默认。
        y_semi = labeled_mask.astype(int)
        model = spec.build(seed)
        model.fit(X, y_semi)
        t1 = time.time()
        scores = np.asarray(model.predict_score(X_test), dtype=np.float64)
        # 记录 DFBC 选中的最优超参（其它 baseline 没有此方法）
        if hasattr(model, 'get_selected_hp'):
            selected_hp = model.get_selected_hp()

    t2 = time.time()

    n_bad = int((~np.isfinite(scores)).sum())
    if n_bad > 0:
        raise ValueError(
            f'predict_score 返回 {n_bad}/{len(scores)} 个 NaN/inf '
            f'（{algorithm} on {dataset}）'
        )

    metrics = compute_all(y_test, scores)

    return {
        'dataset': dataset,
        'algorithm': algorithm,
        'kind': spec.kind,
        'device': spec.device,
        'n_a': n_a,
        'n_labeled_anomaly': n_labeled,            # 实际标注数（小数据集可能 < n_a）
        'n_anomaly_total': int(y.sum()),
        'selected_hp': selected_hp,                # 无监督选出的最优超参（半监督为空）
        'seed': seed,
        'n_samples_total': int(X.shape[0]),
        'n_samples_test':  int(X_test.shape[0]),   # 未标注集大小
        'n_anomaly_test':  int(y_test.sum()),      # 测试集里的异常数
        'n_features':      int(X.shape[1]),
        **{k: round(v, 6) if isinstance(v, float) and not np.isnan(v) else v
           for k, v in metrics.items()},
        'time_fit_sec':   round(t1 - t0, 3),
        'time_pred_sec':  round(t2 - t1, 3),
        'time_total_sec': round(t2 - t0, 3),
        'status': 'ok',
    }


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        print(f'用法: {argv[0]} <dataset> <algorithm> <n_a> <seed> <output_dir>',
              file=sys.stderr)
        return 2

    _, dataset, algorithm, n_a_str, seed_str, out_dir_str = argv
    n_a = int(n_a_str)
    seed = int(seed_str)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    rp = _result_path(out_dir, dataset, algorithm, n_a, seed)
    # 注意：跳过逻辑现在交给 scheduler 判定（只跳 status=ok）；worker
    # 自己仍做最轻量的"完全相同 ok 文件存在则跳"以防重复
    if rp.exists():
        try:
            with open(rp) as f:
                if json.load(f).get('status') == 'ok':
                    print(f'[skip] {rp.name}')
                    return 0
        except Exception:
            pass

    try:
        result = run_one(dataset, algorithm, n_a, seed)
        _save(rp, result)
        print(f'[ok] {dataset}/{algorithm}/n_a{n_a}/seed{seed} '
              f'aucroc={result["aucroc"]:.4f} '
              f'f1={result["f1"]:.4f} '
              f't={result["time_total_sec"]:.1f}s')
        return 0
    except Exception as exc:
        payload = {
            'dataset': dataset, 'algorithm': algorithm,
            'n_a': n_a, 'seed': seed,
            'status': 'error',
            'error_type': type(exc).__name__,
            'error_msg': str(exc),
            'traceback': traceback.format_exc(),
        }
        _save(rp, payload)
        print(f'[err] {dataset}/{algorithm}/n_a{n_a}/seed{seed}: {exc}',
              file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
