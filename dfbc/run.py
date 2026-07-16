"""
DFBC 实验主入口。

设计：单 CLI，支持过滤维度（kinds / devices / algorithms / datasets / seeds / n_a）
+ 调度参数。CPU/GPU 在一个调度器内并行，跟之前 run_all.py 一样。

用法
----
# 全量（11 算法 × 20 数据集 × 6 档 n_a × 5 seed，无监督不扫 n_a）
python -m dfbc.run --dataset-root "$ADBENCH_DATA"

# 只跑无监督（最快）
python -m dfbc.run --dataset-root "$ADBENCH_DATA" --kinds unsupervised

# 调试：单数据集 + 单算法 + 单 n_a + 单 seed
python -m dfbc.run --dataset-root "$ADBENCH_DATA" \
    --datasets 6_cardio --algorithms IForest --n-a 10 --seeds 0

# 用 legacy env 跑 DevNet
python -m dfbc.run --dataset-root "$ADBENCH_DATA" \
    --legacy-python /path/to/envs/adbench-legacy/bin/python
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from dfbc.data import DATASETS as DATASET_REGISTRY, list_datasets
from dfbc.methods import ALGORITHMS, LEGACY_KERAS_ALGOS, list_algorithms
from dfbc.scheduler import SchedulerConfig, Task, run as run_scheduler


# 默认 n_a 档位，按 proposal Section 6.3（导师论文主表用固定 5；保留扫描做 RQ3）
DEFAULT_N_A = [5, 10, 20, 30, 40, 50]
# 默认重复次数：对齐导师论文 §3.3.3 的 10 次独立重复
DEFAULT_SEEDS = list(range(10))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='DFBC 实验运行器',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 数据 / 算法 / 设置
    p.add_argument('--dataset-root', type=Path, default=None,
                   help='数据集 .npz 所在目录；默认从环境变量 ADBENCH_DATA 读')
    p.add_argument('--datasets', nargs='+', default=None,
                   help=f'只跑这些数据集；默认全部 ({len(list_datasets())} 个)')
    p.add_argument('--algorithms', nargs='+', default=None,
                   help='只跑这些算法；默认全部已注册')
    p.add_argument('--kinds', nargs='+',
                   choices=['unsupervised', 'semi_supervised'],
                   default=['unsupervised', 'semi_supervised'])
    p.add_argument('--devices', nargs='+', choices=['cpu', 'gpu'],
                   default=['cpu', 'gpu'])
    p.add_argument('--n-a', nargs='+', type=int, default=DEFAULT_N_A,
                   help=f'半监督标签数档位（无监督算法忽略此参数）')
    p.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)

    # 输出
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    p.add_argument('--log-dir', type=Path, default=Path('logs'))
    p.add_argument('--log-name', type=str, default='run.log')

    # 调度参数
    p.add_argument('--cpu-workers', type=int, default=16)
    p.add_argument('--cpu-threads-per-task', type=int, default=2)
    p.add_argument('--gpus', nargs='+', type=int, default=[0, 1])
    p.add_argument('--gpu-workers-per-gpu', type=int, default=4)
    p.add_argument('--task-timeout-sec', type=int, default=1800)
    p.add_argument('--cpu-task-memory-limit-gb', type=float, default=6.0)
    p.add_argument('--gpu-task-memory-limit-gb', type=float, default=0.0,
                   help='0=不限；要限制建议 >= 12 给 TF 线程栈留余地')
    p.add_argument('--legacy-python', type=str, default=None,
                   help='老 Keras 算法用的 python 路径（adbench-legacy env）')
    p.add_argument('--legacy-algos', nargs='+', default=None,
                   help=f'默认 {sorted(LEGACY_KERAS_ALGOS)}')

    p.add_argument('--progress', choices=['auto', 'rich', 'log', 'off'],
                   default='auto')
    p.add_argument('--skip-all-existing', action='store_true',
                   help='把已有 JSON 全跳（包括失败的）；默认仅跳 status=ok')
    p.add_argument('--no-aggregate', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def setup_logging(log_dir: Path, log_name: str = 'run.log') -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = '%(asctime)s %(levelname)s %(name)s | %(message)s'
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / log_name, mode='a', encoding='utf-8'),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


def build_tasks(datasets: list[str], algorithms: list[str],
                n_a_list: list[int], seeds: list[int]) -> list[Task]:
    """构建任务列表。无监督算法只用 n_a=0（占位），其它正常 sweep。"""
    tasks: list[Task] = []
    for ds in datasets:
        for algo in algorithms:
            spec = ALGORITHMS[algo]
            # 无监督算法不受 n_a 影响，只跑一档 n_a=0（避免重复算 6 次相同结果）
            algo_n_a = [0] if not spec.needs_n_a else n_a_list
            for n_a in algo_n_a:
                for s in seeds:
                    tasks.append(Task(dataset=ds, algorithm=algo,
                                      n_a=n_a, seed=s, device=spec.device))
    return tasks


def main() -> int:
    args = parse_args()
    setup_logging(args.log_dir, args.log_name)
    log = logging.getLogger('run')

    # 1. 数据集
    if args.datasets:
        unknown = set(args.datasets) - set(DATASET_REGISTRY)
        if unknown:
            log.error('未知数据集（不在 registry 里）: %s', sorted(unknown))
            return 1
        datasets = args.datasets
    else:
        datasets = list_datasets()
    log.info('数据集 %d 个: %s', len(datasets), datasets)

    # 2. 算法
    by_filter = list_algorithms(kinds=args.kinds, devices=args.devices)
    by_filter_names = [s.name for s in by_filter]
    if args.algorithms:
        unknown = set(args.algorithms) - set(ALGORITHMS)
        if unknown:
            log.error('未知算法: %s', sorted(unknown))
            return 1
        algorithms = [a for a in args.algorithms if a in by_filter_names]
    else:
        algorithms = by_filter_names
    log.info('算法 %d 个: %s', len(algorithms), algorithms)

    # 3. 任务
    tasks = build_tasks(datasets, algorithms, args.n_a, args.seeds)
    n_cpu = sum(1 for t in tasks if t.device == 'cpu')
    n_gpu = sum(1 for t in tasks if t.device == 'gpu')
    log.info('任务总数 %d (CPU %d + GPU %d) × n_a %s × seeds %s',
             len(tasks), n_cpu, n_gpu, args.n_a, args.seeds)

    if args.dry_run:
        log.info('dry-run，不执行；前 20 个任务:')
        for t in tasks[:20]:
            log.info('  %s  %s/%s/na=%d/seed=%d',
                     t.device, t.dataset, t.algorithm, t.n_a, t.seed)
        if len(tasks) > 20:
            log.info('  ... 还有 %d 个', len(tasks) - 20)
        return 0

    # 4. 调度配置
    legacy_set = (frozenset(args.legacy_algos)
                  if args.legacy_algos else LEGACY_KERAS_ALGOS)
    if args.legacy_python:
        log.info('Legacy 解释器: %s | 路由算法: %s',
                 args.legacy_python, sorted(legacy_set))

    cfg = SchedulerConfig(
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        cpu_workers=args.cpu_workers,
        cpu_threads_per_task=args.cpu_threads_per_task,
        gpus=args.gpus,
        gpu_workers_per_gpu=args.gpu_workers_per_gpu,
        task_timeout_sec=args.task_timeout_sec,
        dataset_root=args.dataset_root,
        progress_mode=args.progress,
        python_exec_legacy=args.legacy_python,
        legacy_algos=legacy_set if args.legacy_python else frozenset(),
        skip_all_existing=args.skip_all_existing,
        cpu_max_memory_bytes=_gb(args.cpu_task_memory_limit_gb),
        gpu_max_memory_bytes=_gb(args.gpu_task_memory_limit_gb),
    )

    t0 = time.time()
    run_scheduler(tasks, cfg)
    log.info('全部任务结束，总用时 %.1fs', time.time() - t0)

    # 5. 聚合
    if not args.no_aggregate:
        from dfbc.aggregate import aggregate
        summary_csv = args.output_dir / 'summary.csv'
        n = aggregate(args.output_dir, summary_csv)
        log.info('已生成 %s（%d 行）', summary_csv, n)

    return 0


def _gb(g: float | None) -> int | None:
    if g is None or g <= 0: return None
    return int(g * 1024**3)


if __name__ == '__main__':
    sys.exit(main())
