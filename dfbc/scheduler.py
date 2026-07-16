"""
CPU + GPU 并发调度器。

从旧 adbench_experiments/scheduler.py 迁移并简化。保留所有调好的关键设置：
  - 分两池独立调度（CPU 任务和 GPU 任务并行不互相阻塞）
  - GPU 任务路由到指定卡 (CUDA_VISIBLE_DEVICES)
  - Legacy env 路由（DevNet 等 Keras 2.x 算法走 adbench-legacy 解释器）
  - TF 多进程显存共享 (TF_FORCE_GPU_ALLOW_GROWTH + cuda_malloc_async)
  - PyTorch expandable_segments 防显存碎片
  - CPU 任务 RLIMIT_AS 防 O(n²) 算法吃光内存
  - GPU 任务可选 RLIMIT_AS + RLIMIT_STACK（限内存时自动调小线程栈）
  - 默认 retry-failed：只跳 status=ok，失败任务自动重做
  - Rich Live 仪表盘 + 心跳日志双 mode
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import queue
import resource
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.logging import RichHandler
    from rich.progress import (
        BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn,
        TimeElapsedColumn, TimeRemainingColumn,
    )
    from rich.table import Table
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

LOG = logging.getLogger('scheduler')


@dataclass(frozen=True)
class Task:
    dataset: str
    algorithm: str
    n_a: int
    seed: int
    device: str   # 'cpu' | 'gpu'


@dataclass
class SchedulerConfig:
    output_dir: Path
    log_dir: Path
    cpu_workers: int = 16
    cpu_threads_per_task: int = 2
    gpus: list[int] = field(default_factory=lambda: [0, 1])
    gpu_workers_per_gpu: int = 4
    task_timeout_sec: int = 1800
    python_exec: str = sys.executable
    python_exec_legacy: str | None = None
    legacy_algos: frozenset[str] = field(default_factory=frozenset)
    dataset_root: Path | None = None
    progress_interval_sec: int = 30
    progress_mode: str = 'auto'   # 'auto'|'rich'|'log'|'off'
    skip_all_existing: bool = False
    cpu_max_memory_bytes: int | None = None
    gpu_max_memory_bytes: int | None = None


# --- 计数器 + 运行中任务跟踪 ---

class _Counter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        for f in ('done','failed','skipped','running',
                  'done_cpu','done_gpu','failed_cpu','failed_gpu'):
            setattr(self, f, 0)

    def inc(self, *fields: str) -> None:
        with self._lock:
            for f in fields:
                setattr(self, f, getattr(self, f) + 1)

    def dec(self, *fields: str) -> None:
        with self._lock:
            for f in fields:
                setattr(self, f, getattr(self, f) - 1)

    def snapshot(self) -> dict:
        with self._lock:
            return {f: getattr(self, f) for f in
                    ('done','failed','skipped','running',
                     'done_cpu','done_gpu','failed_cpu','failed_gpu')}


class _RunningSet:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[int, tuple[Task, str, float]] = {}
        self._next_key = itertools.count()

    def add(self, task: Task, label: str) -> int:
        key = next(self._next_key)
        with self._lock:
            self._items[key] = (task, label, time.time())
        return key

    def remove(self, key: int) -> None:
        with self._lock:
            self._items.pop(key, None)

    def snapshot(self) -> list[tuple[Task, str, float]]:
        with self._lock:
            return list(self._items.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


# --- 任务路径 + skip 判定 ---

def _result_path(cfg: SchedulerConfig, task: Task) -> Path:
    return cfg.output_dir / (
        f'{task.dataset}__{task.algorithm}__na{task.n_a}__seed{task.seed}.json'
    )


def _result_should_skip(cfg: SchedulerConfig, task: Task) -> bool:
    p = _result_path(cfg, task)
    if not p.exists():
        return False
    if cfg.skip_all_existing:
        return True
    try:
        with open(p) as f:
            return json.load(f).get('status') == 'ok'
    except (OSError, json.JSONDecodeError):
        return False


# --- 子进程环境构造 ---

def _build_env_cpu(cfg: SchedulerConfig) -> dict[str, str]:
    env = os.environ.copy()
    t = str(cfg.cpu_threads_per_task)
    env.update({
        'OMP_NUM_THREADS': t, 'MKL_NUM_THREADS': t,
        'OPENBLAS_NUM_THREADS': t, 'NUMEXPR_NUM_THREADS': t,
        'VECLIB_MAXIMUM_THREADS': t,
        'CUDA_VISIBLE_DEVICES': '',
    })
    if cfg.dataset_root:
        env['ADBENCH_DATA'] = str(cfg.dataset_root)
    return env


def _build_env_gpu(cfg: SchedulerConfig, gpu_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        'CUDA_VISIBLE_DEVICES': str(gpu_id),
        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '4',
        # 多进程 GPU 共享：TF 相关设置
        'TF_FORCE_GPU_ALLOW_GROWTH': 'true',
        'TF_GPU_ALLOCATOR': 'cuda_malloc_async',
        # PyTorch 分配器优化：max_split_size_mb 在 1.10+ 都支持
        # （注意：expandable_segments 只在 PyTorch 2.1+ 可用，1.13 会 RuntimeError）
        'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:128',
        'TF_CPP_MIN_LOG_LEVEL': '2',
    })
    if cfg.dataset_root:
        env['ADBENCH_DATA'] = str(cfg.dataset_root)
    # 内存紧时自动限 TF 线程
    if cfg.gpu_max_memory_bytes and cfg.gpu_max_memory_bytes < 12 * 1024**3:
        env.update({
            'TF_NUM_INTEROP_THREADS': '2',
            'TF_NUM_INTRAOP_THREADS': '4',
            'OMP_STACKSIZE': '2M',
        })
    return env


# --- 子进程拉起 ---

def _run_subprocess(task: Task, env: dict[str, str], cfg: SchedulerConfig,
                    log_path: Path) -> tuple[int, str]:
    # 选择解释器
    if cfg.python_exec_legacy and task.algorithm in cfg.legacy_algos:
        python_exec = cfg.python_exec_legacy
        # legacy env 的 NVIDIA wheel CUDA 11 库路径塞进 LD_LIBRARY_PATH
        legacy_root = Path(python_exec).resolve().parent.parent
        nv_libs = sorted(
            str(p) for p in
            (legacy_root / 'lib').glob('python*/site-packages/nvidia/*/lib')
        )
        if nv_libs:
            env = {**env, 'LD_LIBRARY_PATH':
                   ':'.join(nv_libs) + ':' + env.get('LD_LIBRARY_PATH', '')}
    else:
        python_exec = cfg.python_exec

    cmd = [
        python_exec, '-m', 'dfbc.worker',
        task.dataset, task.algorithm, str(task.n_a), str(task.seed),
        str(cfg.output_dir),
    ]
    env = {**env, 'PYTHONPATH': str(Path.cwd()) + ':' + env.get('PYTHONPATH', '')}

    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 设虚拟内存上限（防 O(n²) 算法吃光内存）
    limit_bytes = (cfg.cpu_max_memory_bytes if task.device == 'cpu'
                   else cfg.gpu_max_memory_bytes)
    preexec_fn = None
    if limit_bytes:
        shrink_stack = task.device == 'gpu'
        def preexec_fn():  # noqa: E306
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            if shrink_stack:
                resource.setrlimit(resource.RLIMIT_STACK,
                                   (2 * 1024 * 1024, 8 * 1024 * 1024))

    with open(log_path, 'w') as logf:
        proc = subprocess.Popen(
            cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True, preexec_fn=preexec_fn,
        )
        try:
            rc = proc.wait(timeout=cfg.task_timeout_sec)
            return rc, 'ok' if rc == 0 else 'failed'
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(2)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return -1, 'timeout'


class _DevicePool:
    def __init__(self, name: str, slots: int, env_fn) -> None:
        self.name = name
        self.sem = threading.BoundedSemaphore(slots) if slots > 0 else None
        self.env_fn = env_fn


def _format_elapsed(secs: float) -> str:
    s = int(secs)
    if s < 3600: return f'{s // 60:02d}:{s % 60:02d}'
    return f'{s // 3600}h{(s % 3600) // 60:02d}m'


def _build_running_table(running: _RunningSet, max_rows: int = 60):
    table = Table(title=f'正在运行 ({len(running)})', expand=True, padding=(0, 1))
    table.add_column('池', style='cyan', width=6)
    table.add_column('数据集', style='white')
    table.add_column('算法', style='magenta')
    table.add_column('n_a', justify='right', width=5)
    table.add_column('seed', justify='right', width=4)
    table.add_column('已用时', justify='right', width=8)
    snap = sorted(running.snapshot(), key=lambda x: x[2])
    now = time.time()
    for task, label, started in snap[:max_rows]:
        table.add_row(label, task.dataset, task.algorithm,
                      str(task.n_a), str(task.seed),
                      _format_elapsed(now - started))
    if len(snap) > max_rows:
        table.caption = f'…还有 {len(snap) - max_rows} 个未显示'
    return table


def _select_progress_mode(cfg: SchedulerConfig) -> str:
    if cfg.progress_mode == 'off': return 'off'
    if cfg.progress_mode == 'log': return 'log'
    if cfg.progress_mode == 'rich':
        return 'rich' if _RICH_AVAILABLE else 'log'
    return 'rich' if (_RICH_AVAILABLE and sys.stdout.isatty()) else 'log'


# --- 主调度入口 ---

def run(tasks: list[Task], cfg: SchedulerConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    counter = _Counter()
    running = _RunningSet()

    cpu_pool = _DevicePool('cpu', cfg.cpu_workers, lambda: _build_env_cpu(cfg))
    gpu_pools: list[tuple[int, _DevicePool]] = []
    for gpu_id in cfg.gpus:
        gpu_pools.append((gpu_id, _DevicePool(
            f'gpu{gpu_id}', cfg.gpu_workers_per_gpu,
            (lambda gid=gpu_id: _build_env_gpu(cfg, gid)),
        )))

    cpu_q: queue.Queue[Task] = queue.Queue()
    gpu_q: queue.Queue[Task] = queue.Queue()
    n_cpu_total = sum(1 for t in tasks if t.device == 'cpu')
    n_gpu_total = sum(1 for t in tasks if t.device == 'gpu')
    n_cpu_skipped = 0; n_gpu_skipped = 0
    for t in tasks:
        if _result_should_skip(cfg, t):
            counter.inc('skipped')
            if t.device == 'cpu': n_cpu_skipped += 1
            else: n_gpu_skipped += 1
            continue
        (cpu_q if t.device == 'cpu' else gpu_q).put(t)

    total = len(tasks)
    LOG.info('调度开始：总任务 %d  | CPU 池=%d  | GPU 池=%s × %d/张',
             total, cfg.cpu_workers,
             [g for g,_ in gpu_pools], cfg.gpu_workers_per_gpu)
    LOG.info('已跳过 %d 个已完成；CPU 队列 %d；GPU 队列 %d',
             counter.skipped, cpu_q.qsize(), gpu_q.qsize())

    progress_mode = _select_progress_mode(cfg)
    stop_flag = threading.Event()

    rich_console = None
    saved_handlers: list[logging.Handler] = []
    rich_handler = None
    progress_obj = None
    overall_id = cpu_id = gpu_id_pid = None

    if progress_mode == 'rich':
        rich_console = Console()
        root = logging.getLogger()
        for h in list(root.handlers):
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                saved_handlers.append(h)
                root.removeHandler(h)
        rich_handler = RichHandler(console=rich_console, show_path=False,
                                    show_time=True, markup=False)
        rich_handler.setFormatter(logging.Formatter('%(name)s | %(message)s'))
        root.addHandler(rich_handler)

        progress_obj = Progress(
            SpinnerColumn(),
            TextColumn('[bold]{task.description}'),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TextColumn('[progress.percentage]{task.percentage:>5.1f}%'),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=rich_console, expand=True,
        )
        overall_id = progress_obj.add_task('总进度', total=total, completed=counter.skipped)
        cpu_id = progress_obj.add_task(
            f'CPU 池 ({cfg.cpu_workers}×{cfg.cpu_threads_per_task}t)',
            total=n_cpu_total, completed=n_cpu_skipped)
        gpu_label = (f'GPU 池 (卡 {",".join(str(g) for g,_ in gpu_pools)} × '
                     f'{cfg.gpu_workers_per_gpu})')
        gpu_id_pid = progress_obj.add_task(gpu_label, total=n_gpu_total, completed=n_gpu_skipped)

    def _renderer_rich(live):
        while not stop_flag.is_set():
            try:
                live.update(Group(progress_obj, _build_running_table(running)),
                            refresh=False)
                live.refresh()
            except Exception:
                pass
            time.sleep(0.5)

    def _renderer_log():
        while not stop_flag.wait(cfg.progress_interval_sec):
            s = counter.snapshot()
            LOG.info('[进度] done=%d failed=%d skipped=%d running=%d  '
                     '剩余 cpu=%d gpu=%d  | 累计 %d/%d',
                     s['done'], s['failed'], s['skipped'], s['running'],
                     cpu_q.qsize(), gpu_q.qsize(),
                     s['done']+s['failed']+s['skipped'], total)

    def _run_task(task: Task, pool: _DevicePool, pool_label: str):
        counter.inc('running')
        key = running.add(task, pool_label)
        env = pool.env_fn()
        log_path = cfg.log_dir / (
            f'{task.dataset}__{task.algorithm}__na{task.n_a}__seed{task.seed}.log')
        try:
            rc, status = _run_subprocess(task, env, cfg, log_path)
        finally:
            counter.dec('running')
            running.remove(key)
        dev = 'cpu' if task.device == 'cpu' else 'gpu'
        if status == 'ok':
            counter.inc('done', f'done_{dev}')
        else:
            counter.inc('failed', f'failed_{dev}')
            LOG.warning('任务失败 [%s] %s/%s na=%d seed=%d %s rc=%d log=%s',
                        pool_label, task.dataset, task.algorithm,
                        task.n_a, task.seed, status, rc, log_path)
        if progress_obj is not None:
            progress_obj.advance(overall_id)
            progress_obj.advance(cpu_id if task.device == 'cpu' else gpu_id_pid)

    def _drive(q: queue.Queue, pick_pool):
        threads = []
        while True:
            try:
                task = q.get_nowait()
            except queue.Empty:
                break
            label, pool = pick_pool()
            if pool.sem is None:
                continue  # 该池禁用，直接跳过（不该发生因为 task 不会入队）
            pool.sem.acquire()
            th = threading.Thread(
                target=lambda t=task, p=pool, lbl=label: (
                    _run_task(t, p, lbl), p.sem.release()
                ), daemon=True,
            )
            th.start()
            threads.append(th)
        for th in threads:
            th.join()

    rr = [0]
    def _pick_cpu(): return 'cpu', cpu_pool
    def _pick_gpu():
        gid, pool = _pick_gpu_pool(gpu_pools, rr[0]); rr[0] += 1
        return f'gpu{gid}', pool

    cpu_driver = threading.Thread(target=_drive, args=(cpu_q, _pick_cpu),
                                  daemon=False, name='cpu_driver')
    gpu_driver = threading.Thread(target=_drive, args=(gpu_q, _pick_gpu),
                                  daemon=False, name='gpu_driver')

    t_start = time.time()
    try:
        if progress_mode == 'rich':
            with Live(Group(progress_obj, _build_running_table(running)),
                      console=rich_console, refresh_per_second=4,
                      transient=False) as live:
                threading.Thread(target=_renderer_rich, args=(live,),
                                 daemon=True, name='renderer').start()
                cpu_driver.start(); gpu_driver.start()
                cpu_driver.join();  gpu_driver.join()
                stop_flag.set()
        elif progress_mode == 'log':
            threading.Thread(target=_renderer_log, daemon=True,
                             name='renderer').start()
            cpu_driver.start(); gpu_driver.start()
            cpu_driver.join();  gpu_driver.join()
            stop_flag.set()
        else:
            cpu_driver.start(); gpu_driver.start()
            cpu_driver.join();  gpu_driver.join()
    finally:
        if progress_mode == 'rich':
            root = logging.getLogger()
            if rich_handler: root.removeHandler(rich_handler)
            for h in saved_handlers: root.addHandler(h)

    elapsed = time.time() - t_start
    s = counter.snapshot()
    LOG.info('调度结束：done=%d failed=%d skipped=%d 用时 %.1fs '
             '(CPU 完成 %d/失败 %d；GPU 完成 %d/失败 %d)',
             s['done'], s['failed'], s['skipped'], elapsed,
             s['done_cpu'], s['failed_cpu'], s['done_gpu'], s['failed_gpu'])


def _pick_gpu_pool(gpu_pools, rr_offset: int):
    best = None; best_free = -1
    n = len(gpu_pools)
    for i in range(n):
        gid, pool = gpu_pools[(rr_offset + i) % n]
        if pool.sem is None: continue
        try: free = pool.sem._value
        except AttributeError: free = 0
        if free > best_free:
            best_free = free; best = (gid, pool)
    return best
