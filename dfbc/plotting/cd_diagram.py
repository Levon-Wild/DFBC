from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dfbc.plotting.style import apply_style, disp


def plot_cd(mean_ranks: pd.Series, cd: float, out: Path,
            title: str = '') -> None:
    """画 CD diagram。

    Args:
        mean_ranks: index=算法名，值=平均排名（越小越好）
        cd:         critical difference
        out:        输出 png 路径
    """
    apply_style()

    ranks = mean_ranks.sort_values()          # 升序：排名最好（最小）在前
    algos = list(ranks.index)
    values = np.asarray(ranks.values, dtype=float)
    k = len(algos)

    lo = int(np.floor(values.min()))
    hi = int(np.ceil(values.max()))
    span = max(hi - lo, 1)

    # ---- 版面：数轴占 axis_in 英寸、两侧标签各 label_in 英寸 ----
    # 让数轴占据主要宽度（而非被标签挤压），相近排名的方法在轴上也能分开。
    axis_in = max(6.5, span * 0.95)               # 数轴宽度（英寸）
    label_in = 2.8                                # 每侧标签列宽度（英寸）
    margin = label_in / axis_in * span            # 标签列换算成数据宽度
    half = (k + 1) // 2
    dy = 0.55                                      # 相邻标签行的竖直间距
    fig_w = axis_in + 2 * label_in
    fig_h = 0.9 + half * dy + 1.3

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    axis_y = 0.0
    ax.set_xlim(hi + margin, lo - margin)         # best(小排名)在右
    label_bottom = axis_y - 0.7 - (half - 1) * dy
    ax.set_ylim(label_bottom - 0.35, axis_y + 1.65)
    ax.axis('off')

    # ---- 数轴 + 刻度（刻度数字在轴线上方）----
    ax.plot([lo, hi], [axis_y, axis_y], 'k-', lw=2.6)          # 原1.3×2
    for x in range(lo, hi + 1):
        ax.plot([x, x], [axis_y, axis_y + 0.10], 'k-', lw=2.0) # 原1.0×2
        ax.text(x, axis_y + 0.16, str(x), ha='center', va='bottom',
                fontsize=24)                                   # 原9+4

    # ---- CD 标尺（数轴上方）----
    cd_y = axis_y + 1.05
    ax.plot([hi, hi - cd], [cd_y, cd_y], 'k-', lw=4.0)        # 原2×2
    for xx in (hi, hi - cd):
        ax.plot([xx, xx], [cd_y - 0.08, cd_y + 0.08], 'k-', lw=4.0) # 原2×2
    ax.text(hi - cd / 2, cd_y + 0.12, f'CD = {cd:.2f}',
            ha='center', va='bottom', fontsize=24)             # 原10+4

    # ---- 每个算法：竖线 + 横引线 + 外侧标签 ----
    right_col = lo - margin * 0.98                 # 右侧标签列
    left_col = hi + margin * 0.98                  # 左侧标签列
    for i, (algo, r) in enumerate(zip(algos, values)):
        label = f'{disp(algo)} ({r:.2f})'
        if i < half:                              # best 半边 → 右侧
            y = axis_y - 0.7 - i * dy
            ax.plot([r, r], [axis_y, y], 'k-', lw=1.8)          # 原0.9×2
            ax.plot([r, right_col], [y, y], 'k-', lw=1.8)       # 原0.9×2
            ax.text(right_col, y, label, ha='left', va='center', fontsize=24) # 原9+4
        else:                                     # worst 半边 → 左侧
            y = axis_y - 0.7 - (k - 1 - i) * dy
            ax.plot([r, r], [axis_y, y], 'k-', lw=1.8)          # 原0.9×2
            ax.plot([r, left_col], [y, y], 'k-', lw=1.8)        # 原0.9×2
            ax.text(left_col, y, label, ha='right', va='center', fontsize=24) # 原9+4

    # ---- 无显著差异团（连续排名差 < CD）：红线紧贴数轴下方、横跨团内方法 ----
    cliques = []
    i = 0
    while i < k:
        j = i
        while j + 1 < k and (values[j + 1] - values[i]) < cd:
            j += 1
        if j > i:
            cliques.append((i, j))
        i += 1
    # 去掉被更大团完全包含的小团
    cliques = [(a, b) for (a, b) in cliques
               if not any(a2 <= a and b <= b2 and (a2, b2) != (a, b)
                          for (a2, b2) in cliques)]

    # 红线紧贴数轴：对团做“区间分层”——x 范围不重叠的团放同一层、尽量少用层，
    # 使每条红线都留在数轴与其成员竖线之间，端点精确落在成员竖线上、不悬空。
    gap = span * 0.02 + 0.05
    levels: list[list[tuple[float, float]]] = []   # 每层已占用的 (xl, xr) 区间
    clique_level = []
    for (a, b) in cliques:
        xl, xr = values[a], values[b]              # xl < xr（升序）
        lv = 0
        while lv < len(levels) and any(
                not (xr < ol - gap or xl > orr + gap)
                for (ol, orr) in levels[lv]):
            lv += 1
        if lv == len(levels):
            levels.append([])
        levels[lv].append((xl, xr))
        clique_level.append(lv)

    for (a, b), lv in zip(cliques, clique_level):
        yy = axis_y - 0.16 - lv * 0.13
        ax.plot([values[a], values[b]], [yy, yy],
                'r-', lw=6.4, solid_capstyle='round')          # 原3.2×2

    # if title:
    #     ax.set_title(title, fontsize=24, pad=10)               # 原11+4
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()


def plot_from_cd_data(cd_data: dict, out_dir: Path) -> None:
    """对 stats.generate_all 返回的每个指标画一张 CD 图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric, d in cd_data.items():
        plot_cd(d['mean_ranks'], d['cd'],
                out_dir / f'cd_diagram_{metric}.pdf',
                title=f'Critical Difference Diagram — {metric} '
                      f'(N={d["n_samples"]}, Nemenyi α=0.05)')
        print(f'  [ok] cd_diagram_{metric}.png')