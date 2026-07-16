"""
算法注册表 —— 按 proposal Section 6.2 定义。

未来 DFBC 实现完后加进来。当前只包含 6 个无监督 + 6 个半监督 baseline。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class AlgoSpec:
    name: str
    kind: str            # 'unsupervised' | 'semi_supervised'
    device: str          # 'cpu' | 'gpu'
    build: Callable[..., Any]      # build(seed, **hp) -> model
    # 所有算法在新协议（导师 §3.3.3）下都受 n_a 影响：n_a 决定哪些异常被抽出
    # 作验证/监督、哪些进入未标注测试集，所以全部 sweep n_a。
    needs_n_a: bool = True
    # 无监督方法的超参网格（用标注异常作验证集选最优）；半监督为空 [{}]。
    hp_grid: list[dict] = field(default_factory=lambda: [{}])


ALGORITHMS: dict[str, AlgoSpec] = {}


def _register(spec: AlgoSpec) -> None:
    ALGORITHMS[spec.name] = spec


# 注册 6 个无监督（PyOD wrapper）+ 超参网格（对齐导师论文 §3.3.2）
from dfbc.methods.unsupervised import build_pyod_unsup, UNSUP_HP_GRID
for n in ['LOF', 'KNN', 'IForest', 'HBOS', 'ECOD', 'COPOD']:
    _register(AlgoSpec(
        name=n, kind='unsupervised', device='cpu',
        build=build_pyod_unsup(n), hp_grid=UNSUP_HP_GRID[n],
    ))

# BLDOD（DFBC 的无监督前身，Aydın 2023, Information Sciences）
# 公平协议下用标注异常验证集从 λ 网格（0.1~2.0）选最优
from dfbc.methods.bldod import build_bldod, BLDOD_HP_GRID
_register(AlgoSpec(
    name='BLDOD', kind='unsupervised', device='cpu',
    build=build_bldod(lambda_p=1.0), hp_grid=BLDOD_HP_GRID,
))

# 注册 3 个已有的半监督深度方法
from dfbc.methods.semisup_baselines import (
    build_deepsad, build_devnet, build_prenet,
)
_register(AlgoSpec(name='DeepSAD', kind='semi_supervised', device='gpu',
                   build=build_deepsad(), needs_n_a=True))
_register(AlgoSpec(name='DevNet',  kind='semi_supervised', device='gpu',
                   build=build_devnet(),  needs_n_a=True))
_register(AlgoSpec(name='PReNet',  kind='semi_supervised', device='gpu',
                   build=build_prenet(),  needs_n_a=True))

# 注册 3 个新 baseline（代码在 _external/ 下）
from dfbc.methods.new_baselines import (
    build_rosas, build_anoonly, build_nngmix,
)
_register(AlgoSpec(name='RoSAS',   kind='semi_supervised', device='gpu',
                   build=build_rosas(),   needs_n_a=True))
_register(AlgoSpec(name='AnoOnly', kind='semi_supervised', device='gpu',
                   build=build_anoonly(), needs_n_a=True))
_register(AlgoSpec(name='NNG-Mix', kind='semi_supervised', device='gpu',
                   build=build_nngmix(),  needs_n_a=True))

# 注册 DFBC 6 个变体（修订后 proposal §5.7 消融设计；纯 numpy/sklearn，CPU 池）
#   base/threshold : 纯密度稀有性骨架（标签不参与排名）
#   conflict       : 边界冲突度只进分数，不校准边界（β=0, η>0）
#   boundary/full  : 边界冲突度只校准边界（β>0, η=0；full 额外做阈值校准）—— 主方法
#   score-plus     : 边界校准 + 额外 +η C_i（验证直接分数加成是否必要；可选）
from dfbc.methods.dfbc import (
    build_dfbc_base, build_dfbc_threshold, build_dfbc_conflict,
    build_dfbc_boundary, build_dfbc_full, build_dfbc_score_plus,
)
_register(AlgoSpec(name='DFBC-base',      kind='semi_supervised', device='cpu',
                   build=build_dfbc_base(),       needs_n_a=True))
_register(AlgoSpec(name='DFBC-threshold', kind='semi_supervised', device='cpu',
                   build=build_dfbc_threshold(),  needs_n_a=True))
_register(AlgoSpec(name='DFBC-conflict',  kind='semi_supervised', device='cpu',
                   build=build_dfbc_conflict(),   needs_n_a=True))
_register(AlgoSpec(name='DFBC-boundary',  kind='semi_supervised', device='cpu',
                   build=build_dfbc_boundary(),   needs_n_a=True))
_register(AlgoSpec(name='DFBC-full',      kind='semi_supervised', device='cpu',
                   build=build_dfbc_full(),       needs_n_a=True))
_register(AlgoSpec(name='DFBC-score-plus', kind='semi_supervised', device='cpu',
                   build=build_dfbc_score_plus(), needs_n_a=True))


# 用于路由到 legacy env 的算法（TF 2.6-2.8 时代代码）
# 当前所有 12 个算法都是 PyTorch / sklearn 实现，无需 legacy env。
# DevNet 改用 dfbc.methods.devnet_torch.DevNetTorch（PyTorch 复现）。
LEGACY_KERAS_ALGOS: frozenset[str] = frozenset()


def list_algorithms(*, kinds: list[str] | None = None,
                    devices: list[str] | None = None) -> list[AlgoSpec]:
    out = []
    for spec in ALGORITHMS.values():
        if kinds and spec.kind not in kinds: continue
        if devices and spec.device not in devices: continue
        out.append(spec)
    return out
