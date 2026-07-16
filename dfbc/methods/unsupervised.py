"""
无监督 baseline 的 wrapper（proposal 6.2 + 导师论文 §3.3.2 公平协议）。

按导师论文 §3.3.3 的公平设置：无监督方法用"已标注异常作验证集"在超参网格里
选最优（而不是用默认值）。所以这里给每个有超参的方法定义网格，worker 负责
逐个 fit + 验证 AUC 选最优。

超参网格对齐导师论文 §3.3.2：
  IForest:  n_estimators ∈ {5,10,50,100,500}
  KNN:      n_neighbors  ∈ {2,3,5,10,20,50}   （导师对 SOD 用此邻域网格，KNN 沿用）
  LOF:      n_neighbors  ∈ {5,10,20,50}
  HBOS:     n_bins       ∈ {5,10,20,50}
  ECOD:     无超参
  COPOD:    无超参
"""

from __future__ import annotations


# 各无监督方法的超参网格（list of dict）；空 list = 无超参
UNSUP_HP_GRID: dict[str, list[dict]] = {
    'IForest': [{'n_estimators': n} for n in (5, 10, 50, 100, 500)],
    'KNN':     [{'n_neighbors': k} for k in (2, 3, 5, 10, 20, 50)],
    'LOF':     [{'n_neighbors': k} for k in (5, 10, 20, 50)],
    'HBOS':    [{'n_bins': b} for b in (5, 10, 20, 50)],
    'ECOD':    [{}],
    'COPOD':   [{}],
}


class _PyODUnsup:
    """统一封装 PyOD 无监督算法，支持传入超参 hp。"""

    def __init__(self, model_name: str, seed: int, **hp):
        self.model_name = model_name
        self.seed = seed
        self.hp = hp
        self.model = self._build()

    def _build(self):
        name, hp = self.model_name, self.hp
        if name == 'LOF':
            from pyod.models.lof import LOF
            return LOF(n_neighbors=hp.get('n_neighbors', 20))
        if name == 'KNN':
            from pyod.models.knn import KNN
            return KNN(n_neighbors=hp.get('n_neighbors', 5))
        if name == 'IForest':
            from pyod.models.iforest import IForest
            return IForest(n_estimators=hp.get('n_estimators', 100),
                           random_state=self.seed)
        if name == 'HBOS':
            from pyod.models.hbos import HBOS
            return HBOS(n_bins=hp.get('n_bins', 10))
        if name == 'ECOD':
            from pyod.models.ecod import ECOD
            return ECOD()
        if name == 'COPOD':
            from pyod.models.copod import COPOD
            return COPOD()
        raise ValueError(f'未知 PyOD 算法: {name}')

    def fit(self, X, y_train=None):
        self.model.fit(X)            # 无监督忽略 y
        return self

    def predict_score(self, X):
        return self.model.decision_function(X)


def build_pyod_unsup(model_name: str):
    """工厂：返回 build(seed, **hp) -> _PyODUnsup。"""
    def _build(seed: int, **hp):
        return _PyODUnsup(model_name, seed, **hp)
    return _build
