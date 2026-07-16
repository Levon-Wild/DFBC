import numpy as np
from pathlib import Path

# 你要分析的目标数据集名称列表（来自你的 registry）
target_names = [
    'openml_31_credit_g',
    'openml_1063_kc2',
    'openml_1067_kc1',
    'openml_1487_ozone',
    'openml_1489_phoneme',
    'openml_40701_churn',
]

def analyze_npz_files(cache_dir='_openml_cache'):
    """
    在指定缓存目录（默认 _openml_cache）下查找 .npz 文件，
    加载并打印 X 和 y 的规模。
    """
    # 确定脚本所在目录，然后拼接缓存目录
    script_dir = Path(__file__).parent if '__file__' in globals() else Path.cwd()
    cache_path = script_dir / cache_dir
    
    if not cache_path.exists():
        print(f"❌ 缓存目录不存在: {cache_path}")
        return
    
    print("=" * 60)
    print(f"正在扫描缓存目录: {cache_path.resolve()}")
    print("-" * 60)
    
    results = []
    
    for name in target_names:
        npz_path = cache_path / f"{name}.npz"
        
        if not npz_path.exists():
            print(f"❌ {name}: 文件未找到 (路径: {npz_path})")
            continue
        
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                # 提取 X 和 y（键名通常为 'X' 和 'y'，但有些版本可能叫 data 和 target）
                X = data.get('X', data.get('data', None))
                y = data.get('y', data.get('target', None))
                
                if X is None or y is None:
                    print(f"⚠️ {name}: 文件中找不到 X 或 y 键，可用键: {list(data.keys())}")
                    continue
                
                X_arr = np.asarray(X)
                y_arr = np.asarray(y).flatten()
                
                n_samples, n_features = X_arr.shape
                unique_labels = np.unique(y_arr)
                anomaly_ratio = (y_arr == 1).sum() / len(y_arr) if 1 in unique_labels else 0.0
                
                print(f"📊 {name}:")
                print(f"   - 样本数 (n): {n_samples}")
                print(f"   - 特征数 (d): {n_features}")
                print(f"   - 标签取值: {unique_labels.tolist()}")
                print(f"   - 异常率 (y=1): {anomaly_ratio:.2%}")
                print("-" * 60)
                
                results.append({
                    'name': name,
                    'n': n_samples,
                    'd': n_features,
                    'anomaly_ratio': anomaly_ratio
                })
                
        except Exception as e:
            print(f"💥 {name}: 加载失败 - {e}")

    # 打印汇总表格
    if results:
        print("\n📈 汇总表格 (可用于更新 DatasetInfo):")
        print(" 数据集名称                 |  样本数  |  特征数  | 异常率")
        print("-" * 60)
        for r in results:
            print(f" {r['name']:<25} | {r['n']:>6}   | {r['d']:>6}   | {r['anomaly_ratio']:>6.2%}")

if __name__ == "__main__":
    analyze_npz_files()