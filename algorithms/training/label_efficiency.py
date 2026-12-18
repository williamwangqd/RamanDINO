"""从原标注效率实验中提取的按日、按类别平衡的嵌套抽样函数。
输入为数值行号、标签、日期分组号、种子和单类数量，输出为排序后的行号。"""
#region 两个类别独立对日期和行号进行固定种子抽样
import numpy as np

def fixed_label_subset(indices, labels, days, seed, per_class):
    """每类按日期轮转，日期内固定打乱；同一种子下大预算包含小预算。"""
    subsets = []
    for label in (0, 1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, label]))
        pool = indices[labels[indices] == label]
        if len(pool) < per_class:
            raise ValueError(f"类别 {label} 可用拟合细胞 {len(pool)}，不足固定预算 {per_class}")

        # 日期轮转避免某个数据量大或容易分类的采集日占满小预算。
        shuffled_dates = rng.permutation(np.unique(days[pool]))
        daily = [rng.permutation(pool[days[pool] == date]) for date in shuffled_dates]
        selected = []
        for offset in range(max(map(len, daily))):
            for chosen in daily:
                if offset < len(chosen):
                    selected.append(chosen[offset])
                    if len(selected) == per_class:
                        break
            if len(selected) == per_class:
                break
        assert len(selected) == len(set(selected)) == per_class
        subsets.extend(selected)

    # 恢复原有纯菌行序，避免改变拟合时遍历日期和类别的顺序。
    return np.sort(subsets)
#endregion
