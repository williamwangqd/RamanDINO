# RamanDINO · 少样本预测与收敛速度

论文《RamanDINO 预训练对单细胞拉曼光谱少样本学习与样本预测的影响》的配套数据与算法。

**[研究数据](data/README.md)　·　[配对复算程序](algorithms/reproduce.py)　·　[模型与训练源码](algorithms/training/README.md)　·　[摘要数值](data/tables/findings.csv)**

两组使用同一架构、相同的线性分类头初值、相同的标注细胞和批次顺序。编码器分别从自监督预训练权重或随机权重开始训练，两组均更新全部参数。按仪器分开比较。

## 论文中的两项比较

| 仪器 | 少样本 AUC，预训练 | 少样本 AUC，随机 | AUC 差值 | 达标步数，预训练 | 达标步数，随机 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6015 | 0.482 | 0.342 | +0.140 | 48 | 224 |
| 6026 | 0.695 | 0.611 | +0.084 | 96 | 288 |

- **少样本预测**　在第 96 步对每类 5 个及 10 个标注细胞的两个档位和十个种子等权平均。差值为预训练组的样本 AUC 减去随机组。6015 和 6026 分别有 11 份、15 份历史评价样本。按采集日重抽的 95% 区间分别为 [0.025, 0.273] 和 [−0.083, 0.231]。相对增益不代表达到了特定应用的准确率要求。
- **达到同一目标所需的步数**　在每类 1,000 个细胞的追加观察中，使用种子 42、43、44，将训练延长至 384 步。验证细胞 AUC 连续两次达到 0.90 时，记第二次的步数。表中为三个种子的中位数，全部六对均由预训练组先达标。此指标不包含预训练成本，也不表示模型已经稳定收敛。

## 从配对记录复算

使用 Python 3.12，在仓库根目录运行以下命令。统计复算仅需 NumPy，普通 CPU 即可。

```bash
python -m pip install -r requirements.txt
python algorithms/reproduce.py
```

程序先核对资料指纹，再从 [166 份配对记录](data/records/) 重新计算样本 AUC、按日重抽区间、验证达标步数和逐样本得分，最后逐项检查 [10 张参考表](data/tables/)。新结果写入 `outputs/tables/`，不会改写 `data/`。请保留 Python 的断言检查。

如需重绘论文图 2、图 3 和图 4，可再执行以下命令。结果写入 `outputs/figures/`。缺少中文字体时自动使用英文标签。图 1 是论文中的预训练框架示意图，随资料直接提供。

```bash
python -m pip install -r requirements-figures.txt
python algorithms/reproduce.py --figures
```

## 论文对照

| 论文位置 | 已保存的材料 | 复算依据 |
| --- | --- | --- |
| 表 1 | [样本规模与筛选数量](data/tables/cohorts.csv) | 拟合池、验证区、有效细胞和分组标签 |
| 图 1 | [自监督预训练框架](data/figures/fig01_framework.png) | [编码器](algorithms/training/raman_foundation/model.py)及[损失函数](algorithms/training/raman_foundation/losses.py) |
| 图 2、表 2 | [验证曲线](data/figures/fig02_validation.png) · [学习进度](data/tables/learning.csv) | [主实验的 3,840 个检查点](data/tables/validation_curves.csv) |
| 图 3、表 3、表 S1 | [样本预测](data/figures/fig03_samples.png) · [配对差值](data/tables/paired_auc.csv) | [逐样本评分](data/tables/sample_scores.csv)及[逐次拟合](data/tables/all_runs.csv) |
| 图 4、表 4 | [延长观察](data/figures/fig04_extended.png) · [两个终点的对照](data/tables/long_runs.csv) | [追加观察的 252 个检查点](data/tables/long_curves.csv) |

![论文图 3，各标注量下两组的平均样本 AUC](data/figures/fig03_samples.png)

![论文图 4，每类 1,000 个标注细胞时的验证学习曲线](data/figures/fig04_extended.png)

## 材料范围

[主分析方案](data/protocols/main.md)和[延长观察方案](data/protocols/extended.md)分别保存。论文归档记录提供去标识化的历史样本评分、训练轨迹、统计结果及核查信息。研究用编码器和训练代码另见 [训练说明](algorithms/training/README.md)。公开材料不含原始光谱、训练矩阵、教师权重或部署模型。重新拟合需要另行获得相应数据和权重的使用授权。

## English quick start

Both encoders were trainable. Only the initialization differed within each pair. At 5 or 10 labeled cells per class, the mean sample AUC gains were +0.140 and +0.084. At 1,000 cells per class, the pretrained models reached two consecutive validation cell AUC measurements of at least 0.90 earlier in all six extended pairs.

Run `python -m pip install -r requirements.txt` and `python algorithms/reproduce.py` from the repository root. This CPU workflow recomputes ten tables from de-identified records. For figures 2–4, install `requirements-figures.txt` and add `--figures`. The source code is included for inspection. Raw spectra, private training matrices and model weights are excluded.
