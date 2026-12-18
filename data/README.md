# 数据字典

本目录保存论文的全参数配对实验。使用序号和分组编号追踪同一批样本。所有评价均分别在仪器 6015 和 6026 内进行。分组号只在对应仪器内有意义。

## 输入与核验材料

| 目录 | 内容 | 数量 |
| --- | --- | ---: |
| [records](records/) | 每台仪器各有主实验和追加观察两份 JSON Lines 文件，每行一对模型 | 160 对主实验，6 对追加 |
| [protocols](protocols/) | 主实验和探索性延长观察的原始方案，按原始字节保存 | 2 份 |
| [audit](audit/) | 输入核对、常规训练循环复核、两台仪器延长观察的前 96 步核对 | 4 份 |
| [tables](tables/) | 原始统计表与由同一批记录直接展开的 3 张便于阅读的表 | 10 张 |
| [figures](figures/) | 论文图 1 至 4 的 PNG，图 2 至 4 另附 PDF | 7 个文件 |

每条 `records/*.jsonl` 记录保留原始 JSON 字节。主实验文件包含每台仪器的十个种子和八档标注量，共 80 行。延长观察文件各含三行。每行的 `pre` 与 `random` 分别保存预训练、随机初始化的实际观测值。用 `cohort`、`seed` 和 `b` 识别一次配对，使用文件名中的 `main` 或 `extended` 区分观察期。

- `b` 为每类拟合细胞数，单次训练使用 2b 个细胞。`bs` 为批量大小。`nfit_pool` 和 `nval` 是相应数据分区的细胞总数。
- `y` 为历史样本加标标签，1 表示加标，0 表示未加标。`days` 是 0 至 7 的采集日分组号，未记录实际日期。`counts` 是每份样本的有效细胞数。同一仪器内这些数组的顺序固定。6026 的 73 条仅适用于旧指纹分支的光谱在两组中均排除，15 份样本全部保留。
- `positive` 和 `mean_prob` 与 `counts` 逐位置对应，前者统计概率至少为 0.5 的细胞数，后者为样本内平均预测概率。主评分是 `positive / counts`。每份加标样本与每份未加标样本比较，前者分数较高计 1，相等计 0.5，较低计 0，各对平均即为样本 AUC。
- `curve` 中的 `step`、`auc`、`bce`、`seconds` 分别表示更新步、固定验证子集的细胞 AUC、二元交叉熵和累计耗时。固定子集在验证区每类取 128 个细胞。耗时包含验证开销，论文按更新步数比较。`val_auc` 与 `val_bce` 在终点使用完整验证区。训练批次损失另存为 `batch_bce`。
- `gradient_encoder`、`changed_encoder` 和 `changed_head` 为出现非零梯度或权重变化的参数张量数。`fit_hash`、`order_hash`、`watch_hash`、`random_hash` 和 `head_hash` 是配对身份摘要，不能用来恢复光谱。
- `plan` 指向主方案指纹，延长方案的指纹见 `audit/extended_*.json`。`checkpoint` 是历史教师的 SHA-256，`train_code` 对应 [原配对训练核心](../algorithms/training/paired_full.py)。

## CSV 文件

CSV 带 UTF-8 BOM。英文标识 `device` 对应原 JSON 的 `cohort`，`arm` 对应 `pre` 和 `random`。空的达标步数字段表示观测期内未确认达标。

| 文件 | 数据行 | 解释 |
| --- | ---: | --- |
| [findings.csv](tables/findings.csv) | 2 | 摘要中的 AUC、按日重抽区间、两组的中位达标步数及先达标的配对数 |
| [cohorts.csv](tables/cohorts.csv) | 2 | 每台仪器拟合和验证分区、样本类别构成、有效细胞数及排除数量 |
| [sample_scores.csv](tables/sample_scores.csv) | 4,316 | 每个拟合终点的逐样本得分。`sample` 为同一仪器内的匿名槽位号，`day_group` 供整组重抽 |
| [paired_auc.csv](tables/paired_auc.csv) | 52 | 各档、各区段及低标注减高标注的配对比较，含两种评分方法 |
| [by_seed.csv](tables/by_seed.csv) | 520 | 每个种子的分档和分段 AUC 及其差值 |
| [all_runs.csv](tables/all_runs.csv) | 320 | 主实验每次拟合的终点评价、达标与参数更新检查 |
| [learning.csv](tables/learning.csv) | 24 | 主实验按标注量汇总的早期均值、完整验证终点、达标数和同时达标的配对比较 |
| [validation_curves.csv](tables/validation_curves.csv) | 3,840 | 每次主实验 12 个验证检查点，包含第零步 |
| [long_runs.csv](tables/long_runs.csv) | 12 | 同种子、同标注量的第 96 与 384 步结果及首次确认达标的步数 |
| [long_curves.csv](tables/long_curves.csv) | 252 | 每次延长观察 21 个验证检查点。前 12 个点与主实验重合 |

`findings.csv`、`cohorts.csv`、`sample_scores.csv` 为本资料包新增的直接汇总或展开表。其余七张 CSV 与原始统计归档逐字节一致。

## 比较口径

1. `method=fraction` 为主评分，`mean_probability` 为敏感性分析。`delta` 为预训练减随机初始化，`win/tie/loss` 为按种子汇总的正、零、负差值计数。
2. 低标注合并每类 5、10 个细胞，中间段为 20、50，高标注为 100、250、500、1,000。段内各档和各种子等权。`低减高` 行的 `delta` 表示两个区段增益之差。
3. `lo/hi` 为按采集日整组配对重抽的 95% 区间，以既有拟合为条件。`loo_min/loo_max` 是逐日剔除结果的极值。`nonoverlap_delta` 单独排除了与建模日期重合的记录。
4. `first_confirmed` 取连续两次验证 AUC 达到 0.90 时第二个检查点的更新步。延长分析只包含种子 42 至 44。主实验的 96 步终点和同种子延长观察的首段不能作为彼此独立的重复。
