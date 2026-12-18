# 训练源码与复核范围

[统计复算](../reproduce.py)直接读取已保存的评分和验证轨迹，无需本目录的训练依赖。本目录用于核查论文采用的模型结构、初始状态、抽样及配对更新逻辑。

## 方法与源码

| 内容 | 文件 | 来源或使用边界 |
| --- | --- | --- |
| 一维编码器、投影头 | [model.py](raman_foundation/model.py) | 研究项目中的 RamanTransformer1D 和 RamanDINO 实现 |
| 光谱输入与多视图 | [data.py](raman_foundation/data.py) | 同一研究项目中的数值输入接口 |
| 自监督学习 | [losses.py](raman_foundation/losses.py) · [train_ssl.py](raman_foundation/train_ssl.py) | 项目现存的教师与学生模型训练源码，未附原预训练语料 |
| 预训练设置 | [pretraining.json](pretraining.json) | 取自论文教师检查点的归档记录，重置了文件位置、文件匹配规则和恢复路径 |
| 按日期分层的嵌套抽样 | [label_efficiency.py](label_efficiency.py) | 原研究的 fixed_label_subset 函数 |
| 配对主实验 | [paired_full.py](paired_full.py) | 原训练核心按字节保留，复算时核对全部配对记录中的代码指纹 |
| 延长观察和常规训练核查 | [extend.py](extend.py) · [verify_steps.py](verify_steps.py) | 追加至第 384 步及前 8 步的独立常规循环核查 |
| 公开目录适配 | [prepare.py](prepare.py) · [transfer_band_pooling.py](transfer_band_pooling.py) | 相对路径、历史输入和教师摘要核验，不连接原业务系统 |
| 原项目输入来源 | [原始归档准备](archive/prepare.py) · [输入一致性核查](archive/verify_inputs.py) | 只供审阅的源文件，引用原研究私有目录、内部模块和历史数据，无法在独立仓库直接运行 |

原实验记录中的教师检查点位于第 794,000 步，SHA-256 为 `a9fdd168b2a2ec786866167642faf7a904d3af1fc369c9573c34d810d30961bc`。模型配置以该检查点为准。例如，论文记录中 `layer_scale_init` 为 `0.00001`，与项目现行默认值不同。现存预训练源码用于说明模型和损失函数的实现。历史训练版本和逐条语料读取清单未完整存档，无法据此保证复现同一教师权重。

## 无需光谱的初值核查

另用与原实验一致的 PyTorch 环境，在仓库根目录执行以下命令。

```bash
python algorithms/training/check_initialization.py
```

检查程序在 CPU 上按种子 42 至 51 创建随机编码器及其后的线性分类头，核对 174 个编码器参数张量、28,999,936 个编码器参数和全部 166 对记录的初值指纹。此检查不读取教师文件，不更新模型。

[训练依赖](requirements.txt)记录了本次配对训练的主要包版本。原实验使用 PyTorch 2.10.0+cu126，已在该环境核对所有初值。在另一版本 2.12.1+cpu 中，种子 42 的随机编码器字节指纹不同。跨版本未必能逐字节重建参数。这不影响从同一组已保存预测复算统计量。

## 重新训练的边界

- 本资料不含千万级源光谱、训练张量、模型权重和业务系统。原研究依赖的历史材料需单独获得授权。请勿将其加入公开仓库。
- 配对训练核心使用 CUDA、BF16 和静态计算图。公开版文件接口约定授权输入放在仓库根目录的 `private/` 中，包含 `teacher.pt`、`6015.npz` 和 `6026.npz`，输出写入 `outputs/training/`。这两个目录均在忽略规则中。
- 原数值归档字段包括 `x`、`y`、`fit`、`val`、`idx_{seed}_{b}`、`test`、`counts`、`target` 和 `day`。这里的 `y` 指细胞标签，导出的配对 JSON 中的 `y` 指历史样本标签。归档评分不能还原这些训练矩阵。
- 核查原始配对训练结果请用根目录说明的复算命令。重新拟合产生的新文件与归档评分隔离，避免将新结果覆盖原始论文记录。
