# 数据版本和列定义

数据来自 [Mesbah Lab, UC Berkeley](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics/tree/f19b7965c914e1f59631f902e3a2bccfbd16080c)，锁定到 `f19b7965c914e1f59631f902e3a2bccfbd16080c`。原仓库未见明确的再分发许可，因此本项目不附原始 CSV、原始 notebook 或逐行拟合标签。运行 `python -m src.fetch` 直接向作者仓库请求以下四份原件，逐份核对 [SHA-256](../src/fetch.py)。已有同名文件校验失败时停止，不覆盖。

| 文件 | 行 × 列 | 用法 |
|---|---:|---|
| `dat_train.csv` | 1258 × 56 | 去除重复光谱后做五折工况验证和最终拟合 |
| `dat_test.csv` | 301 × 56 | 排除光谱与训练集重合的 103 条，保留 198 条 |
| `dat_test_dsep.csv` | 165 × 58 | 喷口与基底间距变化 |
| `dat_test_o2.csv` | 134 × 57 | 氧气掺量变化 |

文件均无表头。按作者仓库的 [README](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics/blob/f19b7965c914e1f59631f902e3a2bccfbd16080c/README.md) 和[温度预测 notebook](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics/blob/f19b7965c914e1f59631f902e3a2bccfbd16080c/Temperature_Prediction_from_OES.ipynb) 核对列位置，下表从 1 开始编号。

| 列 | 含义 | 参与预测 |
|---|---|---|
| 1–51 | 氮分子第二正带发射光谱，各谱峰值归一化为 1 | 唯一输入 |
| 52–53 | 功率、氦气流量 | 仅用于工况分组 |
| 54–55 | 拟合转动温度、振动温度，单位 K | 双输出监督标签 |
| 56 | 基底类别 | 仅用于工况分组 |
| 57 及以后 | 特定实验附加字段 | 不使用 |

[原始论文](https://static1.squarespace.com/static/5d4488dc0d24df0001719b1f/t/5d7002bc676c0100016ba6ac/1567621823371/IEEE_Plasma_2019_1.pdf#page=5)第 5 页（印刷页 601，§IV-A、图 2–3）说明研究采用 365–385 nm 范围内的氮气发射，温度来自 Massive OES 合成谱拟合。文中报告 1500 份样本并按 80/20 划分。当前仓库两份主文件共 1559 行，原 notebook 还采用默认表头推断。本项目按实际无表头文件读入，独立处理重叠和分组，不将数值与论文中的分数直接比较。未取得完整通道标定表，因此演示采用通道序号。

同谱判据是原文件前 51 项解析为浮点数后逐项完全相同。训练文件中有 4 个额外重复行，保留每个向量第一次出现的记录。测试文件 103 条与训练同谱，只有 2 条所有字段都相同。单纯按整行判等会遗漏大量重复输入。最终 198 条中有 156 条工况组合仍在训练中出现，其余 42 条为未见组合。无法仅凭这些表排除近邻光谱相关或同一实验过程中的时间相关。间距和掺氧文件仅用于单独考察分布变化。

项目未使用 `dat_test_pull.csv`。该文件中两个温度列全为零，没有可用于该回归任务的有效标签。

## 独立的 COST 光谱派生表

[cost.csv](cost.csv) 由 Brayden Myers 的 [Zenodo 10694309](https://doi.org/10.5281/zenodo.10694309) 转换，沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。从文件名提取扫描类型、掺量百分数、功率和重复编号。原始强度在两个波段做梯形积分，365–385 nm 等宽分成 51 箱取均值。把两个原始 ZIP 放入 inputs 目录后运行 `python -m src.prepare_cost inputs --out build/cost.csv`。转换器先核对两份 SHA-256。[来源、工况和可比性](../docs/external_sources.md)
