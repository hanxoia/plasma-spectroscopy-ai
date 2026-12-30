# N₂ 发射光谱 · 转动温度和振动温度回归

**[迁移验证实验台](https://hanxoia.github.io/plasma-spectroscopy-ai/transfer/)** · [算法推导与面试追问](docs/transfer_notes.md) · [评分约定](docs/transfer_protocol.md) · [逐项结果](docs/transfer/)

新增独立来源的 129 条光谱。用同一对谱带做对照，同功率留档时求比更好，跨功率时两带积分的 MAE 更低。另对原双温度任务复算固定复核预算。

**[算法实验室](https://hanxoia.github.io/plasma-spectroscopy-ai/study/)** · [推导与面试实验](docs/defense.md) · [结果表](docs/study/)

在 198 条光谱中等额复核 39 条，单通道规则捕获 33 条超带，联合距离捕获 32 条。将输入右移一个通道，原谱岭回归的振动温度 MAE 从 106.40 升至 310.10 K。可切换扰动、特征和复核预算。

Predict two fitted temperatures from 51 nitrogen emission channels. Compare linear, tree and neural regressors under grouped validation, exact spectral deduplication and distribution shifts.

**[在线交互演示](https://hanxoia.github.io/plasma-spectroscopy-ai/)** · [数据版本与列定义](data/README.md) · [评估指标表](docs/metrics.csv) · [复核实验](docs/screening.csv) · [复现实验](#复现实验)

在冷大气压等离子体射流实验中，研究者用光谱拟合估计转动温度和振动温度。这个项目检验能否用轻量回归模型近似这一步，以及改变喷口间距或氧气掺量后误差如何变化。两个预测目标均为 **Massive OES 拟合值**，单位 K。没有独立温度计数据，无法由此判断真实温度的绝对准确度。

**如果只能自动处理部分光谱，哪些需要人工复核？** 以工况分组校准谱形距离。主测试 198 条中，P90 规则保留 124 条，转动与振动温度 MAE 分别为 16.28 和 60.64 K。未见工况的 42 条中却只保留了 1 条，两项拟合值都在经验误差带之外。保留率与误差必须同时报告。

![联合谱形 P90 规则在五个子集上的保留数量与两种温度的经验覆盖率](docs/screening.png)

*左列给出保留数和总数。右两列只评估保留样本。已见与未见两行合起来构成主测试，虚线为训练折外 90% 参考水平。*

在演示页切换评估组、目标和模型，检查大误差所在方向。下半页可以单独改变一个平均谱通道的强度，浏览器会归一化新谱并调用实际训练出的岭回归系数。交互部分无需上传数据，下载仓库后也能直接打开 [docs/index.html](docs/index.html)。

## 先查重，再比较模型

原始训练表有 1,258 行，按 51 个输入通道完全一致的标准保留首条，得到 1,254 条光谱。原始测试表 301 条中有 **103 条与训练同谱**，其中只有 2 条在所有字段上完全相同。模型能看到的是光谱，因此按输入去重，即使标签或基底字段不同也排除。

| 评估范围 | 光谱数 | 核验问题 |
|---|---:|---|
| 分组验证 | 1,254 | 37 组功率、氦气流量、基底组合做五折验证，同组不跨折 |
| 主测试 | 198 | 移除同谱后，模型能否近似拟合温度？其中 42 条属于训练未见的工况组合 |
| 间距变化 | 165 | 预测对喷口与基底距离变化是否稳定？ |
| 掺氧变化 | 134 | 在不同氧气掺量下，两种温度会出现何种偏差？ |

输入只有原表前 51 个数值。每次只在本折训练行上拟合光谱和双目标标准化器，再把预测变回 K。元数据仅用于审计和分组。五个固定方案分别为训练均值、岭回归、随机森林、小型多层感知机和一维卷积网络，未按主测试分数重新调参。

## 预测前复核与误差带

1. **只用训练数据定阈值。** 按 37 个工况组合分五折。每折在拟合部分标准化光谱，估计 51 通道协方差，对角加 0.01 后求逆，计算验证谱到训练中心的马氏距离。合并 1,254 个折外距离取经验分位数。P90 阈值为 9.8274，完整训练集重拟合距离模型与岭回归。
2. **单独校准两个目标。** 对每个温度取训练折外绝对误差的 90% 分位数，得到固定半宽 31.70 K 与 105.10 K。下表报告保留样本的实际覆盖比例，两列各自计算。没有联合覆盖或跨工况保证。
3. **控制复核量。** 除逐通道越界和四档固定阈值外，在每个评估子集内另按联合距离或最大单通道标准化偏差排序，两者均复核前 20%（向下取整，同分按原顺序）。这两行只用于批量比较，单谱接口使用固定阈值。

| 主测试策略 | 保留 / 总数 | 转动 MAE (K) | 振动 MAE (K) | 转动覆盖 | 振动覆盖 |
|---|---:|---:|---:|---:|---:|
| 全部保留 | 198 / 198 | 24.45 | 106.40 | 74.24% | 71.21% |
| 单列训练范围 | 151 / 198 | 19.83 | 75.31 | 80.79% | 78.15% |
| 联合 P90 | 124 / 198 | 16.28 | 60.64 | 89.52% | 88.71% |
| 等额 · 单通道 | 159 / 198 | 18.80 | 71.61 | 83.02% | 81.76% |
| 等额 · 联合 | 159 / 198 | 18.86 | 71.50 | 83.02% | 80.50% |

相同预算下，两种排序各有一项 MAE 略低。保留样本变化足以影响平均误差，不能把筛选后的低 MAE 当成回归器本身的提升。间距组 P90 保留 118/165，覆盖率仅为 75.42% 和 73.73%。[完整 40 行复核表](docs/screening.csv) · [规则实现](src/screening.py) · [独立构造的测试](tests/test_screening.py)

## 实验结果

![不同光谱条件下两类温度的平均绝对误差](docs/comparison.png)

以下为平均绝对误差（MAE，K）。每格分别列出转动温度与振动温度的误差，数值越小越好。

| 模型 | 分组验证 | 主测试 | 间距变化 | 掺氧变化 |
|---|---:|---:|---:|---:|
| 训练均值 | 42.55 / 243.14 | 65.10 / 252.69 | 56.44 / 403.29 | 16.23 / 109.13 |
| 岭回归 | **14.36 / 48.16** | 24.45 / 106.40 | **31.55 / 101.40** | **10.20 / 31.68** |
| 随机森林 | 14.44 / 54.87 | **22.64 / 94.44** | 44.16 / 195.31 | 19.40 / 92.58 |
| MLP | 14.57 / 51.74 | 26.91 / 97.50 | 43.05 / 115.82 | 11.24 / 62.19 |
| 1D CNN | 14.71 / 55.28 | 24.52 / 94.78 | 37.92 / 105.38 | 13.18 / 52.40 |

**主测试与跨条件表现不同。** 随机森林在主测试中两项 MAE 均最低，但平均数掩盖了个别大误差。原测试表第 233 行的振动温度偏差达到 920.7 K。1D CNN 的振动温度 MAE 仅比森林高 0.34 K，RMSE 却略低（154.33 对 156.27 K）。本次只固定一个随机种子，不能据此断言两者存在稳定差距。

**间距变化组暴露了外推问题。** 该组转动温度拟合值最高为 833.71 K，训练文件上限为 603.50 K。回归树叶节点的预测是训练目标均值，森林无法超出训练目标范围。间距组第 78 行的森林转动温度误差达到 317.9 K。岭回归在间距和掺氧两组上的 MAE 均最低，但仍有明显偏差。复测时可先隔离超出训练目标范围的样本，分别核查误差分布与谱拟合质量。

完整结果列出 MAE、RMSE、绝对误差 P95、最大误差、平均有符号误差及 R²。[最差样本索引](docs/worst.csv)可回查原始文件，行号从 1 开始。两个目标分别计算，避免量级较高的振动温度掩盖另一任务。

## 复现实验

以下命令在 Python 3.12 环境中执行。Windows 可用 `py -3.12 -m venv .venv` 创建环境，随后在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`。Linux 在第一步使用 `python3.12 -m venv .venv` 并运行 `source .venv/bin/activate`。

```bash
git clone https://github.com/hanxoia/plasma-spectroscopy-ai.git
cd plasma-spectroscopy-ai
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.fetch
python -m src.run
python -m src.run --holdout
```

- 测试使用本地构造的确定性光谱验证切分、泄漏防护、模型形状、网页导出和预测接口。正式评分只用作者实验表。
- [获取脚本](src/fetch.py)固定原仓库版本并核对四份文件的 SHA-256。下载后所有训练与预测均可离线执行。
- 默认执行五折分组评估，输出至 `build/dev`。加 `--holdout` 会在所有训练谱上重训，再评估三个独立文件，写出 `build/release`。两条命令均支持 `--out` 和 `--data`。逐行预测仅保存在本地。
- 查看 `audit.json`、`metrics.csv` 和 `worst.csv`。完整评估另有 `comparison.png`、`screening.csv`、`screening.png` 和 `index.html`。结果可对照 [docs](docs) 下的发布版本。
- [网络结构与参数](src/models.py)固定 CPU、种子 421、50 轮、批量 128、AdamW。两层卷积核长度为 5、3，平均池化后接全连接头。岭回归的正则化系数为 10，森林含 120 棵树。不同平台的数值实现可能引起小幅差异。

## 预测自己的光谱

```bash
python -m src.predict --model ridge --row 1 --out build/replay.csv
python -m src.predict --model cnn --input new.csv --out build/new_predictions.csv
```

第一行回放去重后主测试的第一条，对应原测试表第 103 行。第二行要求自行提供 `new.csv`，每行是同一仪器通道顺序的 51 个有限读数，无表头、无标签，最大值归一化为 1。模型选项为 `mean`、`ridge`、`forest`、`mlp`、`cnn`。命令从本地训练表重新拟合所选模型并输出 `source_row, model, Trot_K, Tvib_K`。已有输出文件不会被覆盖。

附带复核建议时使用岭回归，并选择 `--screen 80`、`90`、`95` 或 `99`。输出保留每条预测，另给出 `decision`（keep / review）、联合距离、阈值、越界通道数及两个温度的经验上下界。

```bash
python -m src.predict --model ridge --row 1 --screen 90 --out build/checked.csv
```

示例对应测试原表第 103 行，距离约 4.031，低于 P90，输出 keep。复核标记仅用于分配检查顺序，不能代替独立诊断。

## 来源与适用范围

Dogan Gidon, Xuekai Pei, Angelo D. Bonzanini, David B. Graves, Ali Mesbah (2019). [Machine Learning for Real-Time Diagnostics of Cold Atmospheric Plasma Sources](https://static1.squarespace.com/static/5d4488dc0d24df0001719b1f/t/5d7002bc676c0100016ba6ac/1567621823371/IEEE_Plasma_2019_1.pdf#page=5), §IV-A. [Mesbah Lab 原始数据与 notebook](https://github.com/Mesbah-Lab-UCB/Machine-Learning-for-Plasma-Diagnostics)。

原实验与拟合由数据作者完成。本项目在 AI 辅助下独立实现查重、模型训练、外部条件对照、测试和演示。以上误差来自指定数据表的离线复算。跨实验装置、跨光谱仪标定、实时采集性能与对物理温度的绝对误差均未验证。
