# 独立光谱来源与可验证范围

**COST 射流数据可用于检验工况变化下的光谱回归。** Brayden Myers 在 Zenodo 发布的 129 条实测谱带有掺氮量和耗散功率，未附逐谱转动、振动温度对。原研究用 He/N₂ 射流的发射谱估计氦亚稳态密度。[数据集与许可](https://doi.org/10.5281/zenodo.10694309) · [Myers 等，J. Appl. Phys. 136, 043305 (2024)](https://doi.org/10.1063/5.0218352)

## 文件核验

以下数量按两个压缩包中的实际文件统计。已按 [Zenodo 记录](https://zenodo.org/api/records/10694309) 核对原件校验值，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。引用时注明数据作者 Brayden Myers、数据 DOI、许可及所做变换。

| 原件 | 实测谱 | 文件名中的工况 | SHA-256 |
|---|---:|---|---|
| [Admixture sweep.zip](https://zenodo.org/api/records/10694309/files/Admixture%20sweep.zip/content) | 63 | 固定 0.75 W，掺氮量从 0.00% 到 0.20%，每隔 0.01 个百分点一档，共 21 档，每档 3 条 | `f4912d748b0ead2f0c68e1f3c5a40db44cedb5bc16dfb1feece9aa63f2ef072f` |
| [Power sweep.zip](https://zenodo.org/api/records/10694309/files/Power%20sweep.zip/content) | 66 | 掺氮量 0.00%、0.05%、0.10%、0.15%、0.20%，功率从 0.25 W 起每档增加 0.25 W，共 22 个组合，每个组合 3 条 | `273ad5671bc65d4ac8d6cbd4a0dbd01411b4ffb6e500fd5dc5d99cc11d5fd7bd` |

例如 `0.05_ N2 0.25 W 1.spa` 表示掺氮 0.05%、耗散功率 0.25 W、第 1 次记录。仅前两个掺氮档有 1.25 W 数据。作者解释，掺氮量达到 0.10% 时，放电在升至 1.25 W 前就会进入收缩模式。[Myers 博士论文 §5.2.2、图 5.4，印刷页 71–73](https://repository.lib.ncsu.edu/bitstreams/4731537a-c751-4472-89f0-7d8217fc241c/download)

按[作者的说明](https://zenodo.org/api/records/10694309/files/README.txt/content)，仪器为 ESA 4000 中阶梯光栅光谱仪。逐文件跳过一行表头，按空白符读取波长和强度两列。实测 129 条共用同一严格递增的波长网格，每条 57,485 点，范围 200.003–869.990 nm。选取 365–385 nm 后各有 2,085 点，所有强度均为有限正值。全谱数值矩阵与该波段按单谱峰值归一化后的向量分别逐项查重，均得到 129 个不同样本。原件未注明强度的绝对单位，带外可见负读数。

## 分组与解释

- **按工况隔离。** 两个压缩包共享 0.75 W 下的 5 个掺氮档。若用掺氮扫描训练、用功率扫描检验跨功率泛化，应从后者排除这 15 条，余下 51 条对应 17 个新工况。重复测量应同组，掺氮量的绝对误差用百分点报告。[两包原件](https://zenodo.org/records/10694309) · [评分约定](transfer_protocol.md)
- **保留物理参照。** 作者用 333–338 nm 的 N₂(C–B) 积分除以 390–392 nm 的 N₂⁺(B–X) 积分。直接对文件读数求比只能作为谱形特征。复算论文中的绝对密度还需要辐射标定和碰撞辐射模型。[博士论文式 (5.1)](https://repository.lib.ncsu.edu/bitstreams/4731537a-c751-4472-89f0-7d8217fc241c/download) · [数据说明](https://zenodo.org/api/records/10694309/files/README.txt/content)
- **温度验证仍缺资料。** 两个实验的作者、装置和采集方案不同。[原项目](../data/README.md)只有 365–385 nm 的 51 个输入通道，缺少逐通道波长标定。等宽分箱不能证明两台仪器的通道响应一致，也无法据此逐行核对原始采集是否重合。[Myers 博士论文 §5.2.1、图 5.2](https://repository.lib.ncsu.edu/bitstreams/4731537a-c751-4472-89f0-7d8217fc241c/download)报告了特定工况三条谱的 360 K 转动温度拟合值。它不能充当全部样本的标签，亦无配对的振动温度。因此这组实验不提供跨装置双温度 MAE。
