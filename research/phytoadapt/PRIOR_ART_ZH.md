# 架构与训练方法：经来源核对的比较

检索截止 2026-12-11。问题是哪些已有机制值得借鉴，以及本项目还必须证明什么。以下均链接原始论文或官方实现；预印本与同行评议论文分开标注。不存在“检索没有找到，所以必然首创”的推断。

| 工作 | 可核实的机制或对象 | 对 PhytoAdaptFM 的启发与创新边界 |
|---|---|---|
| [PlantCaduceus，PNAS 2025](https://doi.org/10.1073/pnas.2421738122)，[官方代码](https://github.com/plantcad/plantcad) | 植物基因组、单碱基编码、双向状态空间、反向互补建模与掩码学习 | 自建多物种序列预训练已有先例；不能以植物专用或跨物种本身作为新架构贡献 |
| [PlantCAD2，Cell Genomics 2026](https://doi.org/10.1016/j.xgen.2026.101329)，[官方说明](https://github.com/plantcad/plantcad/blob/main/docs/PlantCAD2-overview.md) | 65 个被子植物基因组；8,192 bp；序列预训练后进行功能任务适配 | 作为强植物基线；长输入和功能适配均不能单独声称原创 |
| [BOTANIC-1，2026 预印本](https://doi.org/10.64898/2026.09.04.749355)，[官方模型](https://huggingface.co/living-models/Botanic1-S) | 更大植物语料与长上下文训练 | 区分公开8 kb基础权重与论文中进一步长上下文训练；不能把它们的能力混称 |
| [NTv3，预印本](https://doi.org/10.64898/2025.12.22.695963)，[官方方法说明](https://github.com/instadeepai/nucleotide-transformer/blob/main/docs/nucleotide_transformer_v3.md) | U-Net 式压缩/恢复，序列自监督后进行跨物种功能轨道学习 | 多物种功能基础模型已是直接竞争方向，应比较迁移效率与功能任务，而非只比模型大小 |
| [Borzoi，Nature Genetics 2025](https://doi.org/10.1038/s41588-024-02053-6)，[代码](https://github.com/calico/borzoi) | 预测 RNA-seq 与其他功能轨道；长程序列编码与较细分辨率解码 | 借鉴实测调控监督和多层功能目标；固定实验轨道不是未见处理的响应外推 |
| [AlphaGenome，Nature 2026](https://doi.org/10.1038/s41586-025-10014-0)，[代码](https://github.com/google-deepmind/alphagenome_research) | 人/鼠长上下文、多模态调控输出、变异效应 | 为变异解释提供强方法参照；其公开模型不能未经验证直接视为植物模型 |
| [GET，Nature 2025](https://doi.org/10.1038/s41586-024-08391-z)，[代码](https://github.com/GET-Foundation/get_model) | motif 和可及性组成调控元件表示，学习表达 | 条件相关调控已有先例；必须说明推理能否获得目标状态的实测可及性 |
| [scooby，Nature Methods 2025](https://doi.org/10.1038/s41592-025-02854-5) | DNA 到单细胞分辨率的多模态预测 | 学习状态特异调控；计算条件表示时不能泄漏留出基因/区域的目标信号 |
| [Perceiver IO，ICLR 2022](https://arxiv.org/abs/2107.14795) | 潜在瓶颈与输入/输出查询，避免长输入全注意力 | 有限表示槽是已有方法；本项目要检验的是条件引导局部重新读取及其生物学任务收益 |
| [CisTransCell，2026 预印本](https://arxiv.org/abs/2606.13713) | 调控序列、编码功能与细胞上下文用于扰动预测 | DNA+蛋白+条件联合不是足够的首创点，需比较条件读取、监督约束及跨植物评估 |
| [植物转录胁迫预测，in silico Plants 2026](https://doi.org/10.1093/insilicoplants/diag012)，[代码](https://github.com/JordiAlonsoEsteve/Evaluating-predictive-modeling-of-transcriptional-stress-responses) | 拟南芥多处理的表达响应建模、CNN与AgroNT比较 | 条件头和变化量预测也已有先验，应增加跨来源、跨条件和遗传实验验证 |
| [扰动预测基准研究，Nature Methods 2025](https://doi.org/10.1038/s41592-025-02772-6) | 比较复杂深度模型与简单线性基线 | 增加参数前必须检验任务信号和基线；需要评价变化量，而不只评价背景表达 |

## 三个可证伪的研究假设

1. **条件读取假设**：在相同数据、参数与训练预算下，处理相关的序列重新读取优于“静态向量+条件头”。以留来源/留条件响应指标检验；无提升则不保留相应架构创新主张。
2. **响应迁移假设**：配对实验的差分预训练比仅序列掩码预训练更能支持未见物种功能候选排序。功能测试只用功能证据；不能靠训练/测试重复证明迁移。
3. **交互可用性假设**：模型能预测变异或干预在胁迫与对照之间的效应差，而非只知道该基因与逆境有关。必须有真实匹配实验，普通 DEG 不能替代。

## 最小决定性实验

同一条主线至少需要：一个具有重复和多个强度/时间的调控训练资源；一个完全留出的研究验证条件变化；两个项目未见作物的功能测试；一个有真实变异/干预效果的验证集。扩展物种数和参数量必须与这些实验配套。不能在条件监督尚未训练时，仅凭掩码损失下降宣称任务创新成功。
