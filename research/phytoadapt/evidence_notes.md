# 两篇论文的功能证据核查

核查日期：2026-12-11。仅覆盖指定的两篇论文。核查材料为出版社全文、方法、主图/扩展图图注、PK1 补充 PDF，以及已暂存的原始工作表；不是根据摘要猜测。JSON 是证据档案，**所有记录均不自动准入训练**。

## 1. 极端环境来源转基因

原文：[An extremophile transgene improves drought resistance and yield in cereals](https://www.nature.com/articles/s41586-026-11151-w)，DOI `10.1038/s41586-026-11151-w`。

**转入三个作物的是同一个基因**：`EpTFIIAγ / EPUS02736`，来自地衣形成真菌 *Endocarpon pusillum* 的菌体共生组分，不是三个宿主各自的内源基因，也不是三个不同供体基因。论文另有内源小麦基因的独立干预，不能因此把整篇论文也说成“只测试一个基因”。供体及小麦 ID 直接见 Data availability；拟南芥及水稻/玉米同源物 ID 见系统发育/结构预测方法。

| 基因、宿主与干预 | 实际处理与终点 | 可支持的结论及定位 |
|---|---|---|
| `EPUS02736`；小麦 Fielder、XN979、XN511、JM22、XZ9104，各自独立转基因株系 | 约 30 日苗，断水约 20 日至土壤体积含水量约 3%，维持 5 日，复水 3 日；存活率 | 五背景均有抗旱正证据；Fig. 1f-j。Ubiquitin 启动子，比较各自品种对照，不跨品种混用对照。 |
| 同一供体基因；上述小麦背景 | 杨凌 2023-2025，充分灌溉或初始灌溉后约为对照 30% 的灌水量；**小区产量** | 两条件均增产，文中范围分别为 7.9-13.5% / 19.4-32.8%；Fig. 1k-n、Supplementary Tables 1-3。Fig. 1m,n 的 n=4 是小区，不是单株。 |
| 同一供体基因；小麦 Fielder | 三叶期 42°C、36 h，23°C 恢复 4 日；存活、电解质渗漏、Fv/Fm | 耐热正证据；Extended Data Fig. 2a-d。**不能据此给水稻和玉米加耐热标签。** |
| 同一供体基因；水稻 Nipponbare，TL9/TL16/TL25 | CaMV 35S 驱动；幼苗断水约 21 日至约 3% 土壤含水量，再维持 5 日，复水 3 日；存活率 | 抗旱正证据；Fig. 5a,c,d。 |
| 同一供体基因；水稻上述株系 | 汉中 2023/2024，充分灌溉与孕穗期排水/停灌；**单株产量** | 两条件均提高；Fig. 5g、Extended Data Fig. 12c,e。固定干旱天数未给出，不能自行填值；方法以持续叶卷曲判据决定复水。 |
| 同一供体基因；玉米 B73 自交系，TL23/TL41/TL43 | 玉米 Ubiquitin 驱动；三叶期断水约 20 日、复水 7 日；存活率 | 抗旱正证据；Fig. 5b,e,f。不是商业杂交种验证。 |
| 同一供体基因；玉米 B73 | 张掖 2023、昌吉 2024、阿克苏 2025；V5 至吐丝完成限水，约对照 40% 灌水量；**单株产量** | 限水下增产；Fig. 5h、Extended Data Fig. 12d,f,g。充分灌溉下存在正文与逐株系源表的冲突，见下表，不能统一标阴性。 |
| 同一供体基因；拟南芥 Col-0，TL1-TL3 | CaMV 35S 驱动；盆栽断水 14 日、复水 3 日；存活率 | 正证据；Fig. 1e。另在酵母 `Δhog1`、0.75 M 山梨醇条件下改善生长，Fig. 1c,d；不是作物田间重复。 |
| `AtTFIIAγ / AT4G24440`；Col-0 原生基因过表达 | 干旱后复水；图中量化的是鲜重 | 未见相应抗旱改善；Extended Data Fig. 1a-c。此处不能把鲜重误写成存活率。 |
| `TaTFIIAγ / TraesCS1D02G024600`；Fielder 原生基因过表达 | 同小麦幼苗干旱方案；存活率 | 条件特异性未改善；Extended Data Fig. 1d-f。两种植物同源物在酵母渗透胁迫救援中也未见明显作用，Fig. 1c。 |
| `EPUS02736` 的 ΔIDR 构建体；Fielder | 干旱后复水 3 日；存活率 | 删除构建体未保留完整蛋白的改善作用；Extended Data Fig. 6k-m。它是**同一基因的构建体变体**，不是另一条“非胁迫基因”。 |

### 玉米充分灌溉：不能照抄正文的统一阴性

正文 Results/Discussion 将玉米粒数、单株产量和百粒重的改善限定在缺水条件。但出版社 [Fig. 5 源工作表](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11151-w/MediaObjects/41586_2026_11151_MOESM25_ESM.xlsx) 的 `Fig. 5h`，对昌吉 2024 **充分灌溉** 的逐株系比较给出：

| 终点 | TL23 对 B73 | TL41 对 B73 | TL43 对 B73 |
|---|---:|---:|---:|
| 每穗粒数 | P=0.955933，ns | P=0.497803，ns | P=0.643282，ns |
| 单株产量 | P=0.238578，ns | P=0.155464，ns | **P=0.00195357，增高，\*\*** |
| 百粒重 | **P=0.00215952，增高，\*\*** | P=0.462410，ns | **P=0.0195663，增高，\*** |

定位：P 值分别在 `N8:N10`、`N14:N16`、`N20:N22`，比较说明在同列组 `K:O`；并非误把旁边的株高原始值当成产量。原始单株产量在 `B57:E72`，百粒重在 `B78:E95`。本次重新读取的出版社工作表与暂存文件 SHA256 完全一致。JSON 保留逐比较记录和 `conflicting_primary_annotations`，不擅自改成全阳性/全阴性。以上是源表 P 值，不是本次重算的检验。

### 另有直接干预的内源小麦基因

| 基因和原文明确 ID | 直接干预及实际功能范围 | 定位 |
|---|---|---|
| `TaDREB1C / TraesCS7D02G052500` | Fielder 过表达，提高干旱存活并改变气孔/失水指标；充分供水下生育期未见变化，仅为该终点的条件特异性零结果 | Extended Data Fig. 9a-j |
| `TaCOG1 / TraesCS3D02G271300` | Fielder 过表达，**充分供水**下光合、干物质及产量改善；不是其自身抗旱存活的独立证据 | Extended Data Fig. 9k-p |
| `TaCIN2 / TraesCS2B02G311900` | Fielder 过表达，**充分供水**下灌浆、粒形及产量改善；不能继承上游供体基因的抗旱标签 | Extended Data Fig. 9q-v |
| `TaWRKY46 / TraesCS7A02G338500` | 单独过表达提高干旱存活；独立 CRISPR 突变降低存活 | Extended Data Fig. 11a,e,g-j |
| `TaARF6 / TraesCS5B02G039800` | 单独过表达提高干旱存活；独立 CRISPR 突变降低存活 | Extended Data Fig. 11c,f,g-j |
| `TaAKS1 / TraesCS7A02G435800` | 单独过表达提高干旱存活 | Extended Data Fig. 11b,g,h |
| `TaVOZ1 / TraesCS3A02G291900` | 单独过表达提高干旱存活 | Extended Data Fig. 11d,g,h |

最后四个基因分别与 EpTFIIAγ 杂交形成四种双转基因组合。Extended Data Fig. 11k,l 为干旱表型和**地上部鲜重**；不能当成四基因同时过表达，也不能把鲜重当存活率，或未经交互项检验就编码“协同效应”。六倍体小麦的额外同源拷贝编辑范围未在本档案重建，不推断额外 A/B/D ID。

`TaVND7、TaFBH4、TaMYBR1、TaSWEET4、TaSWEET12、TaCol-B5、TaYCF9、TaCP47、TaGAPC1` 的原文明示 ID 已保存在 JSON，但其表达/启动子结合/报告实验不能替代自身整株干预。水稻 `LOC_Os01g73890` 和玉米 `Zm00001eb356100` 是内源同源物比较，不是被转入的 `EPUS02736`。供体 RNA-seq 候选集、25 个候选转录因子和作物 DEGs 均不批量升级为功能基因。

## 2. 水稻 PK1 与耐热

原文：[Reciprocal control of metabolic and chromatin regulators improves rice tolerance to heat](https://www.nature.com/articles/s41467-025-66406-3)，DOI `10.1038/s41467-025-66406-3`。

**PK1 的明确 ID 是 `LOC_Os11g05110`，不是 `LOC_Os11g10980`，后者是 PK5。** ID 来自正文首节和 Methods: Accession numbers。新转基因背景为粳稻 Zhonghua11（ZH11）；旧有 pk2 材料的具体品种未独立确认，JSON 不直接套用此默认值。

共同实验框架：14 日苗；胁迫结束后 25°C 恢复 7 日；终点为存活率。图注报告 3 个生物重复、每重复 40 株；源表给的是重复级百分比，不宜反推完整个体二项计数。下列 P 值均为作者源表的双侧 t 检验。

| 基因/干预 | 条件 | 结论与源表 P 值 | 定位 |
|---|---|---|---|
| PK1，`pk1#1/#2` CRISPR 敲除 | 42°C **4 日** | 存活下降，支持 PK1 正向耐热功能；P=0.0053 / 0.0375 | Fig. 1a；`Fig.1!I7,Q7` |
| PK1，`Comp#1/#2` 原生启动子互补 | 42°C **4 日** | 恢复到 WT 样表型；对 WT P=0.4321 / 0.5544。**互补后的 ns 不是基因功能阴性** | Fig. 1b；`Fig.1!I19,Q19` |
| PK1，`OXPK1#1/#2` 过表达 | 42°C **6 日** | 存活提高；P=0.0031 / 0.0149 | Fig. 1c；`Fig.1!I31,Q31` |
| PK1，`pk1#1/#2` 敲除 | 4°C、4 日 | 存活未检出差异；P=0.5973 / 0.9321 | Supplementary Fig. 2a；`Supplementary Fig.2!J6,S6` |
| 同上 | 180 mM NaCl、4 日 | 存活未检出差异；P=0.2893 / 0.8368 | Supplementary Fig. 2b；`J17,S17` |
| 同上 | 20% PEG6000、4 日 | 存活未检出差异；P=0.0697 / 0.2046；不是土壤或田间干旱阴性 | Supplementary Fig. 2c；`J28,S28` |
| `PK2 / LOC_Os07g08340`，原文另明确写 `Os07g0181000`；pk2 突变 | 42°C、4 日 | 存活未检出差异；P=0.8771 | Supplementary Fig. 2d；`J39` |
| `GCN5 / LOC_Os10g28040`；RNAi，**不是 KO** | 42°C、4 日 | 存活下降；P=0.0017，支持正向耐热作用 | Supplementary Fig. 8a；`Supplementary Fig.8!I7` |
| `ADA2`；ada2 突变；**ID=null** | 42°C、4 日 | 存活未检出差异；P=0.6723。ID 尚未在已核查材料中确认，不能准入 | Supplementary Fig. 8b；`Supplementary Fig.8!I19` |

处理天数已直接检查 [Fig. 1 图内标注](https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fs41467-025-66406-3/MediaObjects/41467_2025_66406_Fig1_HTML.png)：a/b 为 4 d，c 为 6 d。总图注写“4 或 6 日”，不能把所有组都赋成 4 日。Supplementary Fig. 2 与 Fig. 8 的图注另明确了相应 4 日处理。

### 不能升级成额外整株功能证据的内容

- PK1 核富集、丙酮酸/乙酰辅酶 A、H3T11p、GCN5 磷酸化和 H3K9ac 是机制读出，常用的是 **4 h** 热处理，不是 4/6 日存活实验的额外重复。Fig. 1d-g、Figs. 2-8。
- `PK1 K297R/K385R/K503R/3KR`、`GCN5 T271A` 有位点/酶活实验；未核实相应构建体的整株耐热存活实验，不能标成耐热阳性或阴性。GCN5 标记过表达株用于机制实验，也不能直接赋予“过表达提高耐热”的观察结论。Fig. 5c、Fig. 7c-f、Supplementary Fig. 7。
- `HsfA2e / LOC_Os03g58160`、`TAP / LOC_Os02g18370`、`mtHsp70 / LOC_Os02g53420`、`ST1 / LOC_Os04g45480` 是表达/染色质读出，不是本篇对这些基因各自做过耐热干预。
- **`OsP1 / LOC_Os03g19120` 的描述存在不一致**：正文将其与热诱导标记一并描述，但 [Supplementary Information](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-66406-3/MediaObjects/41467_2025_66406_MOESM1_ESM.pdf) 第 10 页、Supplementary Fig. 8c 图注明确将其作为阴性对照。保留这一对照身份，不把它变成功能耐热基因，也不把“读出阴性对照”变成“整株非胁迫基因”。
- Fig. 3b 中 `pk2-1/pk2-2` 是两批样本，不能当成两个独立突变等位基因。GCN5 RNAi 存活图未明确对应哪个编号，保留 null；ADA2 ID 不从同名同源物或第三篇论文补猜。
- PK1 敲除另有株高、结实率和种子表型，Supplementary Fig. 1e-i。低温/盐/PEG 的零结果不意味着没有正常生长功能。热诱导的转录变化也不能推翻这些具体存活零结果，或证明广谱抗逆。

## 两项关键风险

1. **实体与证据层级混淆**：把一个外源基因在三个宿主中的结果扩成三个基因，把候选 DEG、同源物、启动子靶标、蛋白突变体或分子标记当成独立功能验证，会系统性放大正样本。这里按供体基因、宿主、构建体、处理和终点分别记录，所有数据仍处于证据审查状态。
2. **零结果与协议被压平**：ns 不等于等效、更不等于“普遍非胁迫”；互补恢复 WT 也不能当阴性。必须保留剂量、时长、恢复期和品系，尤其 PK1 的 4 日/6 日差别，以及玉米充分灌溉的逐株系结果与正文冲突。当前材料不支持将其机械压成统一二元标签。

## 本地证据与可追溯性

- `research/data/public/nature2026_extremophile_field/field_traits.zip`：小麦 Supplementary Tables 1-6 源表，仅读取 ZIP 内工作簿。
- `research/data/public/nature2026_extremophile_field/rice_maize.xlsx`：Fig. 5d/f/g/h；已与出版社文件逐字节 SHA256 对照一致。
- `research/data/public/rice2025_pk1/source_data.xlsx`：仅读取已暂存文件，没有重新下载这份超过 10 MB 的源表。

三份暂存源文件的 SHA256、DOI、出版社 URL、具体图号/表格单元格均记录在 `functional_evidence_review.json`。在线补查只在内存中读取，单次文件均小于 10 MB。未修改核心代码、数据准入清单或 GPU 任务。
