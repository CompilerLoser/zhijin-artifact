# 2026-12-10：作者决定、Gemini 评议与规划粒度讨论

## 材料性质

[Gemini 评议原文](2026-12-10-gemini-feedback.txt)按作者提供的附件逐字节保存。它是外部评议；其中的性能解释、预期收益与开工指令分别属于判断、假设与建议。已测结果仍以仓库的 RESULTS、STATUS 和原始实验记录为准。

本文记录作者本轮明确决定，并回答 FSDP 和规划粒度问题。作者关于 FSDP 的提问及下文实现建议尚不代表该能力已实现。本轮只保存材料和更新方向，没有启动新实验。

## 作者明确决定：当前阶段聚焦单 stage SPMD

作者原话：

> 先不要跑pp, 就先关注4卡，8卡，16卡SPMD并行，尽量用真实workload(选择有性能的)，可以通过减少层数来满足内存要求。

- 当前固定 `pp=1`，聚焦 4、8、16 卡 SPMD。暂停新增 PP、DP×PP 等流水线组合开发、调优与数值排查；既有结果保留。
- 优先保留模型有代表性的宽度、压缩通道、动态机制和真实输入分布，通过减少层数适配 40GB 显存。小尺寸配置继续用于必要的语义定位，正式性能结论来自代表性配置。
- 通过独立 calibration 选择有机制收益的设置，再用独立测量输入和必要的邻近设置检验。完整 LM step 包括真实 head、loss、反向和更新；单层或子图性能单独标注。
- 依次推进 4→8→16 卡。既有 16 卡失败发生在两个跨节点 8-rank 子组，尚不能推出单一 16-rank SPMD 域也失败；该域的必要通信检查随其实际实验进行。32/64 卡与 PP 留待后续阶段。

本决定优先于 COMPASS 中先前的 PP、混合 mesh 和 64 卡实施安排。当前论文技术内核保持。

## FSDP：建议加入参数状态策略，和激活布局联合选择

作者原话：

> 我们能不能把FSDP方案也放到搜索空间里？像auto-parallel一样。

**可以。建议纳入，但当前原型尚不支持。** 激活的 grouping/sharding 决定各卡处理哪些数据；FSDP 主要决定参数、梯度与优化器状态如何长期存放，以及计算时如何取得参数。

第一版保留两类状态策略即可：参数状态复制；参数/梯度/优化器状态分片，计算前 all-gather 所需参数、反向后 reduce-scatter 梯度。以固定参数组为单位选择，先固定组边界、物化生命周期和预取政策。是否保留前向后的完整参数可在有实际收益需求时增加为候选。

联合规划需要计入参数 all-gather、梯度 reduce-scatter、完整参数的临时驻留、优化器状态和通信 buffer。FSDP 本身不会消除激活显存或平衡动态组的负载。若与特征/张量并行组合，须明确每个 mesh 轴的职责和参数身份；同一份参数不能重复计算分片收益。

现有运行时采用分段本地 VJP、显式逆序通信和外层参数 SUM。接入时需让参数物化/释放跟随实际前反向顺序，替换相应的梯度归约，并保持全局 loss 归一化。尤其要处理空工作 rank 参加相同通信、共享参数、多消费者及梯度 SUM/平均约定；直接包一层 FSDP 并保留旧 all-reduce 会重复归约。

实现优先复用 PyTorch FSDP2 的成熟能力，但须先确认其模块生命周期与当前分段反向能衔接；必要时用薄适配显式安排物化和归约。无需为这个原型另造通用参数管理系统。

AutoParallel 确实在联合前反向图中规划参数与激活布局，其文档用“参数分片、matmul 前 all-gather”解释 FSDP 风格策略。因此可以借鉴同样的搜索表达。下列是 2026-12-10 查阅的在线文档，不代表服务器已安装版本的接口验证：

- [PyTorch FSDP2：fully_shard](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)
- [AutoParallel：入门与参数/激活分片](https://github.com/meta-pytorch/autoparallel/blob/main/docs/getting_started.md)
- [AutoParallel：策略选择与 FSDP 风格转换](https://github.com/meta-pytorch/autoparallel/blob/main/docs/how_autoparallel_chooses_a_strategy.md)

## PyTorch 上规划什么：目标粒度与当前实现

作者原话：

> 我其实一直不了解pytorch上的并行，它不像是xla上，图上算子（matmul, bmm,add）这些都很明确，我们这里规划的是啥？

**PyTorch 同样可以提供显式算子图。当前粒度偏粗是本原型的实现范围。** FX/ATen 图中可以出现 matmul、bmm、add 等操作，并为张量配置复制、分片或待归约的布局。AutoParallel 的文档就展示了联合前反向图及 `torch.ops.aten.mm.default` 的布局选择。

目前实际搜索如下：

| 路径 | 当前决策 | 尚未覆盖的范围 |
|---|---|---|
| DSK | 单 CSA 的 query row/replicated × 两条 compression 的 flat/grouped/feature；HCA 另选 | 普通层内部多为固定程序；多层按类型复用 Plan，没有整 LM 逐算子联合搜索 |
| H-Net | encoder/core/decoder 三块；core 可选 document/replicated/selected-row | core 内部旧规划未与三块规划嵌套成统一全图搜索 |
| BLT | encoder cross、global stack、decoder cross 三处布局联合选择 | 普通 byte 层等共同部分仍固定；目标主要为可变相位成本 |

因此，已有结果支持受限子图/计算块的自动联合选择。完整论文所需的统一扩展图搜索还需要补齐。模型适配层和共享取数运行时已有基础，但不能仅因接口名称相同，就把几套专用选择器视为一个统一规划器。

建议采用最小统一图和共同求解器：普通矩阵乘、归一化、注意力等只在存在有意义布局选择或转换的位置暴露策略；动态索引、Select、压缩及其 grouping 保留 CFP 关系语义。每个策略统一给出输入/输出布局、参数状态、执行成本、显存和配对反向。布局相容的连续本地算子可保持融合计算块，手写薄前端可以继续使用，不要求先完成通用 FX 捕获。

例如 `Y = XW`：按 token 行分 X、按输出特征分 W、按收缩维分 X/W 后归约，都是算子执行策略。FSDP 描述 W 在计算间隙如何存放及计算前如何物化；CFP grouping 描述动态成员如何组织、跨算子延续和转换。三者通过同一张图上的布局与生命周期发生联系。

## 对 Gemini 建议的独立判断与事实修正

- **代表性尺寸值得优先做。** “80% 的原因是太小”及“加宽后 grouped 会获胜”仍是未验证假设。DSK 当前路径先在源 owner 做公共投影，CSA 动态取数的 KV/gate 行宽为 `4D`；仅扩大原始 hidden width，并不按相同比例扩大这部分通信。应同时考察压缩通道、输入长度、访问重叠、偏斜与整体计算占比。
- **Feature 也有主机可见 split。** 当前 [dsk_projected.py](../../cfp/runtime/dsk_projected.py) 的 Feature 路径交换 counts，并调用 `.tolist()` 得到通信 split；原文“零主机同步”的描述不符合当前源码。
- **H-Net DDD 是 grouping 的一种有效策略。** DDD 相对 RRR 的收益可以作为已测机制证据；直接整文档 DP 是重要强参照。RRR 本身不足以代表所有合理 flat-only 方案，selected-row 的 Router/EMA 也仍使用文档组织，不能直接命名为完全关闭 grouping。
- **统一规划需要补，但保持薄实现。** 共享图、策略与求解约束直接服务论文机制；无需建通用 VM、全模型捕获框架或工业训练平台。
- **BF16 需针对目标配置验证。** 既有 FP32 小规模通过不能替代 BF16 证据，仓库已经保留 BF16 独立训练轨迹失败。采用有限的目标配置对齐即可，不扩大为无关全量回归。
- **Top-K 实测重排是可选校准方法。** 它不能保证最优候选一定入围，也不能保证测试分布不误选；若采用，记录规划/试跑开销，并保持 calibration 与最终测量分开。
- **BLT 替代 entropy 来源可以探索，但应说明差异。** 相同平均 patch 长度不能证明 patch 分布或工作负载等价；正式收益需要可信来源及实际输入依据。

外部基线和已有 PP 诊断的记录继续保留；Gemini 原文的后续任务不自动启动。当前明确采用的是上述 4/8/16 卡单 stage SPMD 范围，FSDP 与统一规划补齐方式是本轮给作者的技术建议。
