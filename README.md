# CFP research artifact — 2026-12-10 review snapshot

本仓库供阅读当前 CFP 代码、设计与实验依据。证据截止北京时间 **2026-12-10 11:15**，对应一次约七小时的原型开发。目标是尽快完成论文实验；当前工作集中于 grouping、sharding 与转换的联合选择，以及动态成员下的前向和配对反向执行。

**当前结论：三个模型的缩小研究配置已有训练路径和受限自动规划；BLT 的同调用映射复用在一次配对消融中降低完整 step 耗时约 12%–14%。完整 CFP 相对合理优化的基线，尚未取得稳定的端到端优势。** 原始负结果、未通过的配置和成本误判均保留。

**最新方向（同日收到评议后）：** 当前聚焦 `pp=1` 的 **4/8/16 卡 SPMD**，采用代表性宽度与真实输入，优先减少层数适配显存；PP 及其组合顺延。已保存 [Gemini 评议原文](docs/reviews/2026-12-10-gemini-feedback.txt)和[作者决定、FSDP 与规划粒度讨论](docs/reviews/2026-12-10-author-direction.md)。后者区分明确决定、技术建议和事实修正；本次更新没有新增实验，以下结果仍对应 11:15 的证据截止时间。

## 给 Gemini / 评议者的阅读顺序

1. [工作总览与研究判断](docs/REVIEW_BRIEF.md)：本轮做了什么、目前能说明什么、希望评议哪些问题。
2. [架构与实现范围](docs/IMPLEMENTATION.md)：论文目标与实际源码逐项对应，区分自动分析、模型适配和手工执行脚本。
3. [实验结果与比较口径](docs/RESULTS.md)：设置、计时范围、主要数值、失败和证据链接。
4. 按问题进入下表源码，再查相关 `runs/*/STATUS.txt`、JSON 和选定冻结源码。

设计原文见 [COMPASS](docs/COMPASS.txt) 和 [当前论文技术章节入口](docs/design/README.md)。COMPASS 是开发前制定的实施目标，实际完成状态以本 README、上述三篇说明和 [STATUS.txt](STATUS.txt) 为准。

## 代码入口

| 机制 | 入口 |
|---|---|
| DSK 有界索引分析、合法候选 | [analysis.py](cfp/analysis.py)、[dsk_projected_analysis.py](cfp/dsk_projected_analysis.py) |
| DSK query / 两条压缩链联合选择 | [dsk_joint_projected_planner.py](cfp/dsk_joint_projected_planner.py)、[profile](scripts/dsk_joint_projected_profile.py) |
| H-Net 身份传播与三块选择 | [hnet_analysis.py](cfp/hnet_analysis.py)、[hnet_block_analysis.py](cfp/hnet_block_analysis.py)、[planner](cfp/hnet_block_planner.py) |
| BLT patch 访问与三节点选择 | [blt_analysis.py](cfp/blt_analysis.py)、[blt_planner.py](cfp/blt_planner.py) |
| counts → IDs → values 与反向累加 | [transport.py](cfp/runtime/transport.py) |
| 同调用映射复用、新值传输 | [reuse.py](cfp/runtime/reuse.py) |
| 多层训练 / 固定通信顺序 | [DSK](cfp/runtime/dsk_lm.py)、[H-Net](models/hnet_block.py)、[BLT](cfp/runtime/blt_training.py) |
| 完整训练入口 | [DSK](scripts/train_dsk_research.py)、[H-Net](scripts/train_hnet_research.py)、[BLT](scripts/train_blt_research.py) |
| H-Net 直接整文档 DP 参照 | [hnet_document_dp.py](models/hnet_document_dp.py) |

## 实验范围

平台是 16 节点 × 每节点 4 张 A100-40GB PCIe，最多 64 卡。当前成功证据主要为单节点 2/4 卡及两节点 8 卡；16 卡多通信组路径有未解决的 NCCL/IB 错误，尚无 32/64 卡结果。

- **DSK**：width 128，CSA4 / HCA128，真实 129280 词表。两层及四层研究 LM、单层条件联合选择、八卡固定 PP/DP 已有相应证据。8K 是 training-only 路径验证；四层沿用按类型选择的 Plan。
- **H-Net**：outer 128 / latent 192，m1/T6/m1，真实 Mamba2、Router/STE、Select、EMA DeChunk 和文档重置；三块规划有 12 个候选。
- **BLT**：width 128，local1/global6/local1，真实窗口与 patch 因果位移。较大输入使用明确标记的人工 patch fixtures；正式 entropy 模型输入仍待补齐。

模型参数从研究初始化开始，实验主要覆盖少量连续 optimizer updates。它们用于系统语义与性能机制研究，尚不是原尺寸模型训练或收敛评估。

## 公开副本说明

本仓库包含活动源码、关键设计、输入元数据和选定实验 JSON；不包含模型权重、原始语料、运行环境、凭据、服务器登录说明、原始聊天或操作日志。服务器路径、账号、主机标识和调度器配置已替换为公共占位值；数学代码和数值结果保持。导出记录见 [PUBLIC_MANIFEST.json](PUBLIC_MANIFEST.json)。

这是代码与设计评议快照。运行脚本仍保留实验平台的组织方式，`/opt/cfp-workspace` 等路径需要映射到实际数据、环境与输出目录；不能直接把占位脚本当作已验证的安装器。必要依赖和复现边界见 [REPRODUCTION.md](docs/REPRODUCTION.md)。

上游参考代码和许可证随相应目录保留；本次没有为 CFP 原创代码选择新的全局开源许可证，见 [NOTICE.txt](NOTICE.txt)。
