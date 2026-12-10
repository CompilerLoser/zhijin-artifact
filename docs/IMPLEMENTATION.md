# 论文设计与当前实现的对应

## 1. 总体执行结构

当前路径可概括为：

```text
模型结构 / 索引表达式 / 受限算子语义
        ↓ 合法关系与候选
真实校准批次 → 访问人口、局部实测因子、内存上界
        ↓ SciPy / HiGHS
固定 Plan（选择布局与转换）
        ↓
静态 Python 前向步骤 → 保存本次映射 / 张量记录
        ↓
逆序本地 VJP + 配对通信 → 参数梯度同步 → AdamW
```

数值块复用 PyTorch autograd。通信顺序由外层 Python 控制，避免各 rank 因空分支或共享消费者而进入不同 collective 顺序。本轮没有建立通用事件 VM，也没有进行全图 Python 捕获。

## 2. 关系分析实际覆盖

| 路径 | 输入给分析器的材料 | 自动完成的部分 | 目前的边界 |
|---|---|---|---|
| DSK | `metadata` 的真实 Python AST，显式 compressor 语义 | affine anchor±arange 的 offset 区间、合法 grouping、Feature 整除与 RoPE pair 检查 | 限定这种索引语法；输出锚点和基础算子语义由适配指定 |
| H-Net | 手写的基础 Op/身份保持/访问与 reset 声明 | 身份传播、跨 Select 的共同 document key、三块合法候选 | trusted semantic adapter；并非从任意原模型代码自动发现所有性质 |
| BLT | 当前文档长度、patch lengths、固定窗口规则 | encoder/decoder 的实际读取集合、位移关系、分配人口和去重远端行 | 模型专用推导；当前较大输入是人工 patch fixtures |

对应代码：`cfp/analysis.py`、`dsk_projected_analysis.py`、`hnet_analysis.py`、`hnet_block_analysis.py`、`blt_analysis.py`。

H-Net 的动态 boundary mask、selected IDs、每文档成员数和 Restore 映射在调用时生成，并未写死在 Plan。与此同时，`GRAPH` 中关于 identity/reset 的声明属于受信任输入，评议时应同时审视这些声明与模型数学是否一致。

当前 grouping 宽度及分配规则主要由固定模型/owner 政策给定。论文中更一般的 L、grouping 区间、源布局与全图策略空间，还没有全部自动枚举到一个统一前端里。

## 3. 三套实际规划问题

### DSK：单 CSA 层的条件联合选择

`cfp/dsk_joint_projected_planner.py` 的候选为 query `{row, replicated}` × attention compression `{flat, grouped, feature}` × Indexer compression 同一集合。4 卡研究配置有 18 组合。

37 个二元变量包括节点 x、query/compression 局部组合 z、bank/入口/梯度 bucket/更新 y。两个方向的边缘约束把 z 与节点选择连接；共享 raw/token 入口只计一次，每条压缩的 bank 对实际消费者只收费一次。query 复制导致的 attention/MoE 冗余计算计入 unary 因子。

校准只执行 6 个 GPU 上下文（两种 query × 三种共同压缩策略），而不是在线跑完 18 个完整 Plan 再挑赢家。18 组合 CPU 枚举用于核对同一个目标函数的最优解。

测量相位在同一 rank、同一样本中分解：compression 扣除其内 bank，query 余项从同次完整 step 得出。相位的 max-rank、median 再相加仍是近似；相位同步和主机观测开销进入该 profile。因此 `predicted_profiled_step_ms` 不是对无插桩墙钟时间的精确预测。

HCA128 独立选候选。两层 LM 消费 CSA/HCA Plan；四层 `[4,128,4,128]` 按类型复用，参数独立。当前没有四层联合求解、逐层状态分布重标定或 PP/DP 网格自动搜索。

### H-Net：三块布局选择

`cfp/hnet_block_planner.py` 联合选 encoder `{document, replicated}`、core `{document, replicated, selected_row}`、decoder `{document, replicated}`。core 的 selected-row 方案内部显式执行 document→selected rows→document 转换，外部接口仍按文档组织。

节点 x、相邻转换 z、入口/出口及公共身份映射 y 进入小型 MILP。12 个组合的 CPU 枚举核对目标；旧 8 候选版本保留。当前配置的独立校准选择 DDD。

这个 selected-row 方案本身仍保留文档分组的 Router/EMA，不能把它命名为“完全关闭 grouping”的消融。旧 core 内部规划与这套三块规划也尚未嵌套成统一全图搜索。

### BLT：两侧 cross 与 global stack

最新 `solve_global` 联合选择 encoder cross flat/grouped、global row/replicated、decoder cross flat/grouped，共 8 组合；flat-only 保留 global 的两种布局。

global→decoder 的代价是局部组合因子：replicated global 产生的常驻源可直接使用，row global 则按真实访问取数。共享 patch replica 物化由 y 激活。部分共同 byte/head/optimizer 成本作为与候选无关的常量省略，所以目标是可变相位成本，不直接等于完整 step 时间。

旧双节点 byte-volume 估价代码仍在同一文件中；评议最新训练入口应看 `solve_global` 和与配置匹配的 request。

## 4. 变长通信与反向

`cfp/runtime/transport.py` 实际执行以下协议：

1. 当前消费者得到本次需要的 unique source IDs，按 owner 分组；重复读取的使用关系留在本地。
2. all-to-all 交换每 peer 的计数。
3. 根据计数发送请求 ID，源 owner 按 ID 打包。
4. variable-split all-to-all 返回实际值，结合本地值构成计算输入。
5. 反向先得到本地数值 VJP，再按前向记录发送源伴随；owner 用 `index_add_` 合并本地和远端贡献。

连续与非连续 owner 各有 TransferRecord。split lists 会有主机取值与等待，计时应包含它们。有效 payload 使用实际长度；这不意味着所有本地 attention/mask 都采用最优稀疏内核。

本地无 group 的 rank 仍参加协议并可能提供数据。DSK ordered-bank 的 HCA 空 owner 例子中，rank0 没有输出，却供应了 119 个源行；这个行为有实际检查。

### 映射复用

`reuse.py::apply_existing_transfer` 接受当前调用的不可变请求记录，对新的 source values 再执行值交换。H-Net/BLT 六层共享所需 ID 和位置关系，每层仍有独立值张量、独立参数图和独立 VJP。下一个 step 依据新成员重建映射。

当前 helper 适用于连续行 source 的 TransferRecord；不是跨 step 数值缓存，也没有覆盖任意 IndexedTransferRecord。复用是否开启是执行政策，必须与成本 profile 对应。H-Net CLI 可以回放旧 Plan，但会标出未按新政策重标定；BLT world8 已有包含复用政策的新 profile。

### DSK ordered bank

源侧取数之后，压缩输出还需要形成供 query 消费的 KV bank。legacy bank 交换长度、ID、值，反向对 bank 做 SUM。Feature 使用其专用直接汇聚路径，协议并不完全一样。

最后新增 `dsk_ordered_bank.py`：在锚点 owner 单调且每 rank 输出连续时，从已有 metadata 推导 counts；前向只发值，反向按同一 split 把消费贡献回传 owner，再本地求和。它保持原生不等长切分。

该可选路径仅完成 CSA/HCA 压缩子图检查。默认仍是 legacy，旧 profile 未改，未接最新完整 LM/自动规划；短测 CSA 变慢、HCA 略快，详见结果文档。

## 5. 模型语义和训练状态

**DSK** 保留 CSA4 双块窗口、HCA128 单块压缩、Indexer's detached input 与参数梯度、真实 RoPE/YaRN、mHC、hash MoE、真实词表和加权 head。CSA 与 HCA 使用不同的数学路径，HCA 不是把 ratio4 改成128。

**H-Net** 使用真实 Router/STE、可微概率、文档内 scan/EMA 和完整文档 Mamba reset。128→192 为可学习 padding，六个 latent 层参数独立，末尾一次 final norm/crop。直接 DP 参照保持相同全局 loss 和辅助损失梯度。

**BLT** 保留 byte+4/BOS/EOS、首 patch 长度1、patch lengths 和为 N+1、decoder 丢首长度的因果位移，byte window64、cross window2。当前研究路径无 hash/ngram 特征；较大 patch 输入人工生成。

三模型使用 AdamW、dropout=0；严格轨迹主要为 FP32。BLT 的 eps=1e-5，DSK/H-Net 为 eps=1e-8，模型内部与其对应参照保持一致。这里的“统一 AdamW”并不意味着所有模型的超参数数值相同。

参数/优化器状态在当前基本 SPMD 路径保持复制，局部梯度按固定 bucket SUM。Feature 候选切分计算与值，不等于已经实现完整参数/优化器张量并行。当前没有成熟的 ZeRO 或通用跨通信 checkpoint。

## 6. 多层与并行组合

DSK LM 按逆序运行各层 VJP，内部 core 不重复 SUM，最终做一次全模型参数 SUM。真实不同长度 microbatch 有独立记录，使用完释放。

固定 PP2 在长 payload 上暴露过对向发送等待。修复后的共同 step helper 允许 stage0 保留两个在途记录，但将 F1 传输推迟到 B0 完成；已验证该固定顺序的正确性，不主张这里有通信计算重叠收益。

DP2×SPMD4 处理不同长度副本的全局 CE/KL 分母，按 SPMD SUM 再 DP lane SUM，避免对不等长 rank loss 简单平均。DP2×PP2×SPMD2 仍有一项 logits 未过原容差，整体为 FAIL。

## 7. 需要与论文 Design 对齐的差距

| 论文/指南针目标 | 当前主要实现 |
|---|---|
| 通用扩展图、跨算子关系和 grouping 延续范围 | DSK 受限 AST + H-Net/BLT 模型专用语义适配 |
| 全图 grouping/sharding/转换联合选择 | 单 CSA 条件选择、H-Net 三块、BLT 三节点；固定网格 |
| 完整时间目标 | 小样本局部实测因子近似，已出现并保留排序误判 |
| 固定脚本有限候选复排 | 指南针提出；当前主入口尚未形成通用复排实现 |
| 共享转换实例化和反向累加 | 已在当前具体共享入口/bank/映射中落实，尚非通用任意 DAG lowering |
| 显存存活切点 | 当前主要使用配置级保守包络和 query 条件界；未完成通用逐切点推导 |
| 动态输入固定计划 | 已有连续变长回放，尚无训练分布漂移下长期吞吐证据 |
| 大规模 PP/DP/SPMD 自动配置 | 固定的若干4/8卡组合；更大网络与网格尚未验证 |

这些差距用于安排后续最小必要工作，并在下一阶段据实校准论文文字；本轮未修改论文技术正文。
