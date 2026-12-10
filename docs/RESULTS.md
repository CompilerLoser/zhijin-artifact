# 实验结果、对照口径与未解决问题

证据截止 2026-12-10 11:15（北京时间）。以下均是研究配置与短窗口结果；计时用于推进实现和验证机制，尚未形成正式 Evaluation。链接指向随本仓库公开的结果记录。

## 1. 设置与计时约定

平台：A100-40GB PCIe，每节点4卡；主 PyTorch 环境记录为 2.14.1+cu126 / CUDA12.6 / NCCL2.29.3。外部 Alpa 环境单独使用旧 JAX 组合。各模型来自固定参考源码，参数为研究初始化；没有取得或运行三个原版大模型权重。

数据主要复用已有真实文本的完整文档及记录好的 IDs/lengths/hash。校准与测量用不同文档包；部分开发回放已经被观察过，明确不称为新的盲测。人工 patch 或受控排列例子单列。H-Net/BLT 以 byte/token 为单位，不能直接拿其吞吐数值与 DSK token 对比。

数值检查通常覆盖输出、输入/相关中间梯度、所有参数梯度和两次连续 AdamW 更新。它们证明所测小轨迹的等价性；不替代长期收敛。无 oracle 的计时过程单独启动或释放参考程序，包含该路径实际需要的 metadata、通信、前反向、参数 SUM 和 optimizer update。每项若只测子图或不含更新，会单独写明。

## 2. DSK

### 2.1 主要通过范围

| 实验 | 实际覆盖 | 结果 |
|---|---|---|
| [1785476](../runs/dsk-joint-projected-1785476/STATUS.txt) | 单 CSA4 query/两压缩链联合选择；18组合CPU目标核对；640/1082两步 | 四卡通过。full 与 flat-only 同选 row/Feature/Feature |
| [1785524](../runs/dsk-joint-lm-1785524/STATUS.txt) | CSA联合Plan接 `[4,128]` LM，跨层VJP及一次总参数SUM | 两步对照通过；手选 replicated CSA 组合也验证 |
| [1785620](../runs/dsk-8k-1785620/STATUS.txt) | 新8K校准/Plan，8013-token完整训练过程 | training-only完成，未新增8K serial对齐 |
| [1785667](../runs/dsk-four-layer-1785667/STATUS.txt) | 四独立层 `[4,128,4,128]`；小包两步与4K训练 | 四卡通过；按类型复用Plan，并非四层联合优化 |
| [1785343](../runs/dsk-mixed-pipeline-1785343/STATUS.txt) | PP2×SPMD4，长microbatch，固定安全发送顺序 | 八卡通过；不声称overlap收益 |
| [1785206](../runs/dsk-dp-1785206/STATUS.txt) | DP2×SPMD4，不等长副本的全局归一 | 八卡两步通过 |

单CSA联合选择的独立校准使用882/960-token包。选中Plan在640/1082-token小包上检查33组参数梯度/更新及路由。另一个无相位插桩的1082-token短诊断中，row+Feature完整层约61ms，replicated-query+Feature约88ms。它只支持此处的候选排序，不能与不同校准输入的插桩预测直接相减得到框架开销。

8K校准含8172 tokens，长度 `[3889,582,1824,1402,475]`；测量含8013 tokens、8009有效目标，长度 `[4470,836,1593,1114]`。新CSA/HCA profile仍选择Feature。一次warmup后的三个完整更新耗时 **292.083 / 243.261 / 246.966 ms**；allocated峰值 **4,807,103,488 bytes**，reserved峰值6,599,737,344 bytes。保守serial+oracle估算超过单卡预算，因此没有在该规模新增serial等价性验证。

四层配置保留四套独立参数，小包检查最大logits绝对误差1.6093e-6、参数梯度9.4995e-8、更新2.4354e-6。4K无oracle三个更新约 **345.731 / 328.128 / 335.986 ms**，allocated峰值2,684,173,312 bytes。没有四层8K的新运行证据。

### 2.2 grouping 尚未带来完整收益

最新joint full/flat-only选择相同，不能据此报告CFP超越flat-only。flat已包含源owner共同投影、实际访问去重，并允许Feature；它不是故意保留重复工作或只允许低效行分片的对照。

源取数、压缩输出bank、梯度bucket等代价必须分开。Feature和legacy flat/grouped的bank实现不同；少传源行不必然使完整路径更快。晚间最后的ordered-bank修正针对这个具体差异。

### 2.3 可选 ordered bank

[1785782](../runs/dsk-ordered-bank-1785782/STATUS.txt) 在四卡研究宽度上验证CSA/HCA压缩子图。参考按真实有效end IDs和文档内RoPE位置对齐，640-token参考160槽中有159个有效块，1082-token参考270槽中有269个有效块。原始数学未改，先前1785752的shape失败保留。

四rank共184项检查通过：最大输出绝对误差4.7684e-7，最大梯度绝对误差5.9605e-8，最大参数更新绝对误差5.9605e-8。HCA额外空owner例子中，输出人口为 `[0,1,1,1]`，rank0仍提供119行源数据。

同一8172-token校准包，3次warmup+3个样本的压缩子图前反向诊断（包含投影、pool、bank、配对反向与参数SUM，**不含AdamW**）：

| 路径 | legacy中位ms | ordered中位ms |
|---|---:|---:|
| CSA flat | 6.981 | 7.277 |
| CSA grouped | 6.843 | 7.527 |
| HCA flat | 6.036 | 5.608 |
| HCA grouped | 6.013 | 5.528 |

ordered bank从三次前向collective加一次反向SUM，变为一次前向值交换加一次反向值交换/本地SUM。主机metadata处理仍纳入计时。结果是CSA略慢、HCA略快；该可选recipe默认关闭，尚未接完整LM/新自动Plan。

### 2.4 失败范围

[DP2×PP2×SPMD2的1785326](../runs/dsk-dp-pp-1785326/STATUS.txt) 已完成两步，梯度、更新、loss和routes通过，但第二步一项logits绝对差2.8938e-5未过原容差，整体保持FAIL。安全PP-only路径单独修复验证，不能替代这个混合组合的结果。

编译PP和BF16研究路径也有独立轨迹不通过的记录。同参数/优化器状态下的诊断通过，只帮助定位数值差异，没有把原失败改写成通过。严格主路径保持FP32/eager。

## 3. H-Net

研究配置 outer128/latent192、m1/T6/m1、Mamba2 state128，共3,040,920参数。后期相关比较统一FP32/IEEE和SDPA MATH；不直接拼接更早默认SDPA的时间。

[1785295](../runs/hnet-core-row-1785295/STATUS.txt) 把selected-row接入完整LM，在14424/10880-byte两个完整文档包上做连续两步，比较全部参数、Router/概率梯度和更新。最大参数梯度绝对误差1.5274e-7，最大更新差5.8413e-6，均通过原判定。独立校准中的core相位成本约document32.828ms、replicated94.151ms、selected-row83.547ms，自动选择DDD。

[1785345](../runs/hnet-train-1785345/STATUS.txt) 的独立无oracle短窗口中，DDD约53–54ms，D/selected-row/D约119–121ms，RRR约150–152ms。该配置没有selected-row收益。

### 3.1 直接整文档 DP 参照

[1785456](../runs/hnet-dp-bench-1785456/STATUS.txt) 使用同一模型、初始化、文档包和AdamW。直接DP通过全局CE及耦合aux的数值/梯度检查，训练中只需一次selected-count scalar SUM和一次12,163,680-byte参数bucket SUM。

每个窗口为两个完整更新的max-rank时间均值：

| 方案 | 窗口1 ms | 窗口2 ms | 窗口3 ms |
|---|---:|---:|---:|
| CFP DDD | 53.675 | 53.734 | 53.230 |
| Direct contiguous | 49.051 | 48.243 | 49.726 |
| Direct balanced | 49.541 | 73.760 | 49.046 |

四文档/四rank时balanced只改变文档落在哪张卡上，不改变负载集合。balanced有一次99.569ms尖峰；观测未发现对应新编译，原因未定，原样保留。

CFP输入输出是连续row接口，direct收到owned whole documents。约4–5ms差异包含真实row↔document转换与伴随，不能全归因于框架调度。

### 3.2 五文档与共同负载分配

[1785568数值结果](../runs/hnet-balanced-check-1785568/STATUS.txt) 使用五篇完整文档 `[2987,3145,2880,1396,3350]`，总13758 bytes，并按预先指定的逆序再次执行。共同LPT政策的每rank负载为 `[3350,3145,2987,4276]`。balanced DDD两步及selected-row检查通过，但首次准备导致原计时作业TIMEOUT。

唯一暖cache接续 [1785659](../runs/hnet-balanced-bench-1785659/STATUS.txt) 完成：

| 方案 | 窗口1 ms | 窗口2 ms | 窗口3 ms |
|---|---:|---:|---:|
| CFP balanced DDD | 84.9935 | 85.1336 | 199.0206 |
| Direct balanced | 78.9989 | 78.9885 | 114.8120 |

最后窗口分别含311.104/150.949ms尖峰，所有测量步均无新compiler/autotune事件。结果尚不足以建立稳定尾延迟或负载均衡加速结论；两种实现共享同一owner政策。

### 3.3 映射复用与编译准备

[1785493](../runs/hnet-mapping-reuse-1785493/STATUS.txt) 使selected-row六层counts和IDs各从6次减至1次，新值与反向各保留6次；整个相关step的all-to-all从42次减至32次。变长成员及空owner路径通过。计时中存在未归因尖峰，因此这里只强调机制和实际调用数证据。

先前诊断发现Mamba/Triton按长度、chunk数及stride对齐等有限类别产生新编译。有限ABI类别预热在所测轨迹消除了测量期新编译；新分配和新shape仍可能有首次准备开销。不能由这些结果推出任意长度均零重编译。

## 4. BLT

研究配置width128、local1/global6/local1、4heads、FFN344，共1,797,760参数/88个参数张量。较大包1398/3671 tokens，对应351/919个人工patch；采用完整原文、固定的first1+4s+tail规则。

正式entropy模型输入仍缺。已有官方81-token/23-patch公开trace和导入器用于验证位移语义；该单样例不代表真实训练分布。

### 4.1 成本误判及一次具体修正

[1785338](../runs/blt-planning-quality-1785338/STATUS.txt) 发现自动选出的row方案在八候选短比较中落到第6/7名，约慢25%。固定更多预热/中位数后仍误判。

[1785462](../runs/blt-batch-profile-1785462/STATUS.txt) 将校准批次构造对齐实际“一完整文档/step”的政策：四个独立文档为2526/3562/1989/192 tokens。新模型选replicated，开发回放中两个输入约55.56/54.45ms，旧row约68.47/68.98ms。

这说明按正确batch政策采样有实际影响。该回放使用已经观察过的开发样本，并非新盲测；局部常量也不能外推为任意packing成本。packed和separate还改变更新次数及loss分母，不可把其总时间直接解释为算法加速。

### 4.2 局部编译

[1785495](../runs/blt-research-local-compile-1785495/STATUS.txt) 只编译共同的`block_queries`，row和replicated采用同一政策。四rank各捕获一张图，六层和1398→3671→1398输入复用；两步原阈值对照通过。第一次准备约36.8秒，稳态测量另做，编译后有独立成本profile。

### 4.3 同轮映射复用消融

[1785575](../runs/blt-mapping-reuse-1785575/STATUS.txt) 固定compiled flat/row/flat，对每个选项重新建立相同初始化与AdamW，按1398/3671顺序连续更新，2个warmup周期+3个测量窗口，候选顺序交替。计时无oracle，调用观测wrapper关闭。

| 输入 | 不复用中位ms | 复用中位ms | 完整step耗时减少 |
|---|---:|---:|---:|
| 1398 tokens /351 patches | 63.488 | 55.820 | 12.077% |
| 3671 tokens /919 patches | 65.913 | 56.490 | 14.296% |

实际global范围all-to-all为24→14：counts6→1、IDs6→1、forward values6→6、reverse adjoints6→6。byte/Cross/参数通信未计入该“24/14”调用数，但它们仍包含在完整step时间中。所有88参数梯度与更新通过。

这是同一row方案的执行机制消融，不等于完整CFP超过replicated或其他强参照，也没有证明grouping/联合规划的收益。

### 4.4 同shape访问与八卡

[1785645](../runs/blt-controlled-layout-1785645/STATUS.txt) 在同一3671-token文本、919 patches、相同patch长度多重集合下改变排列。CPU预测与实际访问账一致：grouped人口从 `[525,131,131,132]` 变为 `[132,131,131,525]`，远端源行36→24，输出转换行523→525。完整step flat/grouped约49.77/49.56ms及48.96/49.49ms，持平或负结果保留；该例为人工受控机制实验。

[1785673](../runs/blt-multinode-1785673/STATUS.txt) 在两节点8rank完成两步数值对照、独立world8校准和无oracle训练。full/flat-only均选replicated，compiled+mapreuse政策已纳入新recipe。短测：

| 输入 | replicated中位ms | row+复用中位ms |
|---|---:|---:|
| 1398 tokens | 45.902 | 53.575 |
| 3671 tokens | 47.280 | 54.821 |

world8校准的49-patch小包使rank7没有global row，仍按固定顺序通信。该rank对空分支捕获了第二张图；不能概括为所有shape始终只有一图。该结果证明当前跨机路径可用，不构成正式4→8卡强扩展曲线。

## 5. 外部系统与四策略子图

[外部基线记录](../baselines/smoke/STATUS.txt) 包含历史进展，末尾是较新状态。当前可用层级如下：

- **Alpa**：已有真实parallelize/ShardParallel/grad及小DSK压缩路径证据；旧JAX环境可用，成本/端口范围有限。
- **AutoParallel**：补上真正的编译入口后，小配置四卡native/segment约66.4/70.0ms，单卡compiled约36.1ms。旧未编译约156.8ms的单卡时间不能用于证明scaling。wide128 native约62ms有证据，segment/单卡wide冷编译链未完成，停止继续投入。当前数学/内核政策与CFP仍有差异。
- **Megatron CP**：原始路径在dK reduce-scatter的非连续输入上失败；隔离副本仅加`contiguous`后通过。带文档mask/不等Q-KV长度的修正版也通过。当前TE packed路径报告NoBackend，未安装新依赖；这些结果不等于完整DSK或未修改Megatron已通过。
- **四策略压缩子图**：Replicate/Feature/Flat/Segment采用共同row-owner投影与边界，在小研究配置中Feature/Segment仍可慢于Flat。应用层字节账显示少传源值也可能增加collective次数、metadata和退出转换。该独立子图的旧RoPE/出口政策与主线并不总相同，须按各STATUS比较。

外部对照尚未形成统一模型、同内核/精度/输入/更新政策的完整step结果，不能合成一个CFP相对三框架的加速表。

## 6. 网络、数值与证据解释

两节点8卡已有多条成功路径。16卡两个跨节点8-rank子组在第一次counts通信反复发生NCCL/IB错误，模型尚未启动；单world8 tiny通信可通过，Socket尝试也没有解决问题。现有证据不能判定物理网卡根因，后续大规模实验需单独处理这个具体边界。

本仓库保留主路径JSON、失败状态和若干冻结源码。路径中的job编号是证据索引，不表示运行时长或结果质量。所有通信字节均按其记录的应用层tensor/splits口径解释；没有NCCL协议头、重传或真实NIC wire-byte测量。

正式论文实验仍需冻结代表配置、真实路由/entropy分布、比较边界及测量协议；新的测试批次和近邻设置用于判断可推广范围。当前结果适合决定下一步开发与实验，尚不足以直接填入完整主结果图。
