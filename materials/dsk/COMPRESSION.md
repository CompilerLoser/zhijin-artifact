# DSK ratio=4 / ratio=128 核对

2026-12-10。官方代码可获得，并非只有配置/报告。新增 62864 bytes，未下载权重、数据或依赖。

来源：[官方模型仓库固定版本 inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py)，本地同路径；revision=60d8d70770c6776ff598c94bb586a859a38244f1。INFERENCE_SOURCE.json 记录五个原样文件的 URL/hash；原仓库 LICENSE 已保留。报告：https://arxiv.org/html/2606.19348v1 ，§2.3.1/2.3.2 和 §4.2.1；后者明确 CSA=4、HCA=128。

| 项目 | ratio=4 / CSA | ratio=128 / HCA |
|---|---|---|
| 压缩读取窗口 | 前一完整4-token块+当前4-token块，首块缺失前块以-inf mask排除 | 仅当前128-token块，无前块重叠 |
| value/gate投影 | 各输出2D；前块用前D、当前块用后D | 各输出D |
| learned位置偏置ape | [4,2D]，两个通道分支各有偏置 | [128,D]，块内位置0..127 |
| 门控归一化 | 每个通道在最多8个有效位置softmax | 每个通道在128个位置softmax |
| 压缩后位置 | RMSNorm后partial RoPE，当前块起点（end-3） | 同一原则，但为end-127 |
| 下游压缩注意力 | 有Indexer选择压缩KV | 无Indexer，使用所有因果可见压缩KV |

精确源码定位：Compressor.__init__ 283–305；overlap_transform 307–314；prefill pooling 316–342；RMSNorm/RoPE 361–367；Attention建Indexer的条件466–469；get_compress_topk_idxs 269–276 与 Attention.forward 508–514。

共同数学结构是逐通道 softmax(gate(x)+ape) 加权 value(x)，再归一化和位置编码；不是把同一个“两块重叠”公式里的4替换成128。可复用门控池化、完整块过滤、RMSNorm/partial RoPE等算子结构；必须分别适配窗口访问关系、投影/偏置形状、块内位置和输出位置、因果可见性及下游Indexer分支。文档边界必须独立重置；当前ratio4 CPU访问统计不能直接用于ratio128。

只将prefill计算作为数学参照。官方文件含状态cache写入、量化kernel及inference_mode入口（756/801），未提供已核验的训练反向；本包不把它声明为训练源码，不运行或移植cache路径。训练实现仍需可微计算与独立梯度核对。

当前旧研究参考的定点注意事项：prototype/experiments/layer_bench_20261028/deepseek_torch.py:106–131 硬编码ratio4，branch0取当前块、branch1取前块；官方overlap_transform则前D取前块、后D取当前块。随机初始化且同步置换value/gate/ape分支可表达同一公式族，但直接加载官方权重必须交换分支，不能声称现有参数布局与checkpoint逐项一致。本次未修改研究实现，也未审计其余数值政策。
