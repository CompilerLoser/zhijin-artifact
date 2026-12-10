# 固定版本官方代码材料

只用于后续原型开发查阅；源码保持原样。未安装依赖、加载权重或执行模型。每个 SOURCE.json 保存 URL、SHA256 和大小；BLT 原有 manifest.json 保留旧快照来源。下载采用单文件 2MB、累计 100MB 上限，未拉 Git 历史。

| 模型 | 官方来源与固定版本 | 关键入口 | 复用限制 |
|---|---|---|---|
| H-Net | goombalab/hnet, 3673fe1217ebeb0d1438c7c71d58d32bdd190ec2 | hnet/modules/dc.py: RoutingModule、ChunkLayer、DeChunkLayer；hnet/models/hnet.py；hnet/modules/utils.py；configs/ | DeChunk 用路由概率构造 EMA scan；cu_seqlens 转 seq_idx 保持文档重置。外部 mamba_ssm、flash-attn 等未安装；不能任意切断递推。保留 LICENSE。 |
| BLT | facebookresearch/blt, bbc205c2b7feae2b66c3c76912432002285db559 | bytelatent/model/blt.py: decoder_patch_ids_from_lengths、create_patch_mask_from_ids、forward；model/local_models.py；data/patcher.py | window=None 为相同 patch 身份；窗口为 kv<=q<kv+window。decoder 有首 patch/BOE 因果对齐，不能直接复用 encoder IDs。依赖环境与权重未准备，保留原 LICENSE。 |
| DSK | HuggingFace deepseek-ai/DeepSeek-V4-Flash, 60d8d70770c6776ff598c94bb586a859a38244f1 | dsk/config.json、repository.json、SOURCE.txt | 复用已有官方配置与许可；已补官方推理代码，见 dsk/COMPRESSION.md；仅作数学语义依据。当前 deepseek_torch.py 等为研究实现，不冒充官方训练程序。COMPASS 指定报告 arXiv:2606.19348；不使用推理 cache 替代训练反向。 |

H-Net/BLT 收集各自 Python 包中的本地模块以及小配置，避免仅保留一个不能追溯依赖的核心文件。首次拉取 TLS EOF，续取复用已有小文件；若目录保留 BLOCKER.txt，表示该次网络错误，最终完整性以 SOURCE.json 为准。不是可直接运行的完整上游环境。

DSK 输入接口（在远端 experment 根目录）：
```python
from workloads.dsk.load import load_setting
batch = load_setting('workloads/dsk/settings.json', 'measurement_default16384')
```
返回 tokens、lengths、offsets、document_ids、split、selected_tokens_sha256。一次 hash/长度检查已通过；每次加载仅核对选中文档长度。

最终：H-Net 25 个文件、BLT 73 个文件，SOURCE.json 文件 hash 核对通过。两次拉取累计响应约 541471 字节（含 API metadata），远低于 100MB；无剩余网络阻塞。
