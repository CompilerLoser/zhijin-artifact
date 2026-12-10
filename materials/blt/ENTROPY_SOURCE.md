# BLT entropy 权重只读调查（2026-12-10）

固定源码 bbc205c2b7feae2b66c3c76912432002285db559 的 README.md:66–78 直接指定 [facebook/blt-entropy](https://huggingface.co/facebook/blt-entropy)，入口 `LMTransformer.from_pretrained(entropy_repo)`。这是本次官方链接路径下找到的最小独立 entropy checkpoint；未扩展搜索第三方模型，不需下载 BLT 1B/7B 主模型才能单独计算 entropy。

HF API 当前固定 revision：`f2aae511e44e2086b1204bc4ddec6ac6c9651332`。本地 entropy_repository.json / entropy_files.json 保存 metadata。99,512,064 参数，BF16。

| 文件 | bytes | 必要性 |
|---|---:|---|
| model.safetensors | 199037304 | 权重 |
| config.json | 538 | LMTransformer 配置 |
| README.md | 2234 | 来源/许可说明 |
| .gitattributes | 1519 | 非加载必需 |

最小持久文件权重+配置=199037842 bytes（约199.04MB，189.82MiB）；四个文件共199041595 bytes。若HF缓存和独立拷贝各留一份，约398.08MB；避免复制则无需双份。这里是磁盘量，不是模型运行显存/RAM估计。约199MB权重已超过当前材料总下载100MB上限；本次仅取API小metadata，未请求权重内容、未安装或生成patch。

访问限制：API gated=manual，模型页明确要求同意条件并获访问权（FAIR noncommercial research license）。公开可见文件清单不等于当前账号可下载；未检查/使用账号凭据、未代用户接受条款。config.json 的一次小文件读取遇到TLS EOF，web打开也未成功，所以未核实其具体dim/layers/heads，不能用源代码默认值充当checkpoint配置。远端API给出的LFS hash被隐藏，也未虚构权重hash。后续需获准访问后取固定revision的真实配置并验证权重。

加载路径区分：
- README HF路径：transformer.py 的 LMTransformer + PyTorchModelHubMixin，读取config.json/model.safetensors，参数由真实配置提供。
- entropy_model.py:13 的旧路径读 params.json['entropy_model'] 和 torch.load(... )['model']，并硬设local_block_causal/xformers/window512；这不是同一文件格式，不能直接把safetensors路径传入旧接口。
- 真正patching还需 PatcherArgs 与tokenizer约定；源码默认threshold=1.335442066192627、patch_size=4.5、monotonicity=False（data/patcher.py），只是代码默认，不是已核实的发布checkpoint/实验参数。BltTokenizerAndPatcher.from_pretrained 从BLT主模型仓库读取train_args.json，可只取这份小配置而非主模型权重，后续仍需核对。

已有文件定点核查：huwf/data目录、huwf/cache顶层、huwf/packages/cache、huwf/qualification顶层及准确models--facebook--blt-entropy/blt-entropy路径未发现该来源。activate_base.sh/activate_scope.sh 指定 HF_HOME=huwf/data/huggingface；其hub目录本次不存在。未全盘扫描，不断言其他未登记位置绝无副本。当前workloads/blt仍返回entropies=None/patch_lengths=None，缺口尚未消除。
