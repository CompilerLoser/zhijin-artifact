# 阅读与复现边界

本次公开的是代码/设计评议副本，首先支持检查算法、运行时语义和已记录证据。部署路径和调度器设置已公开化处理；本次导出没有重新运行GPU实验。

## 直接阅读和轻量检查

- `cfp/`：关系分析、规划、运行时。
- `models/`：研究模型及参照数学。
- `scripts/`：检查、校准、训练和固定并行入口。
- `workloads/`：文档IDs/长度/hash、受控patch规则和数据导入器；原始语料不在仓库中。
- `runs/`：紧凑状态记录、主要结果JSON及选定冻结源码。完整历史缓存和操作日志不在公开副本中；部分旧STATUS提及的其他快照只保留了索引。
- `baselines/`：外部框架的小型端口、独立子图和结果记录。
- `materials/`、`third_party/`、`vendor/`：固定参考代码、数学依赖、来源与许可。

Python源码可用标准库`ast.parse`做语法检查。MILP使用NumPy/SciPy的`scipy.optimize.milp`（HiGHS）。各模型的CPU导入或GPU执行还需要其对应依赖；不将仅语法检查报告为运行通过。

## 训练环境

已记录的主环境：PyTorch2.14.1+cu126、CUDA12.6、NCCL2.29.3，A100-40GB PCIe。H-Net使用固定Mamba Triton源码与einops；数值模式为FP32/IEEE。外部Alpa、AutoParallel、Megatron使用各自现成环境，版本与端口边界见`baselines/smoke/STATUS.txt`。

复现时需要提供真实输入文件、研究配置和与运行政策相符的profile/Plan。`configs/dsk_research128.json`保存本轮DSK配置；已有脚本中引用的历史qualification路径需要映射到这一类实际配置。`/opt/cfp-workspace`、`YOUR_CLUSTER_SETTING`均为占位值。

建议从当前主要入口开始：

```text
python -m scripts.train_dsk_research --help
python -m scripts.train_hnet_research --help
python -m scripts.train_blt_research --help
```

以上命令需要对应运行环境，尤其部分模块会在import时加载Torch；此处列出入口，不宣称它们能在没有依赖/数据的机器上直接训练。具体torchrun/sbatch参数和所用Plan见各关键run的STATUS。

## 证据版本

历史run记录对应其提交时的源码。活动源码可能包含后续可选功能，因此不能简单把最新默认执行追认为所有旧实验的实际程序。已收入的冻结源码目录保留相应依赖；`PUBLIC_MANIFEST.json`同时记录导出前文件hash和公开副本hash。

公开化只替换部署路径、主机/账号标识、调度器专用配置及本地chat链接。原始hash因此可能与公开文件不同；这类差异在manifest的`deployment_text_normalized`中标明。日志中的数值、误差、时间、Plan与失败状态保持。

本仓库没有模型权重和完整语料，也没有为新环境提供未经验证的“一键安装/运行”承诺。后续正式artifact发布可以在代表实验冻结后补齐最小安装与数据准备入口。
