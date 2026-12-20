# nanoGPT · 从训练到增量解码

用 PyTorch 从零实现 GPT-2，在 WikiText-103 上完成 **8 次双卡训练**。两组实验分别回答两个问题。压缩 KV cache 能节省多少显存？在每个 token 激活相同 FFN 宽度时，增加专家能换来多少质量收益？

[注意力与缓存](results/wikitext-103-seed1337/README.md) · [MoE 与路由负载](results/wikitext-103-moe-seed1337/README.md) · [训练与续训](scripts/wikitext.md) · [推理基准](scripts/prediction.md)

## 主要结果

| 实验 | 对照 | 实测结果 |
|---|---|---|
| 模型骨干 | GPT-2 → RMSNorm、RoPE、SwiGLU + MHA | 测试 PPL 从 101.52 降到 **63.53** |
| KV 压缩 | MHA → MLA | 同一前缀下，逻辑缓存从 13.46 降到 **1.82 MiB**，测试 PPL 升至 71.71 |
| 稀疏选择 | MLA → MLA + DSA | 选取 12.5% 的位置，召回稠密注意力 Top-128 中的 **82.3%**，测试 PPL 为 72.64 |
| 稀疏 FFN | 稠密 → 共享专家 + 动态偏置 | 测试 PPL 从 63.27 降到 **57.91**，累计步耗时从 6.67 增至 12.45 分钟 |

[RTX 4060 Laptop 解码实测](results/wikitext-103-seed1337/README.md)中，MHA 在每批 4 条、每条 896 个输入 token 时，静态缓存将每步耗时从 47.09 ms 降到 23.24 ms。单条 256 token 输入时，全前缀重算更快。

**按测试 PPL 选共享专家加动态偏置，按 MoE 训练成本选粗粒度专家。** 粗粒度组的测试 PPL 为 57.95，与最低值相差 0.04，训练少用 1.69 分钟。左图按训练 token 比较四组学习进度，右图按实际步耗时比较。

![稠密模型与三组 MoE 的验证交叉熵曲线](results/wikitext-103-moe-seed1337/validation-loss.png)

## 实现

```mermaid
flowchart LR
    W[WikiText-103] --> T[GPT-2 BPE 分片]
    T --> G[双卡 DDP 训练]
    G --> A[注意力实验]
    G --> M[固定 MHA 的 FFN 实验]
    A --> K[增量解码与缓存诊断]
    M --> R[专家分配与负载诊断]
    A --> E[完整验证集和测试集 PPL]
    M --> E
```

- [训练核心](GPT.py)支持梯度累积、BF16、AdamW、学习率预热与余弦衰减。[检查点](checkpoint.py)记录模型、优化器、数据位置及各进程随机状态，支持断点续训、保留最近若干份快照和导出推理权重。
- [增量解码](predict.py)将预填充和逐 token 解码分开计时。[静态缓存](kv_cache.py)按层预分配。MLA 将内容 Key 的投影移到 Query 侧，在压缩空间求加权和。DSA 只取选中位置的压缩向量参与单步主注意力计算。
- [MoE](GPT.py)按路由专家分组计算并加权合并，支持共享专家、序列级辅助损失和基于双卡计数更新的动态偏置。[诊断脚本](scripts/analyze.py)统计激活参数、逐层负载及 DSA 选中位置覆盖的注意力权重。

## 实验协议

| 项目 | 设置 |
|---|---|
| 数据 | WikiText-103 Raw，GPT-2 BPE，[固定数据版本](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3) |
| 模型 | 12 层、12 头、宽度 768、上下文 1,024 |
| 训练 | 每组随机初始化，seed 1337，双卡 DDP，每卡 4 条序列，累积 2 次 |
| 预算 | 16,384 token/更新 × 3,052 次更新 = 50,003,968 token/组 |
| 优化 | AdamW，峰值学习率 6e-4，预热 92 步 |
| 评估 | [最终权重的 FP32 评估](evaluate.py)，验证 247,475 个目标，测试 283,487 个目标 |

两个实验各自训练了稠密 MHA 对照组，测试 PPL 分别为 63.53 和 63.27。表中变化量均在各自实验内计算。评估按 1,024 token 划分非重叠输入窗口，计入最后的短窗口。PPL 是所有目标 token 的平均交叉熵取指数，单位为 GPT-2 BPE token。

## 从本地检查开始

安装与设备匹配的 PyTorch，在仓库根目录执行。单元测试使用小模型和临时分片，无需下载 WikiText 或完整权重。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/report.py
```

`scripts/report.py` 直接从[仓库内的实测数据](results/diagnostics/)绘制解码耗时、DSA 选择质量和逐层专家负载图。

准备数据后，可在单卡上完成两步小模型训练、导出和生成。

```bash
python wikitext.py --revision b08601e04326c79dfdd32d625aee71d232d685c3
python scripts/check_training.py
export TORCH_COMPILE_DISABLE=1
python GPT.py --attention mha --n-layers 1 --n-embed 48 --n-head 4 --batch-size 1 --seq-len 128 --total-batch-size 256 --max-steps 2 --val-batches 1 --checkpoint-interval 1 --output-dir runs/smoke
python checkpoint.py runs/smoke/checkpoints/model_00002.pt runs/smoke/inference.pt
python predict.py --checkpoint runs/smoke/inference.pt --prompt "The history of science" --max-new-tokens 8 --output-dir runs/smoke/prediction
```

PowerShell 中用 `$env:TORCH_COMPILE_DISABLE = "1"` 代替 `export` 命令。

完整训练使用[注意力实验启动器](scripts/ablation.ps1)或 [MoE 实验启动器](scripts/moe_ablation.py)。[训练指南](scripts/wikitext.md)给出双卡配置与续训命令，[MoE 报告](results/wikitext-103-moe-seed1337/README.md)给出整组训练与评估命令。

## 参考实现与论文

[Karpathy · build-nanogpt](https://github.com/karpathy/build-nanogpt) 提供 GPT-2 基线。MLA、专家路由与稀疏索引分别参考 [DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[DeepSeek-V3](https://arxiv.org/abs/2412.19437) 和 [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)。两份报告列出了本项目的投影维度、专家数量、均衡目标和训练方式。
