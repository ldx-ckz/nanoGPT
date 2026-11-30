# nanoGPT

跟随 Karpathy 的 `build-nanogpt` 从零复现 GPT‑2，并在 WikiText‑103 上开展两轮消融实验。第一轮比较 GPT‑2、改造后的 MHA、MLA 和 DSA，第二轮比较稠密 FFN、粗粒度 MoE 和两种共享专家 MoE。项目包含数据预处理、单卡及双卡 DDP 训练、checkpoint 续训、语言建模评估和 KV cache 推理基准。[Karpathy 的 build-nanogpt](https://github.com/karpathy/build-nanogpt)

## WikiText‑103 实验结果

### 注意力与模型骨干

四组均完成 3,052 次更新，训练 50,003,968 个 token。在本次单种子实验中，B 组 MHA 的测试 PPL 最低（63.53），C 组 MLA 的逻辑 KV cache 最小（1.81 MiB，较 B 组减少 86.5%）。

![四组验证集交叉熵随训练 token 数变化](results/wikitext-103-seed1337/validation-loss.png)

[注意力实验报告](results/wikitext-103-seed1337/README.md) · [指标 JSON](results/wikitext-103-seed1337/metrics.json) · [验证曲线 CSV](results/wikitext-103-seed1337/validation-loss.csv)

### 稠密 FFN 与 MoE

在同一 MHA 骨干上用相同数据训练 50,003,968 个 token。每个 token 激活的 FFN 总宽度为 2,048。共享专家 V2 用序列级辅助损失，V3 用动态路由偏置。

| 组别 | 测试 PPL ↓ | 累计步耗时 min ↓ | 单卡峰值 GiB ↓ |
|---|---:|---:|---:|
| B-dense | 63.27 | **6.67** | **6.93** |
| coarse-v2 | 57.95 | 10.76 | 9.02 |
| shared-v2 | 58.33 | 12.45 | 9.68 |
| shared-v3 | **57.91** | 12.45 | 9.68 |

本轮三组 MoE 的测试 PPL 较 B-dense 低 7.8%–8.5%，累计步耗时更长。在相同的共享专家结构下，V3 的测试 PPL 较 V2 低 0.73%，步级负载 P95 从 1.837 升到 2.183。结果来自 `seed=1337` 的单次实验。

![按训练 token 与累计步耗时比较验证损失](results/wikitext-103-moe-seed1337/validation-loss.png)

[MoE 实验报告](results/wikitext-103-moe-seed1337/README.md) · [专家负载曲线](results/wikitext-103-moe-seed1337/routing-load.png) · [汇总指标 CSV](results/wikitext-103-moe-seed1337/metrics.csv)

## 运行项目

先在项目的 Python 环境中安装适合目标 GPU 和驱动的 PyTorch，再从仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python wikitext.py --revision b08601e04326c79dfdd32d625aee71d232d685c3
python scripts/check_training.py
```

- [WikiText‑103 训练与评估](scripts/wikitext.md)涵盖单卡、双卡 DDP、续训及四组实验的评估命令。
- [`scripts/moe_ablation.py`](scripts/moe_ablation.py)预演 MoE 四组实验命令。在 Linux 双卡环境下加 `--run` 执行，使用 `--phase val` 或 `--phase test` 评估最终权重。
- [TinyStories 与 KV cache 推理](scripts/prediction.md)说明数据准备流程和推理基准。
- [`GPT.py`](GPT.py)实现注意力、FFN 配置和训练入口，[`evaluate.py`](evaluate.py)计算交叉熵与困惑度，[`predict.py`](predict.py)记录开关缓存时的生成结果、延迟和显存。
