# 基于语义 ID 的推荐检索

在 Amazon Reviews 2023 工业品数据上，比较两种语义码本的监督微调，测量 GRPO 和分布外锚定对全目录检索的影响。生成模型为 Qwen2.5-0.5B Base。初始码本、训练窗、时间戳和三组配对随机种子见[项目协议](docs/project-brief.md)与[训练及评测协议](docs/training-protocol.md)。

在 Linux 上准备环境后依次执行数据构建与正式训练。脚本将原始数据、模型和可恢复的检查点写入 work/，将汇总台账和图形写入 experiments/ 与 docs/。

```bash
bash scripts/setup_env.sh
bash scripts/prepare.sh
bash scripts/train.sh
```
