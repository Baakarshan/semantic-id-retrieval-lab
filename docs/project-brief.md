# 项目一：面向端到端生成式推荐的语义离散化与强化学习召回保真优化

方法与流程

#### 阶段一：层次化语义 ID（SID）构建与量化改进
1. **文本表征提取**：拼接商品标题与描述文本，输入冻结的 `Qwen3-Embedding-4B` 得到语义向量 $\mathbf{x} \in \mathbb{R}^{d}$。
2. **三层残差量化（RQ-VAE）**：设置层数 $L=3$、每层码本大小 $K=256$、码本向量维度 $e_{\mathrm{dim}}=32$。初始化零阶残差 $\mathbf{r}_0 = \mathbf{x}$，逐层执行最近邻量化：
   $$c_l = \arg\min_{k} \left\| \mathbf{r}_l - \mathbf{e}^{(l)}_k \right\|_2, \quad \mathbf{r}_{l+1} = \mathbf{r}_l - \mathbf{e}^{(l)}_{c_l}$$
   最终得到离散语义序列 $(c_0, c_1, c_2)$，解码端通过 $\hat{\mathbf{x}} = D\left(\sum_{l=0}^{2}\mathbf{e}^{(l)}_{c_l}\right)$ 重建原向量。
3. **引入 NRL 损失对比（衔接 `RQ-MoE`）**：除标准重建误差与承诺损失外，新增分支采用相邻残差比值归一化的 **Normalized Residual Loss（NRL）**，抑制深层专家/码本训练震荡并降低对离群物品向量的敏感度。对于极少数仍发生码本冲突的商品，统一按前缀树规则追加第四位去重码 `<d_W>` 或采用 Sinkhorn 均衡分配保证唯一映射。

#### 阶段二：多任务监督微调（SFT）与基座选择
* **基座确定**：选用 **`Qwen/Qwen2.5-1.5B`（Base 版）** 进行全参数微调。选择 Base 版而非 Instruct 版，是为了规避对话模板特殊 token 干扰前缀树约束解码，防止出现 `CC > 0` 的非法商品输出（上游社区 2026 年 1 月已明确验证该问题）。
* **词表扩展与多任务联合**：将所有语义 token（如 `<a_0>` 至 `<c_255>`）加入词表并扩充 Embedding 矩阵。按 `MiniOneRec` 协议联合训练三类数据：
  1. `SidSFTDataset`：输入按时间排序的历史 SID 序列，自回归预测下一个目标 SID。
  2. `SidItemFeatDataset`：建立商品标题/描述与 SID 的双向互译任务，向离散码本注入预训练语言知识。
  3. `FusionSeqRecDataset`：融合历史文本标题与 SID 序列，完成跨空间协同预测。

#### 阶段三：GRPO 强化学习与分布外锚定（Out-of-Rollout Anchoring）
1. **受限采样与混合奖励**：从 SFT 检查点 $\pi_0$ 出发，使用前缀树约束束搜索（Constrained Beam Search，宽度 $G=16$）生成 16 个互异且 100% 合法的候选物品 $\mathcal{R}(x) = \{i_1, \dots, i_G\}$。针对位置 $\rho(j)$ 上的候选 $i_j$，结合二元命中奖励与排名惩罚定义混合奖励：
   $$r_j = \begin{cases} 1, & i_j = y \\ -w_{\rho(j)}, & i_j \neq y \text{ 且 } y \in \mathcal{R}(x) \\ 0, & y \notin \mathcal{R}(x) \end{cases}, \quad w_\rho \propto \frac{1}{\log_2(\rho + 1)}$$
   在组内对奖励做标准化 $A_j = (r_j - \bar{r}) / (\sigma_r + \epsilon)$，仅对命中目标的样本施加正向更新，对组内高概率负样本施加负向更新。
2. **分布外锚定正则项（核心修复）**：由于单用户仅记录一个真实交互目标，组内其余候选往往是相似用户的潜在正样本；GRPO 的负优势会将这些合理候选整体压低，导致它们跌出相似用户的 Top-500 召回池。
   为此在每次训练步中，从**候选集之外（$\mathcal{I} \setminus \mathcal{R}(x)$）**按语义前缀近邻抽样 $M=16$ 个物品构成锚定集 $\mathcal{A}(x)$（8 个与候选共享前两位 SID，8 个共享第一位 SID）。计算冻结 SFT 模型与当前策略在 $\mathcal{A}(x)$ 上的归一化分布 $q_0$ 与 $q_\theta$：
   $$q_\theta(i) = \frac{\exp s_\theta(i \mid x)}{\sum_{i' \in \mathcal{A}(x)} \exp s_\theta(i' \mid x)}, \quad \mathcal{L}(\theta; x) = \mathcal{L}_{\mathrm{GRPO}}(\theta; x) + \lambda \, \mathrm{KL}\bigl(q_0 \,\|\, q_\theta\bigr)$$
   默认设置锚定权重 $\lambda = 0.1$，在不削弱组内精排竞争的前提下，锁住中腰部及长尾候选的相对次序。

### 4. 数据集与评测协议（确定配置）
* **唯一主数据集**：**`Amazon Reviews 2023` — `Industrial_and_Scientific` 子集**。原始评论与元数据从 Hugging Face 官方镜像 `McAuley-Lab/Amazon-Reviews-2023` 获取，直接使用仓库内置 `data/amazon23_data_process.sh` 按 5-core（`user_k=5, item_k=5`）过滤，历史序列截断上限设为 10，按用户全局时间戳以 **8 : 1 : 1** 划分为训练集、验证集与测试集。
* **代码与依赖确定**：主代码库基于 `AkaliKong/MiniOneRec`；Python 3.11，`transformers==4.57.1`（锁定该版本以保证 `LogitProcessor.py` 约束解码兼容），`torch>=2.6.0`。
* **评测协议（双轨并行）**：
  1. **全目录精确排序（主协议）**：借助 SID 前缀树对测试集中每一个物品计算精确对数似然 $s_\theta(i \mid x)$，消除束搜索截断误差。报告 $K \in \{3, 5, 10, 50, 100, 200, 500\}$ 的 `Hit@K`（即 `Recall@K`）以及 `NDCG@10`。
  2. **标准生成式推理协议（辅助核验）**：运行 `evaluate.sh` 在 `beam=50` 下评测 `HR@{5, 10, 20}`、`NDCG@{5, 10, 20}` 及非法生成数 `CC`（硬性要求 `CC = 0`）。
  3. **统计显著性**：RL 阶段（GRPO 与 GRPO + Anchor）必须使用 **3 个独立随机种子**运行，计算均值并汇报测试提示词上的配对 Bootstrap 95% 置信区间。

### 5. 实验配置与硬件资源规划（2× RTX 4090 48GB）

| 阶段 | 执行脚本/模块 | GPU 分配与精度 | 确定超参数设置 | 预期产出与观察现象 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 语义编码** | `rq/text2emb/amazon_text2emb.sh` | 2×4090 Accelerate 并行，`bf16` | 模型 `Qwen3-Embedding-4B`，`max_length=512` | 生成商品稠密向量矩阵 `.npy` |
| **2. SID 构建** | `rq/rqvae.sh` 与定制脚本 | 单卡 4090，FP32 | `batch_size=20480`，`lr=1e-3`，`epochs=10000`，码本 `[256, 256, 256]`，`e_dim=32` | 对比 `RQ-VAE`、`Constrained RQ-Kmeans` 与 `RQ-VAE + NRL` 的冲突率及重建 MSE |
| **3. SFT 训练** | `sft.sh` (`sft.py`) | 2×4090 DDP，`bf16`，全参微调 | 基座 `Qwen2.5-1.5B`，`batch_size=128`，单卡 `micro_batch=8`，`lr=3e-4`，余弦衰减，最多 `10 epochs` + 验证集早停 | 记录验证损失收敛曲线，获得冻结锚定基准模型 $\pi_0$ |
| **4. RL 与修复** | `rl.sh` + 锚定扩展 (`rl.py`) | 2×4090，`bf16`（$\pi_0$ 常驻显存免卸载） | `G=16`，`lr=1e-5`，`32 prompts/step`，`beta=1e-3`，`grad_clip=0.3`，`1 epoch`；锚定 $M=16, \lambda=0.1$ | 复现“GRPO 提升 `NDCG@10` 但 `Hit@500` 下降”，验证 Anchor 在不掉点情况下拉回 `Hit@500` |
| **5. 深度诊断** | 自编诊断评估脚本 | 单卡/双卡并行推理 | 分层统计 SFT 排名在 `1`、`2-10`、`11-50`、`51-200`、`201-500` 区间目标的位次漂移与 `Rollout Record` | 绘制 `Hit@K` 相对 SFT 变化曲线（对数横轴）及中腰部目标降权比例柱状图 |

---
