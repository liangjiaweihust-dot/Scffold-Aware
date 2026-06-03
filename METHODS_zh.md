# Scaffold_aware_fishing 计算方法学

**Scaffold_aware_fishing** 是一套面向骨架类似物（scaffold analog）的**母核感知靶点垂钓**计算流程。其核心思想是：先用多模态化学表征将结构相似的化合物聚为若干簇，再将每个化合物由 DrugCLIP 得到的 Top-K 靶点预测结果，**聚合到簇水平**，形成 **Cluster Target Spectrum（CTS，簇靶点谱）**；在此基础上对靶点进行分型与优先级排序（**Target Priority Score，TPS**），并辅以权重敏感性分析与可视化，用于支撑骨架 C 等类似物系列的靶点机制解读。

本文档依据 Scaffold-aware Fishing 软件实现（`/data/Virus/poxvirus/scaffold_aware_fishing/`）整理，可直接作为论文「计算方法」或「补充材料」章节的基础稿。

---

## 1. 总体流程

Scaffold-aware Fishing 主流程由 `ScaffoldAwareFishingPipeline.run()` 执行，逻辑顺序如下：

```
输入 CSV（compound_id, SMILES, scaffold_id）
    ↓
[1] 多模态嵌入：Morgan 指纹 + ChemBERTa + GNEprop
    ↓
[2] 共识距离矩阵（Consensus Distance）
    ↓
[3] 结构聚类（层次聚类 / HDBSCAN + 自动切树）
    ↓
[4] DrugCLIP 靶点预测（每分子 Top-K）
    ↓
[5] CTS 聚合 → 靶点 × 簇 景观矩阵
    ↓
[6] 类似物多靶性（Promiscuity）量化
    ↓
[7] 靶点六类分型 + TPS 优先级评分
    ↓
[8] CTS/TPS 权重敏感性分析
    ↓
[9] 标准图表与结果表导出
```

**命令行入口：**

```bash
python -m scaffold_aware_fishing run \
  --config scaffold_aware_fishing/examples/scaffold_C_scaffold_aware_fishing.yaml \
  --input  scaffold_aware_fishing/examples/scaffold_C_top3_analogs.csv
```

**子命令（部分流程）：**

| 子命令 | 功能 |
|--------|------|
| `run` | 完整流程 |
| `encode-only` | 仅计算嵌入向量 |
| `cluster-only` | 嵌入 + 聚类 + Fig1/Fig1b |
| `drugclip-only` | 仅 DrugCLIP 批预测 |

**重要说明（分析子集 vs 可视化背景）：**

- **主分析聚类**基于 `--input` 指定的化合物子集（如 Top-3：HY-W011209、HY-B0069、HY-A0005）。
- **PCA 结构散点图（Fig1b）** 可在更大的背景集上拟合（配置项 `pca_background_csv`，Scaffold C 为 17 个全系列类似物），并在该背景上**固定 k=3** 划分结构簇后，仅高亮显示输入子集；二者用途不同，需在论文中分别说明。

---

## 2. 输入数据与配置

### 2.1 化合物输入表

CSV 必需列：

| 列名 | 说明 |
|------|------|
| `compound_id` | 化合物唯一标识（亦支持 `id`） |
| `smiles` | SMILES 字符串 |
| `scaffold_id` | 骨架系列 ID（可由 YAML/CLI 覆盖） |

**Scaffold C 示例：**

- 全系列 17 个类似物：`scaffold_aware_fishing/examples/scaffold_C_analogs.csv`
- Top-3 子集：`scaffold_aware_fishing/examples/scaffold_C_top3_analogs.csv`

### 2.2 YAML 配置文件

主配置：`scaffold_aware_fishing/examples/scaffold_C_scaffold_aware_fishing.yaml`

关键字段包括：DrugCLIP 路径、`top_k`、编码器参数、聚类策略、CTS/TPS 权重、输出目录及 PCA 背景 CSV 等。嵌套块 `cts:` 与 `tps:` 分别定义 CTS 四组分权重与 TPS 五组分权重。

---

## 3. 多模态化学表征

Scaffold-aware Fishing 对每条 SMILES 并行计算三种互补表征，由 `MultiModalEncoderSuite` 协调，结果缓存于 `{out_dir}/embeddings/`。

### 3.1 Morgan 圆形指纹

- **工具**：RDKit `GetMorganFingerprintAsBitVect`
- **参数**：半径 `radius = 2`，位数 `n_bits = 2048`
- **输出**：2048 维二进制指纹（float 向量）
- **异常处理**：无效 SMILES → 全零向量

### 3.2 ChemBERTa 序列嵌入

- **模型**：`DeepChem/ChemBERTa-77M-MLM`（HuggingFace Transformers）
- **池化**：取最后一层 **[CLS] token** 的隐藏状态
- **输出维度**：384
- **默认推理**：`batch_size = 32`，`max_length = 512`，设备自动选择 CUDA/CPU

### 3.3 GNEprop 图神经网络嵌入

- **实现**：通过 `gneprop` Conda 环境调用 `gneprop_phase0_pool_embed.py`（`iterative_al.gneprop_runner`）
- **预训练权重**：默认 release 目录（如 `/data/soft/gneprop/models/20250801-182534`）
- **输出**：每条 SMILES 一条图级表示向量（维度由 checkpoint 决定）
- **有效性掩码**：`gneprop_valid[i] = isfinite(emb[i]).all()`；无效行在距离计算中有专门处理（见 §4.2）
- **可选跳过**：`--skip-gneprop` 时 GNEprop 矩阵置零，形状 `(n, 384)`，且 `valid = False`

### 3.4 嵌入缓存

当 `skip_if_cached: true` 且以下文件齐全、且 `compound_ids.txt` 与当前输入顺序一致时，跳过重算：

```
embeddings/morgan.npy
embeddings/chemberta.npy
embeddings/gneprop.npy
embeddings/gneprop_valid.npy
embeddings/compound_ids.txt
```

PCA 背景集单独缓存于 `embeddings_pca_background/`。

---

## 4. 共识距离（Consensus Distance）

共识距离用于量化类似物之间的**结构—语义综合相似性**，作为后续聚类的输入。

### 4.1 模态内成对距离

对 n 个化合物，分别构造 n×n 对称距离矩阵：

| 模态 | 距离度量 |
|------|----------|
| Morgan | **Tanimoto 距离** \(d_M = 1 - \text{Tanimoto}(\mathbf{f}_i, \mathbf{f}_j)\) |
| ChemBERTa | **余弦距离**（sklearn `cosine_distances`） |
| GNEprop | **余弦距离** |

### 4.2 GNEprop 缺失行的插补

若化合物 i 的 GNEprop 无效，则其对应行/列的 GNEprop 距离替换为 Morgan 与 ChemBERTa 距离的算术均值：

\[
d_G(i,j) \leftarrow \tfrac{1}{2}\bigl(d_M(i,j) + d_C(i,j)\bigr)
\]

### 4.3 模态间归一化

每个模态距离矩阵独立归一化（默认 `dist_norm = minmax`）：

\[
\tilde{d} = \frac{d - d_{\min}}{d_{\max} - d_{\min}}
\]

备选：`zscore`，即 \((d - \mu)/\sigma\)。

### 4.4 加权融合

默认权重 \(w_M = w_C = w_G = 1/3\)，归一化后：

\[
D_{\text{consensus}} = w_M \tilde{d}_M + w_C \tilde{d}_C + w_G \tilde{d}_G
\]

**输出：**

- `distance/consensus_distance.csv`（带化合物 ID 标签的对称矩阵）
- `clustering/consensus_distance.npy`

---

## 5. 结构聚类

### 5.1 聚类方法选择

配置 `cluster_method: auto` 时：

| 条件 | 方法 |
|------|------|
| \(n \geq 50\) | **HDBSCAN**（预计算距离，`min_cluster_size = max(3, n/20)`） |
| \(n < 50\) | **层次聚类**（Scaffold C 系列适用） |

Scaffold C（17 或 3 个化合物）→ **平均链接（average linkage）层次聚类**。

### 5.2 切树（Cluster Cut）策略

默认 `cut_method: silhouette`。对层次聚类，在链接树 \(Z\) 上搜索最优簇数 \(k\)。

**k 的搜索范围：**

\[
k \in \{2, 3, \ldots, \min(8, \lfloor n/2 \rfloor)\}
\]

**特殊情况：** 若 \(n < 4\)，固定 **k = 1**（无法计算 silhouette）。

**Silhouette 准则（默认）：**

对每个候选 k，用 `fcluster(Z, t=k, criterion="maxclust")` 得标签，在预计算距离矩阵上计算：

\[
\text{Silhouette}(k) = \text{mean}_i \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}
\]

选择 silhouette **最大** 的 k；若并列，取 **最小 k**。

**其他切树方式（可配置）：**

| 方法 | 说明 |
|------|------|
| `gap` | Gap statistic，Bootstrap 参考次数默认 20 |
| `fixed_threshold` | 距离阈值切树，默认阈值 0.35 |
| `fixed_k` | 固定 k（PCA 背景 17 化合物时 pipeline 内强制 k=3） |

### 5.3 聚类后统计量

对每个簇 c：

- **Medoid**：簇内到其他成员距离之和最小的化合物
- **簇内平均距离** \(\bar{d}_{\text{intra}}(c)\)
- **簇间平均距离** \(\bar{d}_{\text{inter}}\)（不同簇成员对之间距离均值）

**输出：**

- `tables/cluster_assignments.csv`：`compound_id, cluster_id, is_outlier`
- `clustering/cluster_cut_report.json`：切树方法、k 值、silhouette 曲线等

### 5.4 Scaffold C 实际聚类示例

| 输入 | n | 主流程聚类 | PCA 背景聚类 |
|------|---|-----------|-------------|
| Top-3 子集 | 3 | k=1（n<4 退化） | 17 化合物，**k=3** |
| 全 17 类似物 | 17 | silhouette 自动选 k（通常 2–4） | 同左 |

PCA 背景 k=3 时典型分簇（共识距离 + fixed_k=3）：

- **Cluster 1（红）**：HY-W011209 及 HY-13599、HY-B0249、HY-B0277、HY-N0262 等（n=5）
- **Cluster 2（青绿）**：HY-16938、HY-B0228、HY-W040329（n=3，结构空间远端支）
- **Cluster 3（天蓝）**：HY-B0069、HY-A0005 及同簇多数类似物（n=9）

---

## 6. DrugCLIP 靶点预测

### 6.1 预测设置

对每个输入化合物，调用 DrugCLIP 对**全 pocket 库**进行批量靶点预测：

```bash
{python_bin} batch_predict_targets.py {data_dir} \
  --path {checkpoint} --pocket-dir {pocket_dir} \
  --compounds-csv {tmp.csv} --output-dir {out_dir}/drugclip \
  --top-k {top_k}
```

**Scaffold C 默认参数：**

| 参数 | 值 |
|------|-----|
| `top_k` | 100 |
| `checkpoint` | `/data/soft/DRUGCLIP/checkpoint_best.pt` |
| `pocket_dir` | `/data/soft/DRUGCLIP/all_pockets` |
| Python 环境 | `drugclip` Conda 环境 |

### 6.2 输出格式

每化合物一个 CSV：`drugclip/{compound_id}.csv`

必需列：`rank`, `target`, `score`（可选 `gene_symbol`）

- `target`：pocket ID 或基因名（如 `kith`、`pdbbind_5nzo`）
- `rank`：该化合物预测列表中的排名（1 = 最优）
- `score`：DrugCLIP 结合评分

### 6.3 运行模式

| 模式 | 触发条件 | 说明 |
|------|----------|------|
| 实时预测 | 默认 | 调用 DrugCLIP 子进程 |
| 缓存 | `--skip-drugclip` | 读取已有 CSV |
| Mock | `--mock-drugclip` | 合成 TARGET_001… 占位符（仅流程测试） |
| 种子复制 | `--drugclip-source-dir` | 从外部目录复制已有结果 |

### 6.4 特定靶点的 ID 映射（辅助分析）

在四靶点热图/排名网络等辅助脚本中，基因符号与 DrugCLIP `target` 列的对应关系为：

| 基因标签 | 匹配规则 |
|----------|----------|
| KITH | `kith` |
| PNPH | `pnph` |
| NOS1 | `nos1` |
| PHGDH | **`pdbbind_5nzo`** 或 `5nzo`（非 gene_symbol=PHGDH 的其他 pocket） |

---

## 7. 簇靶点谱（CTS）聚合

**Cluster Target Spectrum（CTS）** 将「化合物—靶点」层面的 DrugCLIP 结果，提升到「**结构簇—靶点**」层面，是 Scaffold-aware Fishing 的核心桥接步骤。

对每个靶点 t、每个簇 c（成员集合 \(\mathcal{A}_c\)，大小 \(n_c\)）：

### 7.1 四个组分指标

**（1）Recurrence（复发率 / 覆盖率）**

\[
R_{t,c} = \frac{n_{\text{present}}}{n_c}
\]

其中 \(n_{\text{present}}\) 为簇内至少一条 Top-K hit 含靶点 t 的类似物数目。

**（2）Rank Strength（排名强度）**

\[
\text{RS}_{\text{rank}} = \frac{1}{|R|}\sum_{r \in R} \frac{1}{\log_2(r+1)}
\]

\(R\) 为簇内各支持类似物对靶点 t 的 rank 集合。排名越靠前，贡献越大。

**（3）Score Strength（分数强度）**

首先对**全部**化合物 Top-K hit 的 score 计算全局均值 \(\mu\) 与标准差 \(\sigma\)，再对簇内各 hit 做 z-score 并取均值：

\[
\text{SS} = \frac{1}{|S|}\sum_{s \in S} \frac{s - \mu}{\sigma}
\]

**（4）Rank Stability（排名稳定性）**

当簇内 ≥2 个 rank 时：

\[
\text{RS}_{\text{stab}} = 1 - \frac{\text{std}(\text{ranks})}{\text{top\_k}}
\]

仅 1 个 rank 时为 NaN，CTS 计算时按 0 处理。

### 7.2 CTS 综合得分

默认权重（Scaffold C 配置）：

| 符号 | 参数 | 默认值 |
|------|------|--------|
| α | `cts.alpha` | 0.4 |
| β | `cts.beta` | 0.3 |
| γ | `cts.gamma` | 0.2 |
| δ | `cts.delta` | 0.1 |

\[
\text{CTS}_{t,c} = \alpha R + \beta \cdot \text{RS}_{\text{rank}} + \gamma \cdot \text{SS} + \delta \cdot \max(\text{RS}_{\text{stab}}, 0)
\]

### 7.3 靶点景观矩阵（Landscape）

将长表 pivot 为：**行 = 靶点，列 = cluster_id，值 = CTS**

附加列：

- `best_cluster`：CTS 最大的簇
- `best_cts`：最大 CTS 值
- `mean_cts`：各簇 CTS 的算术均值

**输出：**

- `tables/target_spectrum_long.csv`
- `tables/target_landscape.csv`

---

## 8. 类似物多靶性（Promiscuity）量化

在 CTS 聚合之前，对每个类似物单独量化其 DrugCLIP Top-K 列表的「多靶倾向」，用于后续 `promiscuity-associated` 分型与 TPS 惩罚。

对化合物 i 的 Top-K hit 列表，基于 score 的 softmax 概率 \(p_j\)：

**（1）归一化熵**

\[
H_{\text{norm}} = \frac{-\sum_j p_j \log p_j}{\log n_{\text{hits}}}
\]

**（2）Score 衰减斜率**

对 \(\log(\text{rank})\) 与 \(\log(\text{score})\) 做线性回归，取斜率的**相反数**（衰减越慢 → 值越大 → 多靶倾向越强）。

**（3）有效靶点数**

\[
N_{\text{eff}} = \frac{1}{\sum_j p_j^2}
\]

**多靶判定规则：**

三项指标在**当前分析集合内**均 ≥ 第 **75 百分位**（`promiscuity_percentile = 0.75`）时，标记 `is_promiscuous = True`。**三项须同时满足**（AND 逻辑）。

**输出：** `tables/promiscuity_metrics.csv`

---

## 9. 靶点分型（六类 + 兜底）

`TargetClassifier` 对每个靶点 t 可赋予**多个并存标签**（非互斥）。

### 9.1 辅助量

- **簇覆盖率** `coverage = n_clusters_present / n_clusters`（CTS > 0 的簇数占比）
- **特异性** `specificity = best_cts / (Σ CTS + ε)`
- **CTS 高分位阈值** `cts_threshold = quantile(mean_cts, 0.75)`

### 9.2 分型规则

| 类型 | 英文标签 | 判定条件 |
|------|----------|----------|
| 骨架保守型 | `scaffold-conserved` | `coverage ≥ 0.6` 且 `mean_cts ≥ cts_threshold` |
| 簇特异型 | `cluster-specific` | `specificity > 0.6` 且 `best_cts > mean_cts × 1.2` |
| 单分子特异型 | `analog-specific` | 仅 ≤1 个类似物在 DrugCLIP 中出现该靶点 |
| 分歧敏感型 | `divergence-sensitive` | ≥3 个簇；Spearman(簇距离代理, CTS) 且 \|ρ\| > 0.6 |
| 多靶关联型 | `promiscuity-associated` | 支持该靶的类似物中 ≥50% 被标为多靶，或加权多靶分 ≥ P80 |
| 低置信复发型 | `low-confidence recurrent` | ≥2 簇有 CTS>0，但 `mean_cts < 0.5 × cts_threshold` |
| 未分类 | `unclassified` | 以上均不满足时的兜底 |

**默认阈值：**

| 参数 | 值 |
|------|-----|
| `cluster_coverage_thresh` | 0.6 |
| `specificity_thresh` | 0.6 |
| `spearman_thresh` | 0.6 |
| `cts_top_quantile` | 0.75 |
| `promiscuity_analog_fraction` | 0.50 |
| `promiscuity_target_percentile` | 0.80 |

---

## 10. 靶点优先级评分（TPS）

**Target Priority Score（TPS）** 综合 CTS 景观、簇覆盖率、排名稳定性及多靶惩罚，对靶点降序排列。

默认权重（Scaffold C 配置）：

| 组分 | 参数 | 权重 |
|------|------|------|
| 簇覆盖率 | `w_coverage` | 0.35 |
| 最佳 CTS | `w_best_cts` | 0.25 |
| 平均 CTS | `w_mean_cts` | 0.20 |
| 排名稳定性 | `w_rank_stability` | 0.10 |
| 多靶惩罚 | `w_promiscuity_penalty` | 0.10 |

靶点级排名稳定性（跨所有支持类似物）：

\[
\text{rank\_stab} = 1 - \frac{\text{std(ranks)}}{\text{top\_k}} \quad (\geq 2 \text{ 个 rank 时；否则为 0})
\]

\[
\text{TPS} = w_{\text{cov}} \cdot \text{coverage} + w_{\text{best}} \cdot \text{best\_cts} + w_{\text{mean}} \cdot \text{mean\_cts} + w_{\text{stab}} \cdot \max(\text{rank\_stab}, 0) - w_{\text{pen}} \cdot \mathbb{1}[\text{promiscuity-associated}]
\]

**输出：** `tables/target_priority.csv`（含 target, tps, types, best_rank, warnings 等）

---

## 11. 权重敏感性分析

为评估 CTS/TPS 结论对权重选择的稳健性，`WeightSensitivityAnalyzer` 在预设权重组合下重复计算，并报告：

### 11.1 CTS 权重预设

| 预设名 | (α, β, γ, δ) |
|--------|-------------|
| default | (0.4, 0.3, 0.2, 0.1) |
| recurrence_heavy | (0.6, 0.2, 0.1, 0.1) |
| rank_heavy | (0.2, 0.5, 0.2, 0.1) |
| score_heavy | (0.2, 0.2, 0.5, 0.1) |
| balanced | (0.25, 0.25, 0.25, 0.25) |

### 11.2 TPS 权重预设

| 预设名 | (coverage, best, mean, stab, pen) |
|--------|-----------------------------------|
| default | (0.35, 0.25, 0.20, 0.10, 0.10) |
| coverage_heavy | (0.55, 0.20, 0.15, 0.05, 0.05) |
| cts_heavy | (0.20, 0.40, 0.25, 0.10, 0.05) |
| stability_heavy | (0.25, 0.20, 0.20, 0.25, 0.10) |

### 11.3 稳健性指标

- **Top-20 Jaccard 相似度**：各 preset 下 Top-20 靶点集合与 default 的 Jaccard 系数
- **TPS Spearman ρ**：各 preset 下 TPS 向量与 default 的 Spearman 相关系数
- **Stable core**：所有 preset 下均进入 Top-20 的靶点交集

**输出：** `tables/weight_sensitivity.csv`，Fig5 可视化

---

## 12. 可视化

Scaffold-aware Fishing 主流程自动生成以下标准图（PDF，300 dpi）：

| 图号 | 文件名 | 内容 |
|------|--------|------|
| Fig1 | `fig1_analog_consensus_heatmap.pdf` | 共识距离热图（RWC 配色） |
| Fig1b | `fig1b_analog_cluster_pca.pdf` | PCA 结构散点 + 簇范围圈 |
| Fig2 | `fig2_target_cluster_landscape.pdf` | 靶点 × 簇 CTS 热图 |
| Fig3 | `fig3_target_type_distribution.pdf` | 六类靶点计数柱状图 |
| Fig4 | `fig4_target_cluster_network.pdf` | 簇—靶二分网络（边透明度 ∝ CTS） |
| Fig5 | `fig5_weight_sensitivity.pdf` | TPS 权重 preset 的 Top-20 Jaccard |

各主图均配有独立 legend PDF。

### 12.1 PCA 结构散点图（Fig1b）细节

**特征构造（与聚类距离不同，用于降维可视化）：**

各模态经 StandardScaler 标准化后，按权重平方根缩放并拼接：

\[
\mathbf{X} = \Big[\sqrt{w_M/W}\cdot \text{Scaler}(\mathbf{M}) \;\|\; \sqrt{w_C/W}\cdot \text{Scaler}(\mathbf{C}) \;\|\; \sqrt{w_G/W}\cdot \text{Scaler}(\mathbf{G})\Big]
\]

**PCA：** `sklearn.decomposition.PCA(n_components=2, random_state=0)`

**可视化元素：**

- 背景 14 个非高亮类似物：按所属结构簇着色（α = 0.72）
- 高亮 3 个分析分子：HY-W011209 红 `#E64B35`；HY-B0069 / HY-A0005 天蓝 `#38a5e6`
- **簇范围圈**：圆心 = 簇内 PC 坐标质心；半径 = `max(质心距) × 1.20 + 0.5`；填充色与边框色同簇，填充透明度 0.18
- 坐标轴：仅左/下轴线，线宽 = `SPINE_LW × 0.7`

### 12.2 辅助分析图（非主 pipeline 自动生成）

| 图 | 脚本 | 内容 |
|----|------|------|
| 四靶点 z-score 热图 | `plot_scaffold_C_drugclip_4target_heatmap.py` | KITH / PHGDH / PNPH / NOS1 |
| 排名二分网络 | `plot_scaffold_C_drugclip_rank_network.py` | 化合物—靶点，线宽 ∝ 排名 |

---

## 13. 软件环境与可复现性

### 13.1 主要依赖

| 组件 | 版本/来源 |
|------|-----------|
| Python | 3.x |
| RDKit | Morgan 指纹 |
| PyTorch + Transformers | ChemBERTa |
| scikit-learn | PCA、Silhouette、StandardScaler |
| SciPy | 层次聚类、Spearman |
| matplotlib | 出图（Arial/Helvetica；中文图用 Noto Sans CJK） |
| DrugCLIP | 独立 Conda 环境 `drugclip` |
| GNEprop | 独立 Conda 环境 `gneprop` |

### 13.2 Scaffold C 完整参数表

| 类别 | 参数 | Scaffold C 值 |
|------|------|---------------|
| 标识 | `scaffold_id` | Scaffold_C |
| 输出 | `out_dir` | `scaffold_aware_fishing/outputs/scaffold_C_real` |
| DrugCLIP | `top_k` | 100 |
| Morgan | radius / bits | 2 / 2048 |
| ChemBERTa | model | DeepChem/ChemBERTa-77M-MLM |
| 距离融合 | 权重 | 各 1/3；归一化 minmax |
| 聚类 | method / cut / linkage | auto / silhouette / average |
| CTS | α, β, γ, δ | 0.4, 0.3, 0.2, 0.1 |
| TPS | 五组分权重 | 0.35, 0.25, 0.20, 0.10, 0.10 |
| PCA 背景 | `pca_background_csv` | 17 化合物 CSV |
| 缓存 | `skip_if_cached` | true |

### 13.3 随机种子

- PCA：`random_state = 0`
- Gap statistic Bootstrap：`random_state = 42`
- 配置项 `random_state = 42`（全局默认）

---

## 14. 输出文件目录

```
{out_dir}/
├── embeddings/                    # 主输入嵌入
├── embeddings_pca_background/     # PCA 背景嵌入
├── distance/consensus_distance.csv
├── clustering/
│   ├── cluster_cut_report.json
│   └── consensus_distance.npy
├── drugclip/{compound_id}.csv     # 每分子 Top-100
├── figures/                       # Fig1–Fig5 + legends
├── tables/
│   ├── cluster_assignments.csv
│   ├── target_spectrum_long.csv
│   ├── target_landscape.csv
│   ├── target_priority.csv
│   ├── promiscuity_metrics.csv
│   ├── weight_sensitivity.csv
│   ├── pca_coordinates.csv
│   └── pca_coordinates_background.csv
├── run_metadata.json
└── scaffold_aware_fishing_narrative.md        # 按类型汇总的解读模板
```

---

## 15. 方法学写作建议（论文用语）

在正文中可按以下逻辑组织（示例段落结构）：

1. **研究对象**：说明 Scaffold C 类似物系列及分析子集（如 3 个代表分子 / 全 17 个）。
2. **结构域**：三模态嵌入 → min-max 归一化共识距离 → 层次聚类 + silhouette 选 k。
3. **靶点域**：DrugCLIP 对全 pocket 库 batch 预测，每分子保留 Top-100；靶点 ID 来自 pocket 命名。
4. **桥接层**：CTS 四组分加权聚合，得到簇水平靶点谱与景观矩阵。
5. **解读层**：六类分型 + TPS 排序 + 多靶性过滤 + 权重敏感性验证。
6. **可视化**：共识距离热图、PCA 结构簇（背景 17 + k=3 圈）、CTS 景观、排名网络等。
7. **注意事项**：当分析子集 n<4 时主流程聚类退化为单簇，但 PCA 仍可在全系列上展示 3 个结构簇；二者服务于不同目的，应分别描述。

---

## 16. 引用与软件标识

撰写论文时建议引用：

- **DrugCLIP**：药物—靶点结合预测模型及 checkpoint
- **ChemBERTa-77M-MLM**：SMILES 预训练 Transformer
- **GNEprop**：图神经网络分子表示（若启用）
- **RDKit**：Morgan 指纹

Scaffold-aware Fishing 软件包路径：`/data/Virus/poxvirus/scaffold_aware_fishing/`

---

*文档版本：与 Scaffold-aware Fishing 代码库同步（Scaffold C real 分析配置）。如有参数变更，以 `scaffold_aware_fishing/config.py` 及对应 YAML 为准。*
