# P1 求职交付三件套：简历 STAR 量化 Bullet + 核心图表汇报页 + 10 道面试连环深挖题

> 所有数字均 100% 源自本仓库 NVIDIA L4 GPU 实跑日志（`reports/metrics/*.json`），严禁任何未经验证的夸大或虚构。

---

## 一、可直接写入简历的 3 条 STAR 量化 Bullet（中文 + 英文）

### 中文版（主轨：半导体测试 / 良率分析 YE / PIE / 工业视觉算法）
1. **数据治理与防泄漏架构**：针对 WM-811K（811,457 片晶圆 / 46,293 批次 / 989.5:1 长尾不平衡）构建端到端晶圆图缺陷检测与良率诊断开源管线；自研旧版 Pickle 兼容加载与 CSR 内存映射存储，审计发现官方划分跨批泄漏 **91 组重复缺陷图（182 片）**，设计并查集 `Lot+Hash` 零泄漏按类比例分组切分（跨集批次与哈希泄漏均降为 **0**）及双通道保密度重采样（消除 `{0,1,2}` 插值污染并还原矩形 die 物理圆对称性）。
2. **物理特征基线、PyTorch GPU 消融与低 SNR 压测**：基于极坐标径向剖面、2D-FFT 频谱各向异性、4 轴离散 Radon 投影与连通域形态学构建 56 维尺度不变特征 + LightGBM 基线（零泄漏 9 类 Macro-F1 **0.8792**，量化揭示加入 `dieSize` 捷径可虚增 **+1.33%**）；在 NVIDIA L4 GPU 实现显存常驻批量加载与 D4 群对称增强，完成轻量 `Coord-ResNet-SE`（1.97M，Macro-F1 **0.9006** / ECE **0.0020**）与 `Hybrid CNN-Transformer`（0.96M，GPU 吞吐 **52,053 wafer/s**，较 ResNet 快 **6.0 倍**）5 组对照消融；在 20% 受控随机失效低信噪比压测下，深度空间模型较传统形态学基线保持 **+8.29%** Macro-F1 优势并结合 Grad-CAM 完成 521 例误判根因拆解。
3. **DuckDB SQL 产线良率与漂移诊断**：面向全量 811K 晶圆构建 5 条 DuckDB SQL 工业诊断查询（批次良率告警、因果 20-Lot 滚动 SPC Z-score 漂移监测、FOUP 1–25 槽位效应检验、系统性超额损失 vs 随机基底帕累托拆解、63.8 万无标注池自动分流），定位 `Edge-Ring` 占系统性超额坏片损失首位（**274 万颗 die，系统占比 93.38%**），检出 **181 个 `-3σ` 级良率漂移批次**，并实证发现 FOUP 顶部 25 号槽位良率较全局均值显著偏低 **-0.41 pct pts（`z = -6.85σ`）** 且 `Scratch` 率高出内部槽位 **36%**。

### English Version (for Semiconductor YE/PIE / Test Engineering / Applied ML Resumes)
1. **Leak-Free Semiconductor Data Engineering**: Built an end-to-end wafer map defect classification and yield diagnostics pipeline on WM-811K (`811,457` wafers, `46,293` lots, `989.5:1` class imbalance); implemented legacy pickle ingestion with mmap CSR storage, uncovered **91 cross-lot exact defect-map duplicates (`182` wafers)** leaking in the official split, and engineered a Union-Find `Lot+Hash` stratified splitter (`0` lot/hash leakage) plus dual-channel area-preserving resampling eliminating `{0,1,2}` interpolation artifacts.
2. **Physics/Spectral Baseline, PyTorch GPU Ablations & Low-SNR Stress Testing**: Engineered 56 scale-invariant polar/2D-FFT/4-axis Radon/morphology features with LightGBM (`0.8792` leak-free 9-class Macro-F1; quantified `+1.33%` `dieSize` shortcut bias); trained lightweight `Coord-ResNet-SE` (`1.97M`, **`0.9006` Macro-F1**, **`0.0020` ECE**) and `Hybrid CNN-Transformer` (`0.96M`, **`52,053 wafers/s`** L4 GPU batch throughput, **6.0x faster** than ResNet) across 5 controlled ablations; under `20%` injected random-die noise, deep models outperformed handcrafted features by **`+8.29%` Macro-F1**, paired with Grad-CAM root-cause analysis over `521` test errors.
3. **DuckDB SQL Yield & Excursion Diagnostics**: Authored 5 DuckDB SQL queries over all `811K` wafers for lot rollups, causal 20-lot rolling SPC drift detection (**`181` `-3σ` excursions**), systematic-vs-random die-loss Pareto (**`Edge-Ring`: `2.74M` excess lost dies, `93.38%` systematic**), unlabeled pool triage, and FOUP slot `1–25` positional analysis, uncovering a statistically significant **Slot 25 yield drop of `-0.41 pp` (`z = -6.85σ`)** with `+36%` elevated `Scratch` incidence.

---

## 二、1 页核心可视化汇总（面试投屏 2 分钟讲稿路线）

仓库 `reports/figures/` 下 5 张自动生成高清图按「**模型消融 → 抗噪极限 → 类别误差 → 产线 SQL 洞察 → Bad Case 归因**」串联：

1. **[fig01_model_ablation_comparison.png](figures/fig01_model_ablation_comparison.png)**（20 秒）：一图展示 8 组真实实验（M0 物理基线 vs `dieSize` 捷径 vs Naive 泄漏对照，以及 M1 Plain-CE / No-D4 / No-Coord / Full 与 M2 Hybrid ViT），直接引出「D4 物理对称性最关键、Plain-CE 校准最优、dieSize 存在 +1.33% 捷径」三条硬核结论。
2. **[fig02_low_snr_degradation.png](figures/fig02_low_snr_degradation.png)**（25 秒）：左图展示 `0%→20%` 随机失效噪声下 M1/M2 对 M0 的 Macro-F1 优势从 `+1.19%` 扩大到 `+8.29%`；右图展示 ECE 校准漂移及 M2 在重噪声下的校准韧性。
3. **[fig03_confusion_matrices.png](figures/fig03_confusion_matrices.png)**（20 秒）：并排 9×9 归一化混淆矩阵，直指 `Edge-Ring`/`Near-full`/`Center` 均已逼近 `0.95–1.00`，而 `Scratch`（18–19% 漏检为 `none`）和 `Loc` 是全行业共性难点。
4. **[fig04_sql_yield_diagnostics.png](figures/fig04_sql_yield_diagnostics.png)**（30 秒）：三联产线 YE 仪表盘——最吸睛的是左图 **FOUP Slot 1/2 与 24/25 红色边缘槽位良率集体下陷（Slot 25 `-0.41 pp`, `-6.85σ`）**，中图 **`Edge-Ring` 占 274 万颗系统性超额坏片帕累托**，右图高频 SPC 漂移产品掩膜排行。
5. **[fig05_bad_cases_gradcam.png](figures/fig05_bad_cases_gradcam.png)**（25 秒）：12 张高置信误判 + Grad-CAM 叠加图，直接拿 `ID 414449`（标成 Donut 实为细弧划痕）和 `ID 789973`（标成 Loc 实为直线划痕）说明真实 Fab 标注噪声与复合缺陷落地分流策略。

---

## 三、面试官最可能连环追问的 10 个硬核深挖题（基于真实代码与实跑数据）

### Q1：为什么不用 WM-811K 官方自带的 `trianTestLabel` 或常规 `train_test_split`？你们具体是怎么防泄漏的？
- **答法（落代码 `ingest.py` + `split.py`）**：我们在 Day 1 审计中跑了全量 64-bit `blake2b` 位图哈希，实测官方 `trianTestLabel` 虽然按 `lotName` 切开了（0 共享批次），但不同批次间仍存在 **91 组完全一模一样的非平凡系统缺陷图（182 片）** 跨训练/测试集泄漏；而随机分层切分更会泄漏 **21,664 对共享批次** 和 40 组缺陷哈希。
- **关键边界细节**：不能无脑对全量哈希做去重，因为同一产品掩膜的 **100% 良片（`n_fail=0`）** 和 **100% 全死片（`n_pass=0`）** 天然位图完全一致。我们在 `build_leak_groups` 里用并查集只合并「相同 `lot_name`」以及「`is_defect` 且 `n_fail >= 3` 且 `n_pass >= 1` 的相同 `map_hash`」，再用按类比例填充的 LPT 负载均衡算法切出精确 `70/15/15`（`121,057 / 25,947 / 25,944`），单元测试强制断言跨集 lot 与缺陷哈希重叠均为 0。

### Q2：你们预处理把不同尺寸晶圆图直接拉伸到 `64×64`，不会把图拉变形吗？而且 `{0,1,2}` 怎么缩放？
- **答法（落代码 `preprocess.py`）**：
  1. **为什么直接拉伸反而更符合物理**：WM-811K 有 344 种分辨率（如 `107×150`、`51×30`），但物理硅片本身都是圆片，阵列呈长方形只是因为单个矩形 die 的长宽比不是 1:1。如果零填充成正方形，反而会把圆片压成椭圆；直接把 `(H, W)` 映射到 `(64, 64)` 恰恰把物理硅片还原回**单位圆**，使 `Edge-Ring` 落在恒定半径 `r ≈ 1` 上。
  2. **为什么拆双通道掩码**：直接对整数 `{0,1,2}` 做双线性插值，`0`（背景）和 `2`（坏片）平均会变成 `1`（伪造良片）！我们拆成 `valid_mask = (arr > 0)` 和 `fail_mask = (arr == 2)` 两个独立浮点通道，下采样用精确重叠比例盒式面积平均（保坏片密度），上采样用分段线性插值，并用 `@lru_cache` 缓存 1D 投影矩阵做 GEMM，在 CPU 上达到 ~10,000 wafer/s。

### Q3：你提到 M0 基线发现 `+dieSize` 捷径学习，具体怎么验证的？这对产线部署有什么隐患？
- **答法（落代码 `physics_spectral.py` + `02_run_baseline.py`）**：我们将 56 维纯尺度不变物理特征（同心圆环密度、极性/向列序参量 $R_1/R_2$、32×32 2D-FFT 径向/角向谱、4 轴离散 Radon、连通域伸长率）与 4 维尺寸特征（`H, W, aspect_ratio, log_valid_dies`）物理隔离。实测加上这 4 维尺寸特征后，LightGBM 测试集 Macro-F1 从 `0.8792` 跳到 `0.8925`（`+1.33%`），因为 Fab 中某些特定产品掩膜（特定 `dieSize`）历史上高发某种机台缺陷，树模型学会了「看产品尺寸猜缺陷」。一旦新产品（新 reticle 尺寸）上线或机台整改，依赖 `dieSize` 的模型泛化会瞬间崩盘。

### Q4：你们的消融里 `Plain CE`（`0.9006`）反而比你设计的 `Class-Balanced Focal Loss`（`0.8923`）更高，且 ECE 好 22 倍，怎么解释？
- **答法（诚实硬核复盘，面试极度加分）**：这是本次实验最有价值的反直觉发现之一。第一，Focal Loss（`γ=2`）叠加上采样权重虽把部分稀疏类召回拉高了，但在 `none` 占 85.2% 的极端不平衡下，过强上调稀有类梯度导致大量轻微噪声 `none` 片被误报为 `Edge-Loc`（94 例）和 `Loc`（63 例），拉低了精密率；第二，Focal Loss 不是严格恰当评分规则（strictly proper scoring rule），会系统性把预测置信度压向中间区导致 ECE 从 `0.0020` 恶化到 `0.0445`。工程结论非常明确：**优先用校准度极佳的 Plain CE + D4 增强训练，再在验证集上针对业务召回目标做温度缩放与分类别阈值调优**，而不是盲目套 Focal Loss。

### Q5：为什么去掉 CoordConv（`no_coord`）反而让整体 Macro-F1 提升到 `0.8993`，且 `Scratch` F1 暴涨 `+5.05%`（`0.7548 -> 0.8053`）？
- **答法（物理直觉 + 架构理解）**：`CoordConv` 引入绝对坐标 `(x, y, r)` 破坏了卷积的**平移等变性（translation equivariance）**。对于中心对称或边缘对称缺陷（`Center`/`Edge-Ring`），我们的第 0 通道 `valid_die_mask` 已经显式给出了圆片边界，多层 3×3 卷积自带边界位置感知；但对于 **`Scratch`（划痕）**，它具有**平移不变性**（可以出现在晶圆任意半径和位置），强加绝对坐标反而让卷积核过拟合训练集中划痕出现的位置，削弱泛化。这解释了为什么纯空间卷积 + D4 对称增强在 `Scratch` 上表现更好。

### Q6：在 `20%` 随机坏片噪声压测下，为什么 M0 物理/形态学特征暴跌 `-37.3%`（`0.5065`），而 M1/M2 领先超过 `+8%`？
- **答法（结合你的凝聚态物理优势）**：查看 `M0_BASELINE.md` 的 Top-12 Gain 特征，前 12 个里有 7 个是 8 连通域与邻域聚类特征（如 `cc_largest_fill_ratio`、`cc_largest_frac_of_fails`、`neighbor4_fail_excess`）。当向有效 die 注入 20% 独立随机坏片噪声时，二维网格的 8 邻域随机占据概率快速逼近**二维格点逾渗阈值（2D site percolation threshold）**，原本孤立的随机坏片开始连片成巨团簇，导致连通域特征与一阶邻域自相关彻底失真；而深度 CNN/ViT 通过多尺度下采样与全局注意力对局部随机散点做了隐式空间低通滤波，保留了宏观拓扑轮廓。

### Q7：M2 Hybrid CNN-Transformer（0.96M）和 M1 Coord-ResNet-SE（1.97M）在部署时怎么选型？为什么 M2 在 CPU `bs=1` 反而比 GPU `bs=1` 更快？
- **答法（落代码 `trainer.py` 实测延迟）**：
  - M1 的 Stem 保持 `64×64` stride=1 以保护单像素划痕，计算密度高，GPU `bs=256` 吞吐 `8,716 wafer/s`；M2 先通过 3 级 stride=2 Conv-Stem 把图压成 `8×8=64` 个 Token 再过 4 层 Pre-Norm Transformer，参数减半（`0.96M`），GPU 吞吐飙到 **`52,053 wafer/s`（6.0 倍）**，CPU 批处理也快 **6.9 倍（`1,268 wafer/s`）**，且 20% 强噪声下 ECE 最优（`0.0819`）。
  - **为什么 CPU `bs=1`（`3.80 ms`）快于 GPU `bs=1`（`4.74 ms`）**：因为 0.96M 轻量网络在 `batch=1` 时单次算力极小，GPU 端受制于主机-设备同步与多算子 CUDA kernel launch 固定开销（microsecond 级累加），而现代多核 CPU 缓存命中高、零 PCIe 往返。所以 **单片实时在线分类（机台端边缘推理）直接部署 CPU INT8/FP32 或 M0 LightGBM（0.036 ms/片）；离线全厂大批量回扫部署 GPU Batch=256 M2**。

### Q8：你们怎么在 Colab 上解决 PyTorch 训练慢的问题？如果数据大到显存放不下怎么办？
- **答法（落代码 `dataset.py`）**：初期使用标准 `DataLoader(num_workers=4)` + CPU 单样本 NumPy D4 增强时，每 epoch 耗时 `~60s` 且存在大量 Python 进程 IPC 拷贝。我们测算出全量 `172,948 × 2 × 64 × 64 uint8` 仅占 `1.41 GB`（不到 L4 `23 GB` 显存的 6%），于是改写 `FastTensorLoader` 将 uint8 张量常驻显存 + `BatchWaferPreprocessor` 在 GPU 上向量化执行 D4 旋转翻转并开启 `cudnn.benchmark=True` 与 BF16 AMP，使 M2 仅需 `11.8s/epoch`（全训练 3 分钟）。如果未来工业数据集扩展到数千万片放不进显存，则应采用 **WebDataset / FFRecord 顺序分片读取 + NVIDIA DALI GPU 管线 + `persistent_workers=True`** 保持零随机 I/O。

### Q9：你们 DuckDB SQL 里的 `02_product_drift_spc.sql` 如何避免未来数据泄漏？FOUP 槽位 25 号的 `-6.85σ` 下降怎么确认不是偶然波动？
- **答法（落代码 `sql/02_product_drift_spc.sql` & `sql/03_foup_slot_effect.sql`）**：
  1. SPC 滚动基线严格使用 `ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING`（排除当前批及一切未来批），并且按产品掩膜 `product_grid` 分区、按批次号排序，要求至少累积 10 个历史基线批才触发告警，避免不同产品良率基线混算导致的误报。
  2. FOUP 25 号槽位有 `n = 32,049` 片真实晶圆，均值良率比全局均值低 `-0.4094` 个百分点，标准误极小，单样本均值检验 $z = -6.852$（双侧 $p < 10^{-11}$），且 **1–2 号底部槽位（`-2.22σ`, `-3.34σ`）与 24–25 号顶部槽位（`-2.39σ`, `-6.85σ`）呈现对称的双端下降，同时 25 号槽位 `Scratch` 率高达 `0.935%`（较内部槽位高 36%）**。这高度契合实际 Fab 中批式炉管/腔室端片热场边缘效应及 FOUP 顶底槽位机械手取放划伤的物理机制；进一步验证时应在 SQL 中按 `product_grid` 和 `lot_name` 做组内配对固定效应回归（排除部分小批次只装满 1–10 槽造成的混杂）。

### Q10：看你们的 Bad Case，`Scratch` 仍有约 18–20% 漏检成 `none`，且存在 `Random + Edge-Loc` 复合缺陷，下一步怎么迭代上产线？
- **答法（落代码 `BAD_CASE_ANALYSIS.md` + `explain.py`）**：
  1. **针对细划痕下采样稀释**：保留当前 `[valid_area, fail_area]` 双通道的同时，增加第 3 通道 **`fail_max_pool`（峰值保留下采样）**，确保 `150×150` 大掩膜上的单像素划痕在 `64×64` 中仍保持 `1.0` 响应；同时对高分辨率原图在预测为 `none` 但 Radon 线峰值超过阈值的样本触发二阶段复核。
  2. **针对复合缺陷与标签噪声**：把单标签 `Softmax` 升级为多标签 `Sigmoid BCE`（或引入 MixedWM38 混合缺陷集联合微调），使 `Random + Edge-Loc` 能同时输出两个根因；并在产线落地 `sql/05_unlabeled_monitoring.sql` 设计的**置信度分流机制**：`conf >= 0.85` 自动归类入库，`conf < 0.55` 或 `top1 - top2 < 0.20` 推入 YE 人工复判队列形成主动学习闭环。
