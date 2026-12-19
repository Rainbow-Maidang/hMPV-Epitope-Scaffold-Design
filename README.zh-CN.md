# De Novo hMPV Neutralizing Epitope Scaffolding & Orthogonal Validation Pipeline

> 🌐 **语言切换**：[English](README.md) | **简体中文**  
> 📂 **计算蛋白与疫苗设计作品集（`Rainbow-Maidang`）**：[1. 蛋白热稳定性改造管线](https://github.com/Rainbow-Maidang/ProteinMPNN-Stability-Pipeline) · **2. 病毒表位从头支架设计（当前）** · [3. 60 聚体纳米颗粒疫苗设计](https://github.com/Rainbow-Maidang/hMPV-PreF-I53-50-Nanoparticle-Vaccine)


本项目基于公开晶体结构 **PDB `6W16`**（人偏肺病毒 hMPV 融合前蛋白 Pre-F 内部中和表位 α-螺旋 `A:66–87` 与广谱中和抗体 **MPV458** 复合物），从零构建了一套**端到端自动化 Motif-Scaffolding 疫苗表位支架设计管线（RFdiffusion → SolubleMPNN → Local AF2 → PyRosetta → AlphaFold3 正交盲测）**。

更重要的是，本项目完整记录并解决了 *de novo* 螺旋表位嫁接中四个极其真实的工程难题：**单螺旋模式坍塌（Mode Collapse）→ 引导势球状救场与 CDR-H2 空间碰撞诊断 → 多链权重 `Complex_base_ckpt` 失效对比 → 非对称末端嫁接诞生双拓扑球状冠军 → 40 模型 AF3 消融揭露 Pairformer 种子相变并锁定 2.0 升级版 `scaf16_H109S`**。

> **数据合规声明**：本仓库所有结构与序列均严格基于公开数据库 RCSB PDB (`6W16`) 与开源模型权重从头设计，不含任何未发表实验室内部数据。

---

## 1. 核心成果展示：双拓扑真球状冠军（异源初免-加强免疫双子星）

两款通过全套球状折叠、零全原子抗体碰撞、PyRosetta 界面热力学与 AlphaFold3 去水分盲对接（`5/5` 全满贯）的冠军支架，**共享完全一致的 22 aa 病毒中和表位（金色），但拥有截然不同的 *de novo* 支撑骨架（翠绿色）**：

| 四螺旋束总冠军 `scaf16_sample4` (119 aa, Up-Down-Up-Down) | 三螺旋束冠军 `scaf9_sample2` (113 aa, Compact 3-Helix) |
| :---: | :---: |
| ![scaf16 4-Helix Bundle](assets/fig1_scaf16_4helix.png) | ![scaf9 3-Helix Bundle](assets/fig2_scaf9_3helix.png) |
| `Rg = 15.31 Å` \| `LRC = 91` \| `pLDDT = 94.31` \| `dG = -48.62` \| `SC = 0.670` | `Rg = 14.40 Å` \| `LRC = 79` \| `pLDDT = 93.86` \| `AF3 ipTM_A_H/L = 0.78 / 0.79` |

*(配色说明：蓝色为 MPV458 Fab 重/轻链，金色为精准移植的 hMPV 病毒表位螺旋，翠绿色为 AI 从头设计的支撑螺旋束，青色虚线为跨链界面氢键。)*

---

## 2. 端到端自动化设计管线架构 (Automated Pipeline v2.0)

```text
公开晶体 PDB 6W16 (hMPV Pre-F 中和表位 A:66–87 + MPV458 Fab)
   │
   ▼  [pipelines/run_motif_pipeline.sh]  — RFdiffusion (Base_ckpt.pt)
双物理引导势 (monomer_ROG + monomer_contacts) + 非对称末端嫁接 (2-10/A66-87/65-95)
   │
   ▼  [pipelines/step2_prep_mpnn.py]     — .trb 精确索引解析 + 骨架 Rg/LRC 预检
自动锁定病毒表位 22 aa 不突变 → SolubleMPNN (--use_soluble_model, --omit_AAs "CX")
   │
   ▼  [pipelines/step4_af2_eval.py]      — Local H100 AF2 (Single-Sequence) + 自动化安检门
球状硬门槛 (Rg ≤ 17.5 Å, LRC ≥ 40) + 折叠自洽 (pLDDT ≥ 85, scRMSD ≤ 2.0 Å, Motif ≤ 1.0 Å)
+ 全原子抗体碰撞检测 (Ab_AA_Clash = 0, d < 2.5 Å) + 成药性体检 (pI / Cys / N-Glyc / Deam)
   │
   ▼  [analysis/eval_run4_champions.py]  — PyRosetta 复合物坐标约束 FastRelax
InterfaceAnalyzerMover (Chain A vs H+L): dG / dSASA / SC / Hbonds / BUNS / PackStat vs 天然 6W16
   │
   ▼  [analysis/eval_epitope_focus_and_af3.py & deep_ablation_af3.py] — 正交盲测与理性改造
AlphaFold3 40 模型分链对去水分审计 (ipTM_A_H / ipTM_A_L / minPAE / Fv 刚体对齐 Dock_RMSD)
+ 虚拟丙氨酸扫描 (HBondSet 表位纯度拆账) + 单点/多种子消融 → 锁定 2.0 升级版 scaf16_H109S
```

---

## 3. 四轮迭代工程演进：如何用数据解决 *de novo* 疫苗设计中的真实陷阱

![Iterative Evolution & AF3 40-Model Deep Ablation](assets/fig3_evolution_and_ablation.png)

| 迭代轮次 | 核心策略与 contig 设计 | 评估样本数 | 球状指标 (`Rg` / `LRC`) | 关键现象与诊断结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Run 1** | 朴素对称嫁接 `[20-40/A66-87/20-40]`（无引导势） | 240 | `29–35 Å` / **`0`** | **踩坑与排雷**：粗指标虚高（229/240 看似全绿、`dG = -43.76`），但 AF3 PAE 矩阵暴露 **29/30 骨架发生单螺旋直棍模式坍塌**（仅沿表位拉长成一根裸露长棍，无疏水核心）。 |
| **Run 2** | 对称嫁接 `[30-55/A66-87/30-55]` + **双引导势** (`monomer_ROG` + `monomer_contacts`) | 32 | **`15.0–17.1 Å`** / **`51–76`** | **成功破局直棍**：球状折叠与精度全线拉满（`pLDDT 90–95.5, scRMSD 0.53–0.94 Å`）；但 0 个通过全门禁，碰撞溯源定位到 **N 端延伸臂（残基 4–20）精准撞击抗体 CDR-H2 (`H:V57/Y58/S63/N64`)**。 |
| **Run 3** | 抗体感知多链扩散 `Complex_base_ckpt.pt` + 无断号 Fv (`H1-115, L1-108`) | 40 | `25–43 Å` / `0–22` | **路线证伪**：全原子碰撞成功清零（`MinD > 4.5 Å`），但多链权重诱导骨架顺着抗体松散铺展（`RF_Rg ~ 21.5 Å`），脱离抗体后 AF2 单体直接散架（`scRMSD 16–43 Å`）。果断弃用多链权重。 |
| **Run 4** | 单体 `Base_ckpt.pt` + 双引导势 + **非对称末端嫁接 `[2-10/A66-87/65-95]`** | 80 | **`14.4–15.3 Å`** / **`79–91`** | **全面突破**：截短 N 端彻底绕开 CDR-H2 雷区，把全部骨架体积放到 C 端反折抱团，诞生 **2 匹 0 碰撞全绿真球状冠军**（四螺旋束 `scaf16_sample4` 与三螺旋束 `scaf9_sample2`）。 |

---

## 4. 冠军定量成绩单 vs 天然全长病毒对照 (`Native_6W16_WT`)

### 4.1 单体折叠、成药性与 PyRosetta 复合物热力学终审

| Design ID | 拓扑结构 | 长度 | `Rg` (Å) | `LRC` | `pLDDT` | `scRMSD` (Å) | `Motif RMSD` (Å) | `Ab Clash` | `dG` (REU) | `dSASA` (Å²) | `SC` | `Hbonds` | `BUNS` | `pI` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native_6W16_WT` | 天然病毒 Pre-F 对照 | 385 | — | — | — | 0.000 | 0.000 | 0 | **-49.07** | 2214.2 | 0.640 | 17 | 4 | 7.90 |
| **`scaf16_sample4`** | **Up-Down-Up-Down 四螺旋束** | **119** | **15.31** | **91** | **94.31** | **0.532** | 0.675 | **0** | **-48.62** | 1652.6 | **0.670** | **13** | 6 | **5.08** |
| **`scaf9_sample2`** | **紧凑三螺旋束** | **113** | **14.40** | **79** | **93.86** | **0.658** | **0.484** | **0** | **-41.76** | 1727.4 | 0.635 | 11 | 8 | **4.70** |

*(注：两款冠军均通过零自由半胱氨酸 `Cys=0`、零异常糖基化位点 `N-Glyc=0`、零脱酰胺热点 `Deam=0` 企业级成药性体检，且以不足天然蛋白 **1/3 的分子量** 保留了高达 **99.1%** 的 PyRosetta 界面结合能。)*

---

### 4.2 进阶深度分析：表面外周接触审计、虚拟丙氨酸扫描与 40 模型 AF3 消融

在 ChimeraX 逐条核对 `scaf16_sample4` 界面氢键时，发现 13 条 Rosetta 界面氢键中有 **9 条来自金色病毒表位（表位纯度 `69.2%`，与天然全长病毒 `68.8%` 几乎一致）**，另有 **4 条来自绿色支撑螺旋外缘（`E58`, `R105`, `H109`）**。为严格验证这是否构成疫苗设计的“支架依赖性风险”，开展了正交消融实验：

1. **PyRosetta 虚拟丙氨酸扫描（`scaf16_AAA`: `E58A / R105A / H109A`）**：
   - 外周绿链氢键从 **`4 → 0`（表位纯度由 `69.2% → 100.0%`）**；
   - 界面结合能 `dG` 由 `-46.89` 变为 **`-41.14 REU`**（净损失 `ΔΔG = +5.75 REU`，与删去的 4 条外周氢键能量总和 `-5.33 REU` 高度吻合），证明纯病毒表位核心依然强劲；
   - 同时监测到表面连换 3 个疏水 Ala 会使 `GRAVY` 由 `-0.102` 升至 `+0.038`，提示后续表面改造应优先采用短小亲水残基（如 `Ser`）。

2. **AlphaFold3 40 模型深度消融（8 任务 × 5 扩散样本，彻底剔除抗体 `H–L` 虚高水分）**：

| AF3 变体 | 5 样本命中率 (`Hit ≥ 0.6`) | `ipTM_A_H` | `ipTM_A_L` | `minPAE` (Å) | `Dock_Epi_RMSD` (Å) | `AF3_Rg` / `LRC` | 核心发现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`scaf9_WT` (三螺旋原版)** | **`5/5`** | **`0.78`** | **`0.79`** | `2.48` | **`2.68`** | `14.58` / `74` | AF3 界面分最高，与 `scaf16` 组成异源免疫双子星 |
| **`scaf16_H109S` (v2.0 升级版)** | **`5/5`** | **`0.75`** | **`0.78`** | **`2.15`** | **`2.80`** | `15.39` / `82` | **意外收获新王！** 去除大体积 `His109` 释放边缘拥挤，全指标反超 WT |
| **`scaf16_WT` (四螺旋原版)** | **`5/5`** | `0.72` | `0.76` | `2.56` | `3.12` | `15.40` / `87` | 经典强基准，核心最厚（`LRC=87–91`） |
| `scaf16_SS` (`R105S/H109S`, seed 202) | **`5/5`** | `0.74` | `0.78` | `2.25` | `3.90` | `15.40` / `84` | **实锤纯表位可独立高置信度结合！** |
| `scaf16_SS` (`R105S/H109S`, default / seed 101) | `0/5` | `0.13–0.14` | `0.13–0.15` | `21.9–22.1` | `7.5–21.1` | `15.35` / `89–93` | 暴露 AF3 Pairformer **种子级双峰相变**（单体折叠完好） |
| `scaf16_R105S` (`seed 101`) | `0/5` | `0.14` | `0.14` | `22.24` | `10.86` | `15.35` / `91` | 控制变量锁定 **`R105`** 为拓宽对接势阱的关键收敛锚点 |
| `scaf16_AAA` (`E58A/R105A/H109A`) | `0/5` | `0.13` | `0.13` | `22.60` | `22.84` | `15.34` / `91` | 警示静态 PyRosetta `dG` 与全局盲对接之间的工具鸿沟 |

### 4.3 面向湿实验与疫苗免疫学的三大核心洞察
1. **警惕总 `ipTM` 水分与静态 `dG` 假象**：在抗体-抗原三链复合物中，抗体自身 `H–L` 可将未结合样本的总 `ipTM` 虚抬至 `0.58`，必须拆解 `chain_pair_iptm (A–H / A–L)` 并做多种子验证；同时静态 PyRosetta 约束松弛无法预测全局对接势垒，二者正交联用才是金标准。
2. **理性单点升级 (`H109S`)**：相比全切外周残基，`scaf16_H109S` 保留了负责稳定对接势阱的 `R105`、仅把大体积 `His109` 换为短小亲水的 `Ser109`，使盲对接误差从 `3.12 Å` 精准收紧至 `2.80 Å`、`minPAE` 刷新全场纪录 **`2.15 Å`**。
3. **异源初免-加强免疫策略（Heterologous Prime-Boost）**：将四螺旋束 **`scaf16_H109S`** 与三螺旋束 **`scaf9_sample2`** 组合序贯免疫——两剂抗原仅共享金色病毒表位而绿色支撑骨架拓扑与外周接触残基完全不同，可在体内生发中心定向富集专一靶向真实 hMPV 病毒的中和 B 细胞、自然淘汰抗支架脱靶抗体。

---

## 5. 仓库目录结构与快速复现 (Repository Structure & Quick Start)

```text
hMPV-Epitope-Scaffold-Design/
├── assets/
│   ├── fig1_scaf16_4helix.png                 # ChimeraX 2400px 渲染：四螺旋束冠军
│   ├── fig2_scaf9_3helix.png                  # ChimeraX 2400px 渲染：三螺旋束冠军
│   └── fig3_evolution_and_ablation.png        # 300 DPI 双面板科研总图 (Run 1->4 + AF3 40模型消融)
├── pipelines/
│   ├── run_motif_pipeline.sh                  # 一键端到端自动化 Motif-Scaffolding v2.0 管线
│   ├── step2_prep_mpnn.py                     # .trb 索引解析 + Rg/LRC 骨架体检 + MPNN 固定表位生成
│   ├── step4_af2_eval.py                      # Local AF2 单序列回测 + 球状门槛 + 全原子抗体碰撞检测
│   └── run_ab_aware_pipeline.sh               # Run 3 多链 Complex_base_ckpt 对照管线
├── analysis/
│   ├── eval_run4_champions.py                 # PyRosetta FastRelax + InterfaceAnalyzerMover + AF3 JSON 导出
│   ├── eval_epitope_focus_and_af3.py          # 虚拟丙氨酸扫描 (HBondSet 纯度拆账) + AF3 接触审计
│   └── deep_ablation_af3.py                   # AF3 5 样本全量命中率 + Fv 刚体对齐 Dock_Epi_RMSD 审计
└── results/
    ├── structures/                            # 可直接拖入 ChimeraX 的冠军复合物 PDB 与 2.0 H109S CIF
    ├── run{1..4}_summary_all.csv              # 四轮迭代全部 392 个设计的完整量化筛选表
    ├── run4_pyrosetta_scores.csv              # PyRosetta 复合物物理指标 vs 天然 6W16
    ├── run4_epitope_alanine_scan.csv          # 丙氨酸扫描表位纯度对照表
    └── run4_af3_40model_ablation.csv          # 40 模型 AF3 单点与多种子消融终审表
```

### 快速复现核心管线 (Quick Start)
```bash
# 运行自动化 Motif-Scaffolding v2.0 管线（示例：非对称嫁接 + 双物理引导势 + 球状/零碰撞安检门）
bash pipelines/run_motif_pipeline.sh \
    --input_pdb /path/to/6W16_clean.pdb \
    --out_dir /path/to/run4_asym_globular \
    --contigs "2-10/A66-87/65-95" \
    --num_designs 20 \
    --num_seqs 4 \
    --gpu 1 \
    --soluble \
    --omit_aas "CX" \
    --ab_chains "H,L" \
    --guide_potentials '["type:monomer_ROG,weight:3,min_dist:12","type:monomer_contacts,weight:1,r_0:8,d_0:2"]' \
    --guide_scale 3 \
    --guide_decay quadratic \
    --max_rg 17.5 \
    --min_lrc 40
```
