# De Novo hMPV Neutralizing Epitope Scaffolding & Orthogonal Validation Pipeline

> 🌐 **Language**: **English** | [简体中文](README.zh-CN.md)  
> 📂 **Computational Protein & Vaccine Design Portfolio (`Rainbow-Maidang`)**: [1. Thermostability Pipeline](https://github.com/Rainbow-Maidang/ProteinMPNN-Stability-Pipeline) · **2. Epitope Scaffold Design (Current)** · [3. 60-mer Nanoparticle Vaccine](https://github.com/Rainbow-Maidang/hMPV-PreF-I53-50-Nanoparticle-Vaccine)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![RFdiffusion](https://img.shields.io/badge/RFdiffusion-Motif%20Scaffolding-green.svg)](https://github.com/RosettaCommons/RFdiffusion)
[![SolubleMPNN](https://img.shields.io/badge/SolubleMPNN-Fixed%20Epitope-teal.svg)](https://github.com/dauparas/ProteinMPNN)
[![PyRosetta](https://img.shields.io/badge/PyRosetta-FastRelax%20%2B%20AlaScan-orange.svg)](https://www.pyrosetta.org/)
[![AlphaFold3](https://img.shields.io/badge/AlphaFold3-40--Model%20Ablation-purple.svg)](https://alphafoldserver.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Built on public crystal structure **PDB `6W16`** (the internal neutralizing α-helical epitope `A:66–87` of Human Metapneumovirus Pre-F bound to broadly neutralizing antibody **MPV458**), this repository implements an **end-to-end automated Motif-Scaffolding vaccine design pipeline (`RFdiffusion → SolubleMPNN → Local AF2 → PyRosetta → 40-Model AlphaFold3 Orthogonal Ablation`)**.

Beyond final winners, this project documents how four real-world *de novo* epitope-scaffolding failure modes were systematically diagnosed and resolved: **single-helix mode collapse → guiding-potential rescue & CDR-H2 steric clash localization → `Complex_base_ckpt` antibody-aware falsification → asymmetric terminal grafting yielding dual-topology globular champions → 40-model AF3 ablation exposing Pairformer seed phase transitions and unlocking the v2.0 upgrade `scaf16_H109S`**.

> **Data Compliance Statement**: All designs and sequences are generated strictly from public RCSB PDB entry `6W16` and open-source model weights; zero unpublished internal lab data is included.

---

## 1. Dual-Topology Globular Champions (Heterologous Prime-Boost Pair)

Both champions passed globular packing (`Rg / LRC`), zero all-atom antibody clashes, PyRosetta interface thermodynamics, and de-watered AlphaFold3 blind docking (`5/5` hits). They share the **exact 22-aa viral neutralizing epitope (gold)** mounted on **completely distinct *de novo* supporting folds (emerald green)**:

| 4-Helix Bundle Champion `scaf16_sample4` (`119 aa`, Up-Down-Up-Down) | 3-Helix Bundle Champion `scaf9_sample2` (`113 aa`, Compact 3-Helix) |
| :---: | :---: |
| ![scaf16 4-Helix Bundle](assets/fig1_scaf16_4helix.png) | ![scaf9 3-Helix Bundle](assets/fig2_scaf9_3helix.png) |
| `Rg = 15.31 Å` \| `LRC = 91` \| `pLDDT = 94.31` \| `dG = -48.62` \| `SC = 0.670` | `Rg = 14.40 Å` \| `LRC = 79` \| `pLDDT = 93.86` \| `AF3 ipTM_A_H/L = 0.78 / 0.79` |

*(Color key: blue = MPV458 Fab H/L chains, gold = grafted hMPV viral helix epitope, green = de novo supporting scaffold, cyan dashes = inter-chain hydrogen bonds.)*

---

## 2. End-to-End Automated Pipeline Architecture (v2.0)

```text
Public Crystal PDB 6W16 (hMPV Pre-F Epitope A:66–87 + MPV458 Fab)
   │
   ▼  [pipelines/run_motif_pipeline.sh]  — RFdiffusion (Base_ckpt.pt)
Dual physical guiding potentials (monomer_ROG + monomer_contacts) + Asymmetric grafting (2-10/A66-87/65-95)
   │
   ▼  [pipelines/step2_prep_mpnn.py]     — Exact .trb index parsing + Rg/LRC pre-screen
Lock 22-aa viral epitope → SolubleMPNN (--use_soluble_model, --omit_AAs "CX")
   │
   ▼  [pipelines/step4_af2_eval.py]      — Local H100 AF2 (Single-Sequence) + Automated QC Gate
Globular gates (Rg <= 17.5 Å, LRC >= 40) + Fold consistency (pLDDT >= 85, scRMSD <= 2.0 Å, Motif <= 1.0 Å)
+ All-atom antibody clash check (Ab_AA_Clash = 0, d < 2.5 Å) + Developability (pI / Cys / N-Glyc / Deam)
   │
   ▼  [analysis/eval_run4_champions.py]  — PyRosetta Coordinate-Constrained FastRelax
InterfaceAnalyzerMover (Chain A vs H+L): dG / dSASA / SC / Hbonds / BUNS / PackStat vs Native 6W16
   │
   ▼  [analysis/eval_epitope_focus_and_af3.py & deep_ablation_af3.py] — Orthogonal Validation & Upgrade
AlphaFold3 40-model de-watered chain-pair audit (ipTM_A_H / ipTM_A_L / minPAE / Fv-aligned Dock_RMSD)
+ Virtual Alanine Scanning (HBondSet epitope purity) + Multi-seed ablation → v2.0 Champion scaf16_H109S
```

---

## 3. Four-Round Iterative Engineering Evolution

![Iterative Evolution & AF3 40-Model Deep Ablation](assets/fig3_evolution_and_ablation.png)

| Round | Strategy & Contig Design | Evaluated | Globular (`Rg` / `LRC`) | Diagnosis & Engineering Resolution |
| :--- | :--- | :---: | :---: | :--- |
| **Run 1** | Naive symmetric `[20-40/A66-87/20-40]` (no guiding potentials) | 240 | `29–35 Å` / **`0`** | **Mode collapse caught**: naive metrics looked green (`229/240`, `dG = -43.76`), but AF3 PAE exposed **29/30 straight single-helix rods** lacking any hydrophobic core. |
| **Run 2** | Symmetric `[30-55/A66-87/30-55]` + **dual potentials** (`monomer_ROG` + `monomer_contacts`) | 32 | **`15.0–17.1 Å`** / **`51–76`** | **Rod collapse solved**: tight globular folds (`pLDDT 90–95.5, scRMSD 0.53–0.94 Å`), but 0 passed all gates; clash tracing localized **N-terminal residues 4–20 colliding directly with CDR-H2 (`H:V57/Y58/S63/N64`)**. |
| **Run 3** | Antibody-aware `Complex_base_ckpt.pt` + gapless Fv (`H1-115, L1-108`) | 40 | `25–43 Å` / `0–22` | **Route falsified**: clashes dropped to 0 (`MinD > 4.5 Å`), but complex weights caused loose antibody-hugging ribbons (`RF_Rg ~ 21.5 Å`) that unfolded in monomer AF2 (`scRMSD 16–43 Å`). Discarded. |
| **Run 4** | Monomer `Base_ckpt.pt` + dual potentials + **asymmetric `[2-10/A66-87/65-95]`** | 80 | **`14.4–15.3 Å`** / **`79–91`** | **Breakthrough**: short N-terminus completely bypassed CDR-H2 while packing all scaffold mass on the C-terminus, yielding **2 zero-clash globular champions** (`scaf16_sample4` & `scaf9_sample2`). |

---

## 4. Quantitative Champion Scorecard vs Native Viral Control (`Native_6W16_WT`)

### 4.1 Monomer Folding, Developability & PyRosetta Complex Thermodynamics

| Design ID | Topology | Len | `Rg` (Å) | `LRC` | `pLDDT` | `scRMSD` (Å) | `Motif RMSD` (Å) | `Ab Clash` | `dG` (REU) | `dSASA` (Å²) | `SC` | `Hbonds` | `BUNS` | `pI` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native_6W16_WT` | Native Viral Pre-F | 385 | — | — | — | `0.000` | `0.000` | `0` | **`-49.07`** | `2214.2` | `0.640` | `17` | `4` | `7.90` |
| **`scaf16_sample4`** | **Up-Down-Up-Down 4-Helix** | **119** | **15.31** | **91** | **94.31** | **0.532** | `0.675` | **`0`** | **`-48.62`** | `1652.6` | **`0.670`** | **`13`** | `6` | **`5.08`** |
| **`scaf9_sample2`** | **Compact 3-Helix** | **113** | **14.40** | **79** | **93.86** | **0.658** | **`0.484`** | **`0`** | **`-41.76`** | `1727.4` | `0.635` | `11` | `8` | **`4.70`** |

*(Both champions passed zero free `Cys=0`, zero accidental `N-Glyc=0`, and zero `Deam=0` developability gates while preserving **99.1%** of native PyRosetta binding energy at **< 1/3 the molecular weight**.)*

### 4.2 Epitope Purity Audit, Virtual Alanine Scan & 40-Model AlphaFold3 Deep Ablation

ChimeraX hydrogen-bond dissection of `scaf16_sample4` showed **9/13 Rosetta H-bonds directly from the viral epitope (`69.2%` purity, matching native `68.8%`)** plus **4 peripheral scaffold contacts (`E58`, `R105`, `H109`)**. Orthogonal ablation revealed:
1. **Virtual Alanine Scan (`scaf16_AAA`: `E58A / R105A / H109A`)**: peripheral green-chain H-bonds dropped `4 → 0` (**`100%` epitope purity**) while `dG` shifted `-46.89 → -41.14 REU` (`ΔΔG = +5.75 REU`, matching the `-5.33 REU` sum of removed H-bonds), proving a strong epitope core while warning that 3 surface Alanines raise `GRAVY` (`-0.102 → +0.038`), motivating hydrophilic `Ser` substitutions.
2. **AlphaFold3 40-Model Ablation (`8 jobs × 5 diffusion samples`, strictly excluding inflated `H–L` antibody `ipTM`)**:

| AF3 Variant | 5-Sample Hit Rate (`>= 0.6`) | `ipTM_A_H` | `ipTM_A_L` | `minPAE` (Å) | `Dock_Epi_RMSD` (Å) | `AF3_Rg` / `LRC` | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`scaf9_WT` (3-Helix)** | **`5/5`** | **`0.78`** | **`0.79`** | `2.48` | **`2.68`** | `14.58` / `74` | Highest AF3 interface score; heterologous partner to `scaf16` |
| **`scaf16_H109S` (v2.0 Upgrade)** | **`5/5`** | **`0.75`** | **`0.78`** | **`2.15`** | **`2.80`** | `15.39` / `82` | **New 4-helix leader**: removing bulky `His109` relieves crowding and outperforms WT |
| **`scaf16_WT` (4-Helix)** | **`5/5`** | `0.72` | `0.76` | `2.56` | `3.12` | `15.40` / `87` | Strong baseline with deepest core (`LRC = 87–91`) |
| `scaf16_SS` (`R105S/H109S`, seed 202) | **`5/5`** | `0.74` | `0.78` | `2.25` | `3.90` | `15.40` / `84` | Proves pure viral epitope binds at high confidence independently |
| `scaf16_SS` (`default / seed 101`) | `0/5` | `0.13–0.14` | `0.13–0.15` | `21.9–22.1` | `7.5–21.1` | `15.35` / `89–93` | Exposes AF3 Pairformer **seed-level bimodal phase transition** |
| `scaf16_R105S` (`seed 101`) | `0/5` | `0.14` | `0.14` | `22.24` | `10.86` | `15.35` / `91` | Isolates **`R105`** as the docking-funnel convergence anchor |
| `scaf16_AAA` (`E58A/R105A/H109A`) | `0/5` | `0.13` | `0.13` | `22.60` | `22.84` | `15.34` / `91` | Highlights the gap between static PyRosetta `dG` and global blind docking |

### 4.3 Key Immunological & Computational Takeaways
1. **De-Watered `chain_pair_iptm` + Multi-Seed Audits**: In 3-chain Ab–Ag complexes, internal `H–L` pairing inflates global `ipTM` to `~0.58` even on completely unbound decoys — always inspect `ipTM(A–H / A–L)` across multiple seeds alongside PyRosetta.
2. **Rational Point Upgrade (`H109S`)**: Keeping docking-funnel anchor `R105` while replacing bulky `His109` with hydrophilic `Ser109` tightened blind-docking `Dock_Epi_RMSD` (`3.12 → 2.80 Å`) and set a dataset-best `minPAE = 2.15 Å`.
3. **Heterologous Prime-Boost Strategy**: Sequential immunization with 4-helix **`scaf16_H109S`** and 3-helix **`scaf9_sample2`** shares only the viral helix epitope while completely changing the scaffold topology, selectively expanding authentic anti-hMPV neutralizing B cells in germinal centers.

---

## 5. Repository Structure & Quick Start

```text
hMPV-Epitope-Scaffold-Design/
├── assets/
│   ├── fig1_scaf16_4helix.png                 # ChimeraX 2400px render: 4-helix champion
│   ├── fig2_scaf9_3helix.png                  # ChimeraX 2400px render: 3-helix champion
│   └── fig3_evolution_and_ablation.png        # 300 DPI dual-panel summary (Run 1->4 + AF3 40-model ablation)
├── pipelines/
│   ├── run_motif_pipeline.sh                  # End-to-end automated Motif-Scaffolding v2.0 pipeline
│   ├── step2_prep_mpnn.py                     # .trb index parser + Rg/LRC pre-audit + fixed-epitope JSONL
│   ├── step4_af2_eval.py                      # Local AF2 single-sequence + globular & all-atom clash gates
│   └── run_ab_aware_pipeline.sh               # Run 3 multi-chain Complex_base_ckpt control pipeline
├── analysis/
│   ├── eval_run4_champions.py                 # PyRosetta FastRelax + InterfaceAnalyzerMover + AF3 JSON export
│   ├── eval_epitope_focus_and_af3.py          # Virtual Alanine scan (HBondSet purity) + AF3 contact audit
│   └── deep_ablation_af3.py                   # AF3 5-sample hit rate + Fv-aligned Dock_Epi_RMSD audit
└── results/
    ├── structures/                            # ChimeraX-ready champion PDBs & v2.0 H109S CIF
    ├── run{1..4}_summary_all.csv            # Complete quantitative table across all 392 designs
    ├── run4_pyrosetta_scores.csv              # PyRosetta interface metrics vs Native 6W16
    ├── run4_epitope_alanine_scan.csv          # Virtual Alanine scan epitope purity audit
    └── run4_af3_40model_ablation.csv          # 40-model AF3 single-point & multi-seed ablation table
```

```bash
# Run automated Motif-Scaffolding v2.0 pipeline (asymmetric grafting + dual guiding potentials + clash gates)
bash pipelines/run_motif_pipeline.sh \
    --pdb /path/to/6W16_clean.pdb \
    --out /path/to/run4_asym_globular \
    --contigs "2-10/A66-87/65-95" \
    --num_designs 20 \
    --num_seqs 4 \
    --gpu 1 \
    --soluble \
    --omit_aas "CX" \
    --ab_chains "H,L" \
    --guide_potentials "type:monomer_ROG,weight:3,min_dist:12|type:monomer_contacts,weight:1,r_0:8,d_0:2" \
    --guide_scale 3 \
    --guide_decay quadratic \
    --max_rg 17.5 \
    --min_lrc 40
```

---

## Author

**Weng Zhitao (`Rainbow-Maidang`)** — Computational Vaccine & Protein Design Portfolio.
