#!/usr/bin/env bash
set -euo pipefail  # 工程安全铁律：任何一行报错(-e)、引用未定义变量(-u)、管道中途失败(-o pipefail)立刻中止

# --- 默认参数配置 ---
GPU_ID="1"
INPUT_PDB=""
CONTIGS=""
NUM_DESIGNS="5"
NUM_SEQS="8"
MPNN_TEMP="0.1"
AB_CHAINS=""
OUT_DIR=""
USE_SOLUBLE="0"
OMIT_AAS="CX"
GUIDE_POTENTIALS=""   # RFdiffusion 物理引导势列表（留空则不启用）
GUIDE_SCALE="3"       # 引导势全局强度倍数
GUIDE_DECAY="quadratic" # 引导势衰减策略：前期用力团成球，后期归零保表位精度
MAX_RG="17.5"         # 防直棍红线 1：最大回转半径 (Å)
MIN_LRC="40"          # 防直棍红线 2：最少远程三级接触数 (|i-j|>=12 且 Cα<8Å)

# --- 三套隔离 Conda 环境与软件目录路径（无需反复 conda activate，同时显式注入各自 bin 到 PATH 防止 JAX 找不到 ptxas）---
RFDIFF_DIR="/data/wzt/software/RFdiffusion"
MPNN_DIR="/data/wzt/software/ProteinMPNN"
AF2_DIR="/data/wzt/software/BindCraft"
PIPE_DIR="/data/wzt/pipelines/motif_scaffold"

RFDIFF_BIN="/data/wzt/miniconda3/envs/rfdiff/bin"
MPNN_BIN="/data/wzt/miniconda3/envs/mpnn/bin"
AF2_BIN="/data/wzt/miniconda3/envs/BindCraft/bin"

usage() {
  echo "用法: bash run_motif_pipeline.sh --gpu 1 --input_pdb <PDB> --contigs <CONTIGS> --out_dir <DIR> [可选项]"
  echo "  --guide_potentials  RFdiffusion引导势，如 '[\"type:monomer_ROG,weight:3,min_dist:12\",\"type:monomer_contacts,weight:1,r_0:8,d_0:2\"]'"
  echo "  --guide_scale       引导势总力度 (默认: 3)"
  echo "  --guide_decay       引导势衰减曲线 constant/linear/quadratic (默认: quadratic)"
  echo "  --max_rg            球状紧致度上限 Rg Å (默认: 17.5)"
  echo "  --min_lrc           最少远程三级接触数 (默认: 40)"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)              GPU_ID="$2"; shift 2 ;;
    --input_pdb)        INPUT_PDB="$2"; shift 2 ;;
    --contigs)          CONTIGS="$2"; shift 2 ;;
    --num_designs)      NUM_DESIGNS="$2"; shift 2 ;;
    --num_seqs)         NUM_SEQS="$2"; shift 2 ;;
    --mpnn_temp)        MPNN_TEMP="$2"; shift 2 ;;
    --ab_chains)        AB_CHAINS="$2"; shift 2 ;;
    --out_dir)          OUT_DIR="$2"; shift 2 ;;
    --soluble)          USE_SOLUBLE="1"; shift 1 ;;
    --omit_aas)         OMIT_AAS="$2"; shift 2 ;;
    --guide_potentials) GUIDE_POTENTIALS="$2"; shift 2 ;;
    --guide_scale)      GUIDE_SCALE="$2"; shift 2 ;;
    --guide_decay)      GUIDE_DECAY="$2"; shift 2 ;;
    --max_rg)           MAX_RG="$2"; shift 2 ;;
    --min_lrc)          MIN_LRC="$2"; shift 2 ;;
    -h|--help)          usage ;;
    *) echo "未知参数: $1"; usage ;;
  esac
done

[[ -z "$INPUT_PDB" || -z "$CONTIGS" || -z "$OUT_DIR" ]] && usage

INPUT_PDB="$(realpath "$INPUT_PDB")"
mkdir -p "$OUT_DIR/01_rfdiff" "$OUT_DIR/02_mpnn/out"
OUT_DIR="$(realpath "$OUT_DIR")"
LOG_FILE="$OUT_DIR/pipeline.log"

if [[ ! -f "$MPNN_DIR/protein_mpnn_run.py" ]]; then
  MPNN_DIR="$(dirname "$(find /data/wzt -maxdepth 4 -name "protein_mpnn_run.py" 2>/dev/null | head -n 1)")"
fi

# 把后续所有屏幕输出同时实时记录进 pipeline.log，方便复盘与排错
exec > >(tee -a "$LOG_FILE") 2>&1

echo "======================================================================"
echo "启动全自动表位支架设计黄金流水线 v2.0 (球状引导 + 全原子防撞车 + 成药体检)"
echo "  使用显卡 : GPU $GPU_ID"
echo "  输入 PDB : $INPUT_PDB"
echo "  Contigs  : [$CONTIGS]"
echo "  引导势   : ${GUIDE_POTENTIALS:-未启用} (scale=${GUIDE_SCALE}, decay=${GUIDE_DECAY})"
echo "  球状红线 : Rg <= ${MAX_RG} Å | LR_Contacts >= ${MIN_LRC}"
echo "  规模配置 : ${NUM_DESIGNS} 骨架 x ${NUM_SEQS} 序列 = $((NUM_DESIGNS * NUM_SEQS)) 个候选设计"
echo "  MPNN模式 : Soluble=${USE_SOLUBLE} | Omit_AAs=${OMIT_AAS} | Temp=${MPNN_TEMP}"
echo "  抗体检测 : ${AB_CHAINS:-未启用}"
echo "  输出目录 : $OUT_DIR"
echo "======================================================================"

echo -e "\n[Step 1/4] 运行 RFdiffusion 生成 ${NUM_DESIGNS} 个紧凑球状支架骨架..."
RF_EXTRA_ARGS=()
if [[ -n "$GUIDE_POTENTIALS" ]]; then
  RF_EXTRA_ARGS+=("potentials.guiding_potentials=${GUIDE_POTENTIALS}")
  RF_EXTRA_ARGS+=("potentials.guide_scale=${GUIDE_SCALE}")
  RF_EXTRA_ARGS+=("potentials.guide_decay=${GUIDE_DECAY}")
fi

(
  cd "$RFDIFF_DIR"
  PATH="$RFDIFF_BIN:$PATH" CUDA_VISIBLE_DEVICES="$GPU_ID" "$RFDIFF_BIN/python" scripts/run_inference.py \
    inference.output_prefix="$OUT_DIR/01_rfdiff/scaffold" \
    inference.model_directory_path="$RFDIFF_DIR/models" \
    inference.input_pdb="$INPUT_PDB" \
    "contigmap.contigs=[${CONTIGS}]" \
    inference.num_designs="$NUM_DESIGNS" \
    ${RF_EXTRA_ARGS[@]+"${RF_EXTRA_ARGS[@]}"}
)

echo -e "\n[Step 2/4] 解析 .trb 元数据、体检球状紧致度并生成 ProteinMPNN 锁位点字典..."
PATH="$RFDIFF_BIN:$PATH" "$RFDIFF_BIN/python" "$PIPE_DIR/step2_prep_mpnn.py" \
  --rf_dir "$OUT_DIR/01_rfdiff" \
  --ref_pdb "$INPUT_PDB" \
  --out_meta "$OUT_DIR/motif_meta.json" \
  --out_fixed "$OUT_DIR/02_mpnn/fixed_positions.jsonl"

echo -e "\n[Step 3/4] 运行 ProteinMPNN 锁表位批量填序列..."
PATH="$MPNN_BIN:$PATH" "$MPNN_BIN/python" "$MPNN_DIR/helper_scripts/parse_multiple_chains.py" \
  --input_path="$OUT_DIR/01_rfdiff" \
  --output_path="$OUT_DIR/02_mpnn/parsed_pdbs.jsonl"

MPNN_EXTRA_ARGS=()
[[ "$USE_SOLUBLE" == "1" ]] && MPNN_EXTRA_ARGS+=(--use_soluble_model)
[[ -n "$OMIT_AAS" ]] && MPNN_EXTRA_ARGS+=(--omit_AAs "$OMIT_AAS")

PATH="$MPNN_BIN:$PATH" CUDA_VISIBLE_DEVICES="$GPU_ID" "$MPNN_BIN/python" "$MPNN_DIR/protein_mpnn_run.py" \
  --jsonl_path "$OUT_DIR/02_mpnn/parsed_pdbs.jsonl" \
  --fixed_positions_jsonl "$OUT_DIR/02_mpnn/fixed_positions.jsonl" \
  --out_folder "$OUT_DIR/02_mpnn/out" \
  --num_seq_per_target "$NUM_SEQS" \
  --sampling_temp "$MPNN_TEMP" \
  --seed 37 \
  --batch_size 1 \
  ${MPNN_EXTRA_ARGS[@]+"${MPNN_EXTRA_ARGS[@]}"}

echo -e "\n[Step 4/4] 运行本地 H100 AF2 回测 + 防直棍球状安检 + 全原子抗体防撞车 + 成药性体检..."
PATH="$AF2_BIN:$PATH" XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="$GPU_ID" \
  "$AF2_BIN/python" "$PIPE_DIR/step4_af2_eval.py" \
  --meta_json "$OUT_DIR/motif_meta.json" \
  --mpnn_seqs_dir "$OUT_DIR/02_mpnn/out/seqs" \
  --ref_pdb "$INPUT_PDB" \
  --out_dir "$OUT_DIR" \
  --af2_data_dir "$AF2_DIR" \
  --ab_chains "$AB_CHAINS" \
  --max_rg "$MAX_RG" \
  --min_lrc "$MIN_LRC"
