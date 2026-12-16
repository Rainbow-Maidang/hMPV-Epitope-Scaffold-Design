#!/usr/bin/env bash
set -euo pipefail

GPU_ID="1"
FV_PDB="/data/wzt/projects/hmpv_scaffold/6W16_rfdiff_fv.pdb"    # 无断号抗体可变区 Fv (H1-115, L1-108)
FULL_REF_PDB="/data/wzt/projects/hmpv_scaffold/6W16_clean.pdb"  # 完整原版 Fab，用于 Step 4 终审全原子防撞车
OUT_DIR="/data/wzt/projects/hmpv_scaffold/run3_ab_aware_pilot"
NUM_DESIGNS="10"     # 先生成 10 个抗体在场球状骨架（约 5-6 分钟），验收通过后可放大到 30-50
NUM_SEQS="4"         # 每个骨架采样 4 条 SolubleMPNN 序列
SCAFFOLD_LEN="102"   # 40 + 22(表位) + 40 = 102 aa（当需要显式传 binderlen 时严格对齐）
GUIDE_SCALE="3"      # 引导势全局力度
GUIDE_DECAY="quadratic" # 二次方衰减：前期用力团成球状螺旋束，后期松手归零保表位精度
MAX_RG="17.5"        # 球状紧致度上限 Rg <= 17.5 Å
MIN_LRC="40"         # 远程三级接触下限 >= 40 对（确保有疏水核心）

RFDIFF_DIR="/data/wzt/software/RFdiffusion"
MPNN_DIR="/data/wzt/software/ProteinMPNN"
AF2_DIR="/data/wzt/software/BindCraft"
PIPE_DIR="/data/wzt/pipelines/motif_scaffold"

RFDIFF_BIN="/data/wzt/miniconda3/envs/rfdiff/bin"
MPNN_BIN="/data/wzt/miniconda3/envs/mpnn/bin"
AF2_BIN="/data/wzt/miniconda3/envs/BindCraft/bin"

mkdir -p "$OUT_DIR/01_rfdiff_raw" "$OUT_DIR/01_rfdiff" "$OUT_DIR/02_mpnn/out"
exec > >(tee -a "$OUT_DIR/pipeline.log") 2>&1

# 自动检查本地 RFdiffusion/potentials/manager.py 是否自动注入 binderlen，决定是否需要固定 40-40 长度
NEED_BLEN=$("$RFDIFF_BIN/python" -c "
import re
txt = open('$RFDIFF_DIR/rfdiffusion/potentials/manager.py').read()
auto = bool(re.search(r'kwargs\[.binderlen.\]|binderlen\s*=\s*self\.binderlen|binderlen\s*:\s*self\.binderlen', txt))
print('0' if auto else '1')
")

if [[ "$NEED_BLEN" == "1" ]]; then
  # 需要显式传 binderlen 时，用精确 102 aa 支架 (40 + 22 + 40)，杜绝长度不匹配
  CONTIG_STR="[40-40/A66-87/40-40/0 H1-115/0 L1-108]"
  POT_STR='["type:binder_ROG,binderlen:'"${SCAFFOLD_LEN}"',weight:3,min_dist:12","type:binder_ncontacts,binderlen:'"${SCAFFOLD_LEN}"',weight:1,r_0:8,d_0:4"]'
else
  # 自动注入 binderlen 时，允许两翼在 30-50 之间自由伸缩，获得更丰富的拓扑多样性
  CONTIG_STR="[30-50/A66-87/30-50/0 H1-115/0 L1-108]"
  POT_STR='["type:binder_ROG,weight:3,min_dist:12","type:binder_ncontacts,weight:1,r_0:8,d_0:4"]'
fi

echo "======================================================================"
echo "启动 Run 3「抗体在场避让模式」球状表位支架流水线 (修正版)"
echo "  使用显卡  : GPU $GPU_ID"
echo "  输入 PDB  : $FV_PDB (Step 4 终审对照完整 Fab: $FULL_REF_PDB)"
echo "  Contigs   : $CONTIG_STR (NEED_BLEN=$NEED_BLEN)"
echo "  复合物权重: Complex_base_ckpt.pt"
echo "  引导势    : $POT_STR (scale=${GUIDE_SCALE}, decay=${GUIDE_DECAY})"
echo "  规模配置  : ${NUM_DESIGNS} 骨架 x ${NUM_SEQS} 序列 = $((NUM_DESIGNS * NUM_SEQS)) 设计"
echo "  输出目录  : $OUT_DIR"
echo "======================================================================"

# [Step 1/4] 抗体在场避让 RFdiffusion：在 MPV458 Fv(H/L) 实体存在下，于表位背面生长球状多螺旋束
echo -e "\n[Step 1/4] 运行抗体在场 RFdiffusion 生成 ${NUM_DESIGNS} 个球状支架..."
(
  cd "$RFDIFF_DIR"
  PATH="$RFDIFF_BIN:$PATH" CUDA_VISIBLE_DEVICES="$GPU_ID" "$RFDIFF_BIN/python" scripts/run_inference.py \
    inference.output_prefix="$OUT_DIR/01_rfdiff_raw/scaffold" \
    inference.model_directory_path="$RFDIFF_DIR/models" \
    inference.ckpt_override_path="$RFDIFF_DIR/models/Complex_base_ckpt.pt" \
    inference.input_pdb="$FV_PDB" \
    "contigmap.contigs=${CONTIG_STR}" \
    "potentials.guiding_potentials=${POT_STR}" \
    "potentials.guide_scale=${GUIDE_SCALE}" \
    "potentials.guide_decay=${GUIDE_DECAY}" \
    inference.num_designs="$NUM_DESIGNS"
)

# [Step 1.5/4] 拆链桥接：剥离单链支架 A 供后续单体表达设计，同时过滤 .trb 仅保留病毒表位 A66-87 映射
echo -e "\n[Step 1.5/4] 剥离单链支架 A 并过滤 .trb 表位元数据..."
"$RFDIFF_BIN/python" - "$OUT_DIR/01_rfdiff_raw" "$OUT_DIR/01_rfdiff" << 'PYEOF'
import os, sys, glob, pickle

raw_dir, out_dir = sys.argv[1], sys.argv[2]
for raw_pdb in sorted(glob.glob(os.path.join(raw_dir, "scaffold_*.pdb"))):
    base = os.path.basename(raw_pdb)
    raw_trb = raw_pdb.replace(".pdb", ".trb")
    out_pdb = os.path.join(out_dir, base)
    out_trb = out_pdb.replace(".pdb", ".trb")

    # 只写出链 A（新生成的球状表位支架），去掉抗体背景链 B/C
    ca_cnt = 0
    with open(raw_pdb) as fin, open(out_pdb, "w") as fout:
        for line in fin:
            if line.startswith("ATOM") and line[21] == "A":
                fout.write(line)
                if line[12:16].strip() == "CA":
                    ca_cnt += 1
        fout.write("TER\nEND\n")

    # 过滤 .trb 里的固定位点，只保留来自原病毒 A 链的 22 个表位残基映射
    with open(raw_trb, "rb") as f:
        data = pickle.load(f)
    pairs = [
        (r, h) for r, h in zip(data.get("con_ref_pdb_idx", []), data.get("con_hal_pdb_idx", []))
        if str(r[0]) == "A"
    ]
    data["con_ref_pdb_idx"] = [p[0] for p in pairs]
    data["con_hal_pdb_idx"] = [p[1] for p in pairs]
    with open(out_trb, "wb") as f:
        pickle.dump(data, f)

    print(f"  -> {base}: 已剥离单链支架 A ({ca_cnt} aa) | 锁定病毒表位 {len(pairs)} 个残基")
PYEOF

# [Step 2/4] 解析单链 .trb 并预检骨架的回转半径 Rg 与远程三级接触数
echo -e "\n[Step 2/4] 解析 .trb 并体检球状紧致度..."
PATH="$RFDIFF_BIN:$PATH" "$RFDIFF_BIN/python" "$PIPE_DIR/step2_prep_mpnn.py" \
  --rf_dir "$OUT_DIR/01_rfdiff" \
  --ref_pdb "$FULL_REF_PDB" \
  --out_meta "$OUT_DIR/motif_meta.json" \
  --out_fixed "$OUT_DIR/02_mpnn/fixed_positions.jsonl"

# [Step 3/4] SolubleMPNN 锁死 22 aa 病毒表位，给新球状骨架填高可溶序列（禁 Cys 防聚集）
echo -e "\n[Step 3/4] 运行 SolubleMPNN 批量填序列..."
PATH="$MPNN_BIN:$PATH" "$MPNN_BIN/python" "$MPNN_DIR/helper_scripts/parse_multiple_chains.py" \
  --input_path="$OUT_DIR/01_rfdiff" \
  --output_path="$OUT_DIR/02_mpnn/parsed_pdbs.jsonl"

PATH="$MPNN_BIN:$PATH" CUDA_VISIBLE_DEVICES="$GPU_ID" "$MPNN_BIN/python" "$MPNN_DIR/protein_mpnn_run.py" \
  --jsonl_path "$OUT_DIR/02_mpnn/parsed_pdbs.jsonl" \
  --fixed_positions_jsonl "$OUT_DIR/02_mpnn/fixed_positions.jsonl" \
  --out_folder "$OUT_DIR/02_mpnn/out" \
  --num_seq_per_target "$NUM_SEQS" \
  --sampling_temp "0.1" \
  --seed 37 \
  --batch_size 1 \
  --use_soluble_model \
  --omit_AAs "CX"

# [Step 4/4] 本地 H100 AF2 单序列回测 + 球状安检 + 完整原版 Fab 全原子防撞车 + 成药性体检
echo -e "\n[Step 4/4] 运行本地 H100 AF2 回测与全原子完整 Fab 终审..."
PATH="$AF2_BIN:$PATH" XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES="$GPU_ID" \
  "$AF2_BIN/python" "$PIPE_DIR/step4_af2_eval.py" \
  --meta_json "$OUT_DIR/motif_meta.json" \
  --mpnn_seqs_dir "$OUT_DIR/02_mpnn/out/seqs" \
  --ref_pdb "$FULL_REF_PDB" \
  --out_dir "$OUT_DIR" \
  --af2_data_dir "$AF2_DIR" \
  --ab_chains "H,L" \
  --max_rg "$MAX_RG" \
  --min_lrc "$MIN_LRC"
