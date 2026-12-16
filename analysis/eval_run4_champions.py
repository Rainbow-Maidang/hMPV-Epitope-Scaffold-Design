import os, json, time
import numpy as np
import pandas as pd
import pyrosetta
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

RUN_DIR = "/data/wzt/projects/hmpv_scaffold/run4_asym_globular"
REF_PDB = "/data/wzt/projects/hmpv_scaffold/6W16_clean.pdb"
# 复用 Run 1 已经松弛完成的天然阳性对照 PDB，省去重复松弛时间并确保基准完全一致
NATIVE_REL_CACHE = "/data/wzt/projects/hmpv_scaffold/run1_mpv458_helix/TOP10_COMPLEX_RELAXED/00_Native_6W16_relaxed.pdb"
OUT_CPLX_DIR = os.path.join(RUN_DIR, "PASSED_COMPLEX_RELAXED")
os.makedirs(OUT_CPLX_DIR, exist_ok=True)

AA3TO1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
    "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
    "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"
}

def kabsch_align(P, Q):
    """Kabsch 刚体最优叠合：计算将预测支架表位 P 旋转平移对齐到天然晶体表位 Q 所需的变换矩阵"""
    P_mean, Q_mean = P.mean(0), Q.mean(0)
    Pc, Qc = P - P_mean, Q - Q_mean
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    return R, P_mean, Q_mean

def get_ca_dict(pdb_path):
    """读取 PDB 中所有主链 Cα 原子坐标与顺序列表"""
    ca, order, seen = {}, [], set()
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[16] in (" ", "A") and line[12:16].strip() == "CA":
                key = (line[21], int(line[22:26]))
                if key not in seen:
                    seen.add(key)
                    order.append(key)
                    ca[key] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return ca, order

def extract_chain_lines(pdb_path, chains):
    """从参考 PDB 提取指定链的全部重原子行，并同时提取其单字母氨基酸序列（供 AlphaFold3 输入）"""
    out = {c: [] for c in chains}
    seqs = {c: [] for c in chains}
    seen_res = {c: set() for c in chains}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM") or line[21] not in out or line[16] not in (" ", "A"):
                continue
            atom = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if atom.startswith("H") or elem == "H":
                continue
            ch = line[21]
            out[ch].append(line[:16] + " " + line[17:])
            if atom == "CA":
                rk = (int(line[22:26]), line[26])
                if rk not in seen_res[ch]:
                    seen_res[ch].add(rk)
                    seqs[ch].append(AA3TO1.get(line[17:20].strip(), "X"))
    return out, {c: "".join(v) for c, v in seqs.items()}

def build_aligned_complex(af2_pdb, R, P_mean, Q_mean, ab_lines, out_pdb):
    """将 AF2 单体支架按表位坐标变换后，与完整 MPV458 Fab(H,L) 拼装为待打分的三链复合物 PDB"""
    scaf_lines = []
    with open(af2_pdb) as f:
        for line in f:
            if not line.startswith("ATOM") or line[16] not in (" ", "A"):
                continue
            atom = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if atom.startswith("H") or elem == "H":
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            txyz = (xyz - P_mean) @ R.T + Q_mean
            # 按 PDB 固定列宽写入变换后的新坐标，并统一设支架链号为 A
            scaf_lines.append(line[:16] + " " + line[17:21] + "A" + line[22:30] + f"{txyz[0]:8.3f}{txyz[1]:8.3f}{txyz[2]:8.3f}" + line[54:])
    with open(out_pdb, "w") as out:
        out.writelines(scaf_lines)
        out.write("TER\n")
        for ch in ["H", "L"]:
            out.writelines(ab_lines[ch])
            out.write("TER\n")
        out.write("END\n")

def relax_and_score(in_pdb, relaxed_pdb, scorefxn):
    """坐标约束 FastRelax 消除刚体微小摩擦 + InterfaceAnalyzerMover(链1 vs 链2+3) 算全套界面物理指标"""
    t0 = time.time()
    if os.path.exists(relaxed_pdb) and os.path.getsize(relaxed_pdb) > 10000:
        pose = pyrosetta.pose_from_pdb(relaxed_pdb)
    else:
        pose = pyrosetta.pose_from_pdb(in_pdb)
        relax = FastRelax(scorefxn, 1)
        relax.constrain_relax_to_start_coords(True)   # 约束主链骨架不乱漂，只让界面侧链充分弛豫找到最佳氢键
        relax.coord_constrain_sidechains(False)
        relax.max_iter(200)
        relax.apply(pose)
        pose.dump_pdb(relaxed_pdb)

    # PyRosetta 2026 Overload 17：固定第 1 条链(A 支架)，将第 2+3 条链(H+L 抗体)作为一个整体拉开计算界面结合能
    fixed_chains = pyrosetta.rosetta.std.set_int_t()
    (fixed_chains.add if hasattr(fixed_chains, "add") else fixed_chains.insert)(1)
    iam = InterfaceAnalyzerMover(fixed_chains, False, scorefxn, True, True, True, False, False)
    iam.set_compute_interface_sc(True)
    iam.apply(pose)

    dg = float(iam.get_interface_dG())
    dsasa = float(iam.get_interface_delta_sasa())
    packstat = float(iam.get_interface_packstat())
    data = iam.get_all_data()
    sc = float(getattr(data, "sc_value", np.nan))
    hbonds = int(getattr(data, "interface_hbonds", -1))
    buns = int(getattr(data, "delta_unsat_hbonds", -1))
    dg_sasa = (dg / dsasa * 100.0) if dsasa > 1e-6 else np.nan
    return {
        "dG": round(dg, 2), "dSASA": round(dsasa, 1), "dG_dSASA": round(dg_sasa, 2),
        "SC": round(sc, 3), "Hbonds": hbonds, "BUNS": buns, "PackStat": round(packstat, 3),
        "Sec": round(time.time() - t0, 1),
    }

def main():
    pyrosetta.init("-mute all -ignore_unrecognized_res -ignore_zero_occupancy false -ex1 -ex2aro")
    scorefxn = pyrosetta.get_fa_scorefxn()

    df_all = pd.read_csv(os.path.join(RUN_DIR, "summary_all.csv"))
    with open(os.path.join(RUN_DIR, "motif_meta.json")) as f:
        meta = json.load(f)

    # 筛选出 Run 4 中所有通过全部安检门（球状 + 0撞车 + 折叠精准 + 成药全绿）的冠军设计
    champs = df_all[df_all["PASS_ALL"]].reset_index(drop=True)
    ref_ca, _ = get_ca_dict(REF_PDB)
    ref_lines, ref_seqs = extract_chain_lines(REF_PDB, ["A", "H", "L"])
    ab_lines = {"H": ref_lines["H"], "L": ref_lines["L"]}

    # 1. 计算天然 6W16 阳性对照（优先复用 Run 1 已松弛文件，5 秒完成）
    native_rel = NATIVE_REL_CACHE if os.path.exists(NATIVE_REL_CACHE) else os.path.join(OUT_CPLX_DIR, "00_Native_6W16_relaxed.pdb")
    native_raw = os.path.join(OUT_CPLX_DIR, "00_Native_6W16_raw.pdb")
    if not os.path.exists(native_rel):
        with open(native_raw, "w") as out:
            for ch in ["A", "H", "L"]:
                out.writelines(ref_lines[ch]); out.write("TER\n")
            out.write("END\n")

    print(f"开始 Run 4 真球状冠军 PyRosetta 复合物物理终审（阳性对照 + {len(champs)} 个全绿球状冠军）...", flush=True)
    nat_m = relax_and_score(native_raw, native_rel, scorefxn)
    if os.path.exists(native_raw): os.remove(native_raw)
    print(f"  [00/{len(champs):02d}] Native_6W16_WT (阳性对照) | dG={nat_m['dG']:6.2f} | dSASA={nat_m['dSASA']:6.1f} | SC={nat_m['SC']:.3f} | Hb={nat_m['Hbonds']:2d} | BUNS={nat_m['BUNS']:2d} ({nat_m['Sec']}s)", flush=True)

    results = [{"Design_ID": "Native_6W16_WT", "Len": len(ref_seqs["A"]), "Rg": np.nan, "LRC": np.nan, "pLDDT": np.nan, "scRMSD": 0.0, **nat_m}]
    af3_jobs = []

    # 2. 对每个真球状全绿冠军组装复合物、松弛打分，并打包进 AlphaFold3 批量 JSON
    for idx, row in champs.iterrows():
        did = row["Design_ID"]
        info = meta[row["Scaffold"]]
        pred_ca, pred_order = get_ca_dict(row["AF2_PDB"])
        P = np.array([pred_ca[pred_order[i]] for i in info["hal_0idx"]])
        Q = np.array([ref_ca[(str(c), int(r))] for c, r in info["ref_idx"]])
        R, P_mean, Q_mean = kabsch_align(P, Q)

        raw_pdb = os.path.join(OUT_CPLX_DIR, f"{idx+1:02d}_{did}_raw.pdb")
        rel_pdb = os.path.join(OUT_CPLX_DIR, f"{idx+1:02d}_{did}_MPV458_relaxed.pdb")
        build_aligned_complex(row["AF2_PDB"], R, P_mean, Q_mean, ab_lines, raw_pdb)
        m = relax_and_score(raw_pdb, rel_pdb, scorefxn)
        if os.path.exists(raw_pdb): os.remove(raw_pdb)
        print(f"  [{idx+1:02d}/{len(champs):02d}] {did:<20} | Rg={row['Rg']:5.2f} | LRC={int(row['LR_Contacts']):3d} | dG={m['dG']:6.2f} | SC={m['SC']:.3f} | Hb={m['Hbonds']:2d} | BUNS={m['BUNS']:2d} ({m['Sec']}s)", flush=True)

        results.append({
            "Design_ID": did, "Len": int(row["Length"]), "Rg": row["Rg"], "LRC": int(row["LR_Contacts"]),
            "pLDDT": row["pLDDT"], "scRMSD": row["scRMSD"], **m
        })

        # 构造 AlphaFold3 网页版官方标准 JSON 任务（支架 + MPV458 重链 + 轻链）
        af3_jobs.append({
            "name": f"hmpv_run4_globular_{did}_MPV458",
            "modelSeeds": [],
            "sequences": [
                {"proteinChain": {"sequence": str(row["Sequence"]).strip(), "count": 1}},
                {"proteinChain": {"sequence": ref_seqs["H"], "count": 1}},
                {"proteinChain": {"sequence": ref_seqs["L"], "count": 1}},
            ],
            "dialect": "alphafoldserver",
            "version": 1,
        })

    out_csv = os.path.join(RUN_DIR, "pyrosetta_globular_scores.csv")
    out_json = os.path.join(RUN_DIR, "af3_run4_globular_jobs.json")
    res_df = pd.DataFrame(results)
    res_df.to_csv(out_csv, index=False)
    with open(out_json, "w") as f:
        json.dump(af3_jobs, f, indent=2)

    print("\n" + "=" * 102)
    print("【Run 4 真球状支架 PyRosetta 复合物物理打分 vs 天然 6W16 阳性对照】")
    print("=" * 102)
    show_cols = ["Design_ID", "Len", "Rg", "LRC", "pLDDT", "scRMSD", "dG", "dSASA", "SC", "Hbonds", "BUNS", "PackStat"]
    print(res_df[show_cols].to_string(index=False))
    print("=" * 102)
    print(f"复合物松弛 PDB : {OUT_CPLX_DIR}/")
    print(f"AF3 一键上传包 : {out_json}  (下载后直接去 alphafoldserver.com 点 Upload JSON！)")

    # 自动打印冠军 #1 的 ChimeraX 3D 展示命令（黑底 + 绿色球状支架 + 金色表位 + 蓝色抗体 + 蓝色界面氢键）
    c0 = champs.iloc[0]
    m0 = meta[c0["Scaffold"]]
    h_s, h_e = m0["hal_idx"][0][1], m0["hal_idx"][-1][1]
    print(f"\nChimeraX 验货提示：下载 {OUT_CPLX_DIR}/01_{c0['Design_ID']}_MPV458_relaxed.pdb 拖进 ChimeraX，敲下面一整行：")
    print(f"  set bgColor black; color /A mediumseagreen; color /A:{h_s}-{h_e} gold; color /H,L dodgerblue; hbonds /A restrict /H,L reveal true color deepskyblue radius 0.12 log true; view /A")

if __name__ == "__main__":
    main()
