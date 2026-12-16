import os, sys, re, json, shutil, argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from colabdesign import mk_af_model

def parse_pdb_heavy(pdb_path):
    """读取 PDB 全部重原子（排除氢原子和次构象），返回按 CA 顺序排列的残基字典"""
    res_dict, order, seen = {}, [], set()
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM") or line[16] not in (" ", "A"):
                continue
            atom = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if atom.startswith("H") or elem == "H":
                continue
            key = (line[21], int(line[22:26]))
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            res_dict.setdefault(key, {})
            if atom not in res_dict[key]:
                res_dict[key][atom] = xyz
            if atom == "CA" and key not in seen:
                seen.add(key)
                order.append(key)
    return res_dict, order

def kabsch_align(P, Q):
    """Kabsch 刚体叠合：返回 RMSD、旋转矩阵 R、以及两个点集质心，方便把整个预测蛋白按表位叠回原病毒复合物"""
    P_mean, Q_mean = P.mean(0), Q.mean(0)
    Pc, Qc = P - P_mean, Q - Q_mean
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    rmsd = float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum(axis=1).mean()))
    return rmsd, R, P_mean, Q_mean

def calc_globularity(ca_arr):
    """计算回转半径 Rg(Å) 与 远程三级接触数 LR_Contacts(|i-j|>=12 且 Cα<8.0Å)"""
    L = len(ca_arr)
    rg = float(np.sqrt(((ca_arr - ca_arr.mean(0)) ** 2).sum(axis=1).mean()))
    dmat = cdist(ca_arr, ca_arr)
    idx = np.arange(L)
    lr_mask = (idx[None, :] - idx[:, None]) >= 12
    lr_contacts = int((dmat[lr_mask] < 8.0).sum())
    return rg, lr_contacts

def parse_mpnn_fasta(fa_path):
    """解析 ProteinMPNN 输出的 .fa 文件，跳过第 0 条原始甘氨酸占位序列，提取设计序列和 MPNN score"""
    entries, header, seq_parts = [], None, []
    with open(fa_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries.append((header, "".join(seq_parts).replace("/", "")))
                header, seq_parts = line[1:], []
            else:
                seq_parts.append(line)
        if header is not None:
            entries.append((header, "".join(seq_parts).replace("/", "")))
    designed = []
    for idx, (hdr, seq) in enumerate(entries[1:], start=1):
        mpnn_score, sample_name = np.nan, f"sample{idx}"
        for part in hdr.split(","):
            part = part.strip()
            if part.startswith("sample="):
                sample_name = "sample" + part.split("=")[1].strip()
            elif part.startswith("score="):
                mpnn_score = float(part.split("=")[1].strip())
        designed.append((sample_name, mpnn_score, seq))
    return designed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta_json", required=True)
    p.add_argument("--mpnn_seqs_dir", required=True)
    p.add_argument("--ref_pdb", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--af2_data_dir", default="/data/wzt/software/BindCraft")
    p.add_argument("--ab_chains", default="")
    p.add_argument("--recycles", type=int, default=3)
    p.add_argument("--max_rg", type=float, default=17.5)
    p.add_argument("--min_lrc", type=int, default=40)
    args = p.parse_args()

    with open(args.meta_json) as f:
        meta = json.load(f)

    # 解析原病毒+抗体参考结构，提取抗体所有重原子坐标
    ref_dict, _ = parse_pdb_heavy(args.ref_pdb)
    ab_set = set([c.strip() for c in args.ab_chains.split(",") if c.strip()]) if args.ab_chains else set()
    ab_heavy_list = [xyz for (ch, _), atoms in ref_dict.items() if ch in ab_set for xyz in atoms.values()]
    ab_heavy = np.array(ab_heavy_list) if ab_heavy_list else None
    check_ab = (ab_heavy is not None and len(ab_heavy) > 0)

    # 自动识别表位中直接与抗体接触（任意重原子 < 5.0 Å）的核心 paratope 残基
    first_ref_idx = [(str(c), int(r)) for c, r in next(iter(meta.values()))["ref_idx"]]
    paratope_keys = set()
    if check_ab:
        for k in first_ref_idx:
            m_atoms = np.array(list(ref_dict[k].values()))
            if cdist(m_atoms, ab_heavy).min() < 5.0:
                paratope_keys.add(k)

    af2_pdb_dir = os.path.join(args.out_dir, "03_af2_pdbs")
    passed_dir  = os.path.join(args.out_dir, "PASSED_PDBs")
    os.makedirs(af2_pdb_dir, exist_ok=True)
    os.makedirs(passed_dir, exist_ok=True)

    # 按骨架长度排序后喂给 AF2，最大限度减少 JAX 因长度变化引发的重复编译耗时
    scaffolds_sorted = sorted(meta.items(), key=lambda x: x[1]["length"])

    print(f"\n[Step 4] 启动本地 H100 AF2 回测 + 防直棍球状安检(Rg<={args.max_rg}Å, LRC>={args.min_lrc}) + 全原子抗体防撞车...")
    af_model = mk_af_model(protocol="hallucination", data_dir=args.af2_data_dir)
    cur_len, rows = -1, []

    for scaf_name, info in scaffolds_sorted:
        fa_path = os.path.join(args.mpnn_seqs_dir, f"{scaf_name}.fa")
        if not os.path.exists(fa_path):
            continue

        L = info["length"]
        if L != cur_len:
            print(f"  -> 编译 AF2 输入长度: {L} aa ...")
            af_model.prep_inputs(length=L)
            cur_len = L

        rf_dict, rf_order = parse_pdb_heavy(info["rf_pdb"])
        rf_ca = np.array([rf_dict[k]["CA"] for k in rf_order])
        ref_idx = [(str(c), int(r)) for c, r in info["ref_idx"]]
        ref_motif_ca = np.array([ref_dict[k]["CA"] for k in ref_idx])
        hal_0idx = info["hal_0idx"]
        motif_set = set(hal_0idx)
        non_motif_idx = [i for i in range(L) if i not in motif_set]

        for sample_name, mpnn_score, seq in parse_mpnn_fasta(fa_path):
            design_id = f"{scaf_name}_{sample_name}"
            # AF2 单序列预测（不依赖进化 MSA，能折准说明序列自身折叠势阱极深）
            af_model.predict(seq=seq, num_recycles=args.recycles, models=[0], verbose=False)
            plddt = float(af_model.aux["plddt"].mean()) * 100.0
            ptm   = float(af_model.aux["ptm"])

            out_pdb = os.path.join(af2_pdb_dir, f"{design_id}_af2.pdb")
            af_model.save_pdb(out_pdb)
            pred_dict, pred_order = parse_pdb_heavy(out_pdb)
            pred_ca = np.array([pred_dict[k]["CA"] for k in pred_order])

            # 1. 骨架自洽性(scRMSD) + 表位主链保真(Motif_RMSD) + 球状紧致度(Rg / LR_Contacts)
            sc_rmsd, _, _, _ = kabsch_align(pred_ca, rf_ca)
            motif_rmsd, R_m, P_mean, Q_mean = kabsch_align(pred_ca[hal_0idx], ref_motif_ca)
            rg, lrc = calc_globularity(pred_ca)

            # 2. 表位抗体接触侧链的全原子 RMSD（核查真正抓抗体的侧链有没有歪掉）
            motif_sq, para_sq = [], []
            for i_hal, k_ref in zip(hal_0idx, ref_idx):
                p_atoms, r_atoms = pred_dict[pred_order[i_hal]], ref_dict[k_ref]
                for an in (set(p_atoms.keys()) & set(r_atoms.keys())):
                    p_t = (p_atoms[an] - P_mean) @ R_m.T + Q_mean
                    sq = float(((p_t - r_atoms[an]) ** 2).sum())
                    motif_sq.append(sq)
                    if k_ref in paratope_keys:
                        para_sq.append(sq)
            para_aa_rmsd = float(np.sqrt(np.mean(para_sq))) if para_sq else float(np.sqrt(np.mean(motif_sq)))

            # 3. 全原子级抗体防撞车雷达（检查非表位支架全部重原子含侧链，距抗体 < 2.5 Å 算撞车）
            ab_aa_clash, min_ab_dist = 0, np.nan
            if check_ab and len(non_motif_idx) > 0:
                scaf_atoms = [xyz for i in non_motif_idx for xyz in pred_dict[pred_order[i]].values()]
                scaf_in_ref = (np.array(scaf_atoms) - P_mean) @ R_m.T + Q_mean
                min_dists = cdist(scaf_in_ref, ab_heavy).min(axis=1)
                min_ab_dist = float(min_dists.min())
                ab_aa_clash = int((min_dists < 2.5).sum())

            # 4. 成药性理化体检（只查非表位区游离Cys，避免误杀天然表位自带的二硫键）
            pa = ProteinAnalysis(seq)
            pi_val = round(pa.isoelectric_point(), 2)
            gravy_val = round(pa.gravy(), 3)
            net_chg = round(pa.charge_at_pH(7.4), 1)
            scaf_cys = sum(1 for i in non_motif_idx if seq[i] == "C")
            nglyc_n = len(re.findall(r"N[^P][ST]", seq))
            deam_n = len(re.findall(r"N[GS]", seq))

            # 5. 四重安检门汇总：球状紧致 + 折叠精度&全原子0撞车 + 成药性无雷区
            glob_pass   = (rg <= args.max_rg) and (lrc >= args.min_lrc)
            struct_pass = glob_pass and (plddt >= 80.0) and (sc_rmsd < 2.0) and (motif_rmsd < 1.0) and (not check_ab or ab_aa_clash == 0)
            dev_pass    = (scaf_cys == 0) and (nglyc_n == 0) and (deam_n == 0) and not (7.0 <= pi_val <= 7.6)
            pass_all    = struct_pass and dev_pass

            rows.append({
                "Design_ID": design_id, "Scaffold": scaf_name, "Length": L,
                "MPNN_Score": round(mpnn_score, 4), "pLDDT": round(plddt, 2), "pTM": round(ptm, 3),
                "scRMSD": round(sc_rmsd, 3), "Motif_RMSD": round(motif_rmsd, 3),
                "Para_AA_RMSD": round(para_aa_rmsd, 3),
                "Rg": round(rg, 2), "LR_Contacts": lrc,
                "Ab_AA_Clash": ab_aa_clash if check_ab else "N/A",
                "Min_Ab_Dist": round(min_ab_dist, 2) if not np.isnan(min_ab_dist) else np.nan,
                "pI": pi_val, "NetChg_7.4": net_chg, "GRAVY": gravy_val,
                "Scaf_Cys": scaf_cys, "N_Glyc": nglyc_n, "Deam": deam_n,
                "Glob_PASS": glob_pass, "Struct_PASS": struct_pass, "Dev_PASS": dev_pass, "PASS_ALL": pass_all,
                "Sequence": seq, "AF2_PDB": out_pdb,
            })
            flag = "★ ALL " if pass_all else ("✓ STR " if struct_pass else ("○ GLOB" if glob_pass else "  ----"))
            clash_s = f"|Cl={ab_aa_clash}" if check_ab else ""
            print(f"  {flag} | {design_id:<18} | L={L:<3} | Rg={rg:5.2f} | LRC={lrc:<3} | pLDDT={plddt:5.2f} | sc={sc_rmsd:5.2f} | mCA={motif_rmsd:5.2f} | pAA={para_aa_rmsd:5.2f} {clash_s}")

    if not rows:
        sys.exit("[ERROR] 未找到任何可评估的 MPNN 序列")

    df = pd.DataFrame(rows).sort_values(
        by=["PASS_ALL", "Struct_PASS", "Glob_PASS", "Para_AA_RMSD", "scRMSD", "Motif_RMSD"],
        ascending=[False, False, False, True, True, True]
    ).reset_index(drop=True)

    all_csv = os.path.join(args.out_dir, "summary_all.csv")
    pass_csv = os.path.join(args.out_dir, "summary_passed.csv")
    df.to_csv(all_csv, index=False)
    df_pass = df[df["Struct_PASS"]].reset_index(drop=True)
    df_pass.to_csv(pass_csv, index=False)

    for rank, row in df_pass.iterrows():
        tag = "ALL" if row["PASS_ALL"] else "STR"
        dst = os.path.join(
            passed_dir,
            f"rank{rank+1:02d}_{tag}_{row['Design_ID']}_Rg{row['Rg']:.1f}_pLDDT{row['pLDDT']:.0f}_mCA{row['Motif_RMSD']:.2f}.pdb"
        )
        shutil.copy(row["AF2_PDB"], dst)

    print("\n" + "=" * 110)
    print(f"v2.0 球状支架流水线完成 | 总评估: {len(df)} | 球状达标(Glob): {int(df['Glob_PASS'].sum())} | 结构全过(Struct): {len(df_pass)} | 全绿冠军(PASS_ALL): {int(df['PASS_ALL'].sum())}")
    print(f"全量榜单: {all_csv} | 达标结构: {passed_dir}/")
    print("=" * 110)
    cols = ["Design_ID","Length","Rg","LR_Contacts","pLDDT","scRMSD","Motif_RMSD","Para_AA_RMSD","Ab_AA_Clash","Min_Ab_Dist","pI","PASS_ALL"]
    print(df[cols].head(15).to_string(index=False))

if __name__ == "__main__":
    main()
