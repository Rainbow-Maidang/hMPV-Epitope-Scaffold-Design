import os, io, re, glob, json, time, zipfile
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from Bio.PDB import MMCIFParser
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import pyrosetta
from pyrosetta.toolbox import mutate_residue
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.core.scoring.hbonds import HBondSet, fill_hbond_set

RUN_DIR = "/data/wzt/projects/hmpv_scaffold/run4_asym_globular"
CPLX_DIR = os.path.join(RUN_DIR, "PASSED_COMPLEX_RELAXED")
NATIVE_PDB = "/data/wzt/projects/hmpv_scaffold/run1_mpv458_helix/TOP10_COMPLEX_RELAXED/00_Native_6W16_relaxed.pdb"
WT_PDB = os.path.join(CPLX_DIR, "02_scaffold_16_sample4_MPV458_relaxed.pdb")
MUT_PDB = os.path.join(CPLX_DIR, "03_scaffold_16_sample4_AAA_MPV458_relaxed.pdb")
ZIP_DIR = os.path.join(RUN_DIR, "af3_results")
FV_REF_PDB = "/data/wzt/projects/hmpv_scaffold/6W16_rfdiff_fv.pdb"

# 在 ChimeraX 里定位到的 3 个“蹭到抗体边缘”的绿色支架外周残基 (PDB 编号)
PERIPHERAL_MUTS = [(58, "A"), (105, "A"), (109, "A")]

def analyze_interface_and_hbonds(pose, scorefxn, epi_start, epi_end):
    """
    一次性完成两件事：
    1) 用 PyRosetta InterfaceAnalyzerMover 算复合物物理结合指标 (dG, dSASA, SC, BUNS 等)
    2) 用 HBondSet 把所有跨链界面氢键 (A链 <-> H/L抗体链) 精准拆分为：
       - Epi_Hb : 落在病毒表位区间 [epi_start, epi_end] 内的核心氢键
       - Scaf_Hb: 落在非表位支撑支架上的外周氢键
    """
    # Overload 17：固定第 1 条链(A 支架)，把第 2+3 条链(H+L 抗体)作为整体拉开测结合能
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
    iam_hb = int(getattr(data, "interface_hbonds", -1))
    buns = int(getattr(data, "delta_unsat_hbonds", -1))

    # 重新打分并填充完整 HBondSet (calc_deriv=False 包含全部主链与侧链氢键)
    scorefxn(pose)
    hbset = HBondSet()
    fill_hbond_set(pose, False, hbset)
    pinfo = pose.pdb_info()

    epi_hb, scaf_hb = [], []
    for i in range(1, hbset.nhbonds() + 1):
        hb = hbset.hbond(i)
        if hb.energy() >= 0.0:
            continue  # 仅统计能量有利的真实氢键
        d_idx, a_idx = hb.don_res(), hb.acc_res()
        ch_d, num_d = pinfo.chain(d_idx), pinfo.number(d_idx)
        ch_a, num_a = pinfo.chain(a_idx), pinfo.number(a_idx)

        # 判断是否跨越 A链(抗原/支架) <-> H或L链(抗体) 界面
        if not ((ch_d == "A" and ch_a in ("H", "L")) or (ch_a == "A" and ch_d in ("H", "L"))):
            continue

        a_num = num_d if ch_d == "A" else num_a
        d_lbl = f"{ch_d}:{pose.residue(d_idx).name3()}{num_d}"
        a_lbl = f"{ch_a}:{pose.residue(a_idx).name3()}{num_a}"
        entry = (d_lbl, a_lbl, round(float(hb.get_HAdist(pose)), 2), round(float(hb.energy()), 2))

        if epi_start <= a_num <= epi_end:
            epi_hb.append(entry)
        else:
            scaf_hb.append(entry)

    tot_hb = len(epi_hb) + len(scaf_hb)
    purity = (100.0 * len(epi_hb) / tot_hb) if tot_hb > 0 else 0.0

    # 用 Biopython 评估 A 链单体的等电点 (pI) 与亲水性 (GRAVY，越负越亲水)
    seq_a = pose.sequence()[pose.chain_begin(1) - 1 : pose.chain_end(1)]
    pa = ProteinAnalysis(seq_a)

    return {
        "dG": round(dg, 2),
        "dSASA": round(dsasa, 1),
        "SC": round(sc, 3),
        "IAM_Hb": iam_hb,
        "Epi_Hb": len(epi_hb),
        "Scaf_Hb": len(scaf_hb),
        "Epi_Purity%": round(purity, 1),
        "BUNS": buns,
        "PackStat": round(packstat, 3),
        "pI": round(pa.isoelectric_point(), 2),
        "GRAVY": round(pa.gravy(), 3),
        "Seq_A": seq_a,
        "epi_list": epi_hb,
        "scaf_list": scaf_hb,
    }

def run_alanine_scan():
    """第一部分：PyRosetta 三点丙氨酸扫描对照（WT vs E58A/R105A/H109A vs 天然阳性对照）"""
    pyrosetta.init("-mute all -ignore_unrecognized_res -ignore_zero_occupancy false -ex1 -ex2aro")
    scorefxn = pyrosetta.get_fa_scorefxn()

    print("=== [Part 1] 开始 scaffold_16_sample4「拆拐杖」虚拟丙氨酸扫描 (E58A / R105A / H109A) ===", flush=True)
    rows = []

    # 1. 天然全长病毒 F 蛋白阳性对照（表位位于原编号 A:66-87）
    if os.path.exists(NATIVE_PDB):
        nat_pose = pyrosetta.pose_from_pdb(NATIVE_PDB)
        m_nat = analyze_interface_and_hbonds(nat_pose, scorefxn, 66, 87)
        rows.append({"Variant": "Native_6W16_WT (阳性对照)", "ddG": np.nan, **{k: m_nat[k] for k in ["dG","dSASA","SC","IAM_Hb","Epi_Hb","Scaf_Hb","Epi_Purity%","BUNS","pI","GRAVY"]}})

    # 2. Run 4 冠军原版 WT（直接复用已松弛 PDB，约 5 秒完成）
    wt_pose = pyrosetta.pose_from_pdb(WT_PDB)
    m_wt = analyze_interface_and_hbonds(wt_pose, scorefxn, 9, 30)
    rows.append({"Variant": "scaf16_sample4_WT (原版)", "ddG": 0.00, **{k: m_wt[k] for k in ["dG","dSASA","SC","IAM_Hb","Epi_Hb","Scaf_Hb","Epi_Purity%","BUNS","pI","GRAVY"]}})
    print(f"  [原版 WT] dG={m_wt['dG']} | 表位氢键={m_wt['Epi_Hb']} vs 绿链氢键={m_wt['Scaf_Hb']} (表位纯度 {m_wt['Epi_Purity%']}%)", flush=True)

    # 3. 构建并松弛三点突变体 E58A / R105A / H109A（若已跑过则秒级复用缓存）
    if os.path.exists(MUT_PDB) and os.path.getsize(MUT_PDB) > 10000:
        print(f"  [复用缓存] 检测到已松弛突变体 PDB：{MUT_PDB}", flush=True)
        mut_pose = pyrosetta.pose_from_pdb(MUT_PDB)
    else:
        t0 = time.time()
        mut_pose = wt_pose.clone()
        pinfo = mut_pose.pdb_info()
        print("  [定点突变] 正在把绿色支架的 3 个外周接触位点替换为丙氨酸 (Ala)：", flush=True)
        for pdb_res, target_aa in PERIPHERAL_MUTS:
            # 用 pdb2pose 把 PDB 编号精准翻译成 Rosetta 内部索引，防止错位突变
            pose_idx = pinfo.pdb2pose("A", pdb_res)
            old_aa = mut_pose.residue(pose_idx).name3()
            mutate_residue(mut_pose, pose_idx, target_aa)
            new_aa = mut_pose.residue(pose_idx).name3()
            print(f"    - A:{pdb_res} {old_aa} -> {new_aa} (pose_idx={pose_idx})", flush=True)

        # 用与 WT 完全相同的坐标约束 FastRelax 重新优化界面侧链构象，确保公平对比
        print("  [物理松弛] 正在对三点突变复合物运行坐标约束 FastRelax (纯 CPU 约 2.5 分钟)...", flush=True)
        relax = FastRelax(scorefxn, 1)
        relax.constrain_relax_to_start_coords(True)
        relax.coord_constrain_sidechains(False)
        relax.max_iter(200)
        relax.apply(mut_pose)
        mut_pose.dump_pdb(MUT_PDB)
        print(f"  [松弛完成] 耗时 {time.time() - t0:.1f}s，已保存至 {MUT_PDB}", flush=True)

    m_mut = analyze_interface_and_hbonds(mut_pose, scorefxn, 9, 30)
    ddg = round(m_mut["dG"] - m_wt["dG"], 2)
    rows.append({"Variant": "scaf16_AAA (E58A/R105A/H109A)", "ddG": ddg, **{k: m_mut[k] for k in ["dG","dSASA","SC","IAM_Hb","Epi_Hb","Scaf_Hb","Epi_Purity%","BUNS","pI","GRAVY"]}})

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RUN_DIR, "epitope_focus_alanine_scan.csv")
    df.to_csv(out_csv, index=False)

    print("\n" + "=" * 116)
    print("【Part 1：「拆拐杖」虚拟丙氨酸扫描结果】（重点看 AAA 突变后 dG 是否依然强健、Scaf_Hb 是否清零、表位纯度是否近 100%！）")
    print("=" * 116)
    print(df.to_string(index=False))
    print("=" * 116)

    print(f"\n[氢键逐条核对] 原版 WT 绿链外周氢键 ({len(m_wt['scaf_list'])} 条): {m_wt['scaf_list']}")
    print(f"[氢键逐条核对] 突变 AAA 绿链外周氢键 ({len(m_mut['scaf_list'])} 条): {m_mut['scaf_list']}")
    print(f"[氢键逐条核对] 突变 AAA 金色表位氢键 ({len(m_mut['epi_list'])} 条): {[(a,b,d) for a,b,d,_ in m_mut['epi_list']]}")

    # 顺手为 2.0 纯表位突变体导出一个单任务 AF3 JSON，方便需要时一键提交 AlphaFold Server
    run4_json_path = os.path.join(RUN_DIR, "af3_run4_globular_jobs.json")
    if os.path.exists(run4_json_path):
        with open(run4_json_path) as f:
            base_jobs = json.load(f)
        h_seq = base_jobs[0]["sequences"][1]["proteinChain"]["sequence"]
        l_seq = base_jobs[0]["sequences"][2]["proteinChain"]["sequence"]
        mut_json = os.path.join(RUN_DIR, "af3_scaf16_AAA_job.json")
        with open(mut_json, "w") as f:
            json.dump([{
                "name": "hmpv_run4_scaf16_AAA_pure_epitope_MPV458",
                "modelSeeds": [],
                "sequences": [
                    {"proteinChain": {"sequence": m_mut["Seq_A"], "count": 1}},
                    {"proteinChain": {"sequence": h_seq, "count": 1}},
                    {"proteinChain": {"sequence": l_seq, "count": 1}},
                ],
                "dialect": "alphafoldserver",
                "version": 1,
            }], f, indent=2)
        print(f"\n[已导出 2.0 突变体 AF3 上传包] {mut_json}")

# ---------------- Part 2: AF3 盲预测 .zip 定量拆解 + 绿链原生接触审计 ----------------
def kabsch_align(P, Q):
    """Kabsch 刚体最优叠合：按抗体 Fv 对齐整个复合物，用于测真实盲对接误差 Dock_Epi_RMSD"""
    P_mean, Q_mean = P.mean(0), Q.mean(0)
    Pc, Qc = P - P_mean, Q - Q_mean
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    rmsd = float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum(axis=1).mean()))
    return rmsd, R, P_mean, Q_mean

def load_pdb_ca_by_chain(pdb_path):
    out = {}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21]
                rnum = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                out.setdefault(ch, []).append((rnum, xyz))
    return out

def load_cif_chains_detail(cif_text):
    """解析 AF3 输出的 model_0.cif，同时提取 Cα 坐标与每个残基的极性重原子(N/O)坐标"""
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("af3", io.StringIO(cif_text))
    model = next(struct.get_models())
    ca_dict, polar_dict = {}, {}
    for ch in model.get_chains():
        ca_list, res_polar = [], []
        for res in ch:
            if "CA" not in res:
                continue
            ca_list.append(res["CA"].get_coord().astype(float))
            pts = []
            for atom in res.get_atoms():
                elem = (atom.element or atom.get_name()[0]).strip().upper()
                if elem in ("N", "O"):
                    pts.append(atom.get_coord().astype(float))
            res_polar.append((res.get_resname().strip(), np.array(pts) if pts else np.empty((0, 3))))
        if ca_list:
            ca_dict[ch.id] = np.array(ca_list)
            polar_dict[ch.id] = res_polar
    return ca_dict, polar_dict

def run_af3_audit():
    """第二部分：若 af3_results/ 已有 .zip，则同步执行去水分分链 ipTM + 未松弛绿链接触核查"""
    zips = sorted(glob.glob(os.path.join(ZIP_DIR, "*.zip")))
    print("\n=== [Part 2] 检查 AlphaFold3 盲预测 .zip 定量验收 ===", flush=True)
    if not zips:
        print(f"[提示] {ZIP_DIR} 目录里暂时还没有 .zip 文件。")
        print("你可以把 AlphaFold3 网页上那 2 个结果点 Download 后拖进该文件夹，再重跑本脚本（Part 1 会秒级复用缓存，直接出 Part 2 表）！")
        return

    with open(os.path.join(RUN_DIR, "motif_meta.json")) as f:
        meta = json.load(f)

    ref_chains = load_pdb_ca_by_chain(FV_REF_PDB)
    ref_h_ca = np.array([xyz for _, xyz in ref_chains["H"]])
    ref_l_ca = np.array([xyz for _, xyz in ref_chains["L"]])
    ref_fv_ca = np.vstack([ref_h_ca, ref_l_ca])
    ref_epi_ca = np.array([xyz for r, xyz in ref_chains["A"] if 66 <= r <= 87])

    rows = []
    for zp in zips:
        zname = os.path.basename(zp)
        m_scaf = re.search(r"scaffold_\d+|scaf16", zname)
        scaf_key = "scaffold_16" if (m_scaf and m_scaf.group(0) == "scaf16") else (m_scaf.group(0) if m_scaf else None)

        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            json_name = [n for n in names if n.endswith("summary_confidences_0.json")][0]
            cif_name = [n for n in names if n.endswith("model_0.cif")][0]
            conf = json.loads(zf.read(json_name).decode("utf-8"))
            cif_ca, cif_polar = load_cif_chains_detail(zf.read(cif_name).decode("utf-8"))

        cp_iptm = conf.get("chain_pair_iptm", [[np.nan]*3]*3)
        cp_pae = conf.get("chain_pair_pae_min", [[np.nan]*3]*3)
        ch_keys = list(cif_ca.keys())
        af3_a, af3_h, af3_l = cif_ca[ch_keys[0]], cif_ca[ch_keys[1]], cif_ca[ch_keys[2]]

        af3_fv_ca = np.vstack([af3_h[:len(ref_h_ca)], af3_l[:len(ref_l_ca)]])
        fv_rmsd, R_fv, P_fv, Q_fv = kabsch_align(af3_fv_ca, ref_fv_ca)

        # 复核 AF3 盲预测支架本身的球状紧致度 Rg 与远程接触 LRC
        L = len(af3_a)
        af3_rg = float(np.sqrt(((af3_a - af3_a.mean(0)) ** 2).sum(axis=1).mean()))
        dmat = cdist(af3_a, af3_a)
        idx = np.arange(L)
        af3_lrc = int((dmat[(idx[None, :] - idx[:, None]) >= 12] < 8.0).sum())

        dock_epi_rmsd = np.nan
        epi_res_hits, scaf_res_hits = [], []
        if scaf_key and scaf_key in meta:
            hal_0idx = meta[scaf_key]["hal_0idx"]
            hal_set = set(hal_0idx)
            af3_epi_in_ref = (af3_a[hal_0idx] - P_fv) @ R_fv.T + Q_fv
            dock_epi_rmsd = float(np.sqrt(((af3_epi_in_ref - ref_epi_ca) ** 2).sum(axis=1).mean()))

            # 统计未经任何 Rosetta 松弛的 AF3 原生复合物中，极性原子(N/O) <= 3.5Å 贴近抗体的表位 vs 绿链残基
            ab_pts = np.vstack([pts for _, pts in (cif_polar[ch_keys[1]] + cif_polar[ch_keys[2]]) if len(pts) > 0])
            for i, (rname, pts) in enumerate(cif_polar[ch_keys[0]]):
                if len(pts) > 0 and cdist(pts, ab_pts).min() <= 3.5:
                    tag = f"{rname}{i+1}"
                    (epi_res_hits if i in hal_set else scaf_res_hits).append(tag)

        rows.append({
            "AF3_Job": zname.replace(".zip", "").replace("fold_hmpv_run4_globular_", ""),
            "ipTM_All": round(float(conf.get("iptm", np.nan)), 3),
            "ipTM_A_H": round(float(cp_iptm[0][1]), 3),
            "ipTM_A_L": round(float(cp_iptm[0][2]), 3),
            "minPAE_AH": round(float(cp_pae[0][1]), 2),
            "minPAE_AL": round(float(cp_pae[0][2]), 2),
            "Dock_Epi_RMSD": round(dock_epi_rmsd, 2),
            "AF3_Rg": round(af3_rg, 2),
            "AF3_LRC": af3_lrc,
            "AF3_Epi_3.5A": len(epi_res_hits),
            "AF3_Scaf_3.5A": ",".join(scaf_res_hits) if scaf_res_hits else "0(纯表位!)",
        })

    df_af3 = pd.DataFrame(rows)
    out_csv = os.path.join(RUN_DIR, "af3_complex_audit.csv")
    df_af3.to_csv(out_csv, index=False)
    print("=" * 124)
    print("【Part 2：AlphaFold3 盲预测复合物去水分 + 原生绿链接触审计表】")
    print("=" * 124)
    print(df_af3.to_string(index=False))
    print("=" * 124)

if __name__ == "__main__":
    run_alanine_scan()
    run_af3_audit()
