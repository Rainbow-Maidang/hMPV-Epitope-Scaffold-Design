import os, io, re, glob, json, zipfile
import numpy as np
from scipy.spatial.distance import cdist
from Bio.PDB import MMCIFParser

RUN_DIR = "/data/wzt/projects/hmpv_scaffold/run4_asym_globular"
ZIP_DIR = os.path.join(RUN_DIR, "af3_results")
FV_REF_PDB = "/data/wzt/projects/hmpv_scaffold/6W16_rfdiff_fv.pdb"
BASE_JSON = os.path.join(RUN_DIR, "af3_run4_globular_jobs.json")
OUT_JSON = os.path.join(RUN_DIR, "af3_scaf16_ablation_matrix.json")

def kabsch_align(P, Q):
    """Kabsch 刚体叠合：把 AF3 抗体 Fv 钉死到真晶体 6W16，测量病毒表位盲对接真实偏移"""
    P_mean, Q_mean = P.mean(0), Q.mean(0)
    Pc, Qc = P - P_mean, Q - Q_mean
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    return R, P_mean, Q_mean

def load_pdb_ca_by_chain(pdb_path):
    """读取参考晶体 6W16_rfdiff_fv.pdb 中每条链的 Cα 坐标"""
    out = {}
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21]
                rnum = int(line[22:26])
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                out.setdefault(ch, []).append((rnum, xyz))
    return out

def load_cif_ca(cif_text):
    """用 Biopython 解析 AF3 model_0.cif，按链提取有序 Cα 坐标数组"""
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("af3", io.StringIO(cif_text))
    model = next(struct.get_models())
    chains = {}
    for ch in model.get_chains():
        pts = [res["CA"].get_coord().astype(float) for res in ch if "CA" in res]
        if pts:
            chains[ch.id] = np.array(pts)
    return chains

def audit_all_zips_5models():
    """Part 1：遍历 af3_results/*.zip，拆开全部 5 个扩散样本(0..4)统计命中率与短板分"""
    zips = sorted(glob.glob(os.path.join(ZIP_DIR, "*.zip")))
    with open(os.path.join(RUN_DIR, "motif_meta.json")) as f:
        meta = json.load(f)

    ref_chains = load_pdb_ca_by_chain(FV_REF_PDB)
    ref_h_ca = np.array([xyz for _, xyz in ref_chains["H"]])
    ref_l_ca = np.array([xyz for _, xyz in ref_chains["L"]])
    ref_fv_ca = np.vstack([ref_h_ca, ref_l_ca])
    ref_epi_ca = np.array([xyz for r, xyz in ref_chains["A"] if 66 <= r <= 87])

    print("=" * 94)
    print("【AF3 全 5 样本深度审计表】（单行定宽不换行！重点盯 Hit>=0.6 命中率、R0_AH/AL 与 Max_I）")
    print("=" * 94)
    print(f"{'Job':<24} | {'Hit':>4} | {'R0_AH':>5} {'R0_AL':>5} | {'Max_I':>5} | {'mPAE':>5} | {'Dock':>5} | {'Rg':>5} {'LRC':>3} | 判定")
    print("-" * 94)

    for zp in zips:
        zname = os.path.basename(zp)
        # 精简任务名，防止超宽折行
        short = re.sub(r"^(fold_)?hmpv_run4_(globular_)?", "", zname.lower())
        short = re.sub(r"_mpv458\.zip$", "", short).replace("scaffold_", "scaf")[:24]

        m_scaf = re.search(r"scaffold_\d+|scaf16|scaf9", zname.lower())
        scaf_key = None
        if m_scaf:
            tok = m_scaf.group(0)
            scaf_key = "scaffold_16" if tok == "scaf16" else ("scaffold_9" if tok == "scaf9" else tok)

        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            # 找出全部 5 个扩散样本的 summary_confidences_{0..4}.json 并按编号排序
            conf_files = []
            for n in names:
                m = re.search(r"summary_confidences_(\d+)\.json$", n)
                if m:
                    conf_files.append((int(m.group(1)), n))
            conf_files.sort(key=lambda x: x[0])

            ah_list, al_list, pae_list = [], [], []
            for idx_m, fn in conf_files:
                c = json.loads(zf.read(fn).decode("utf-8"))
                cp_i = c.get("chain_pair_iptm", [[0]*3]*3)
                cp_p = c.get("chain_pair_pae_min", [[99]*3]*3)
                ah_list.append(float(cp_i[0][1]))
                al_list.append(float(cp_i[0][2]))
                pae_list.append(min(float(cp_p[0][1]), float(cp_p[0][2])))

            # 读取排名第 1 (model_0.cif) 算盲对接误差 Dock_Epi_RMSD 与单体球状 Rg/LRC
            cif_name = [n for n in names if n.endswith("model_0.cif")][0]
            cif_ca = load_cif_ca(zf.read(cif_name).decode("utf-8"))

        # 计算 5 个样本中的对接命中率 (同时满足 A-H >= 0.60 且 A-L >= 0.60)
        n_tot = len(ah_list)
        pair_mins = [min(a, b) for a, b in zip(ah_list, al_list)]
        n_hit = sum(1 for v in pair_mins if v >= 0.60)
        max_i = max(pair_mins) if pair_mins else 0.0

        ch_keys = list(cif_ca.keys())
        af3_a, af3_h, af3_l = cif_ca[ch_keys[0]], cif_ca[ch_keys[1]], cif_ca[ch_keys[2]]
        af3_rg = float(np.sqrt(((af3_a - af3_a.mean(0)) ** 2).sum(axis=1).mean()))
        dmat = cdist(af3_a, af3_a)
        idx = np.arange(len(af3_a))
        af3_lrc = int((dmat[(idx[None, :] - idx[:, None]) >= 12] < 8.0).sum())

        dock_rmsd = np.nan
        if scaf_key and scaf_key in meta:
            af3_fv_ca = np.vstack([af3_h[:len(ref_h_ca)], af3_l[:len(ref_l_ca)]])
            R_fv, P_fv, Q_fv = kabsch_align(af3_fv_ca, ref_fv_ca)
            af3_epi_ref = (af3_a[meta[scaf_key]["hal_0idx"]] - P_fv) @ R_fv.T + Q_fv
            dock_rmsd = float(np.sqrt(((af3_epi_ref - ref_epi_ca) ** 2).sum(axis=1).mean()))

        verdict = "稳健结合" if (n_hit >= 3) else ("临界抽中" if n_hit >= 1 else "未结合")
        print(f"{short:<24} | {n_hit:>1}/{n_tot:<2} | {ah_list[0]:>5.2f} {al_list[0]:>5.2f} | {max_i:>5.2f} | {pae_list[0]:>5.2f} | {dock_rmsd:>5.2f} | {af3_rg:>5.2f} {af3_lrc:>3d} | {verdict}")
    print("=" * 94)

def generate_ablation_json():
    """Part 2：生成单点拆解(R105S / H109S) + 双突变多种子(seed101/202) 4 任务 AF3 上传包"""
    with open(BASE_JSON) as f:
        jobs = json.load(f)
    j16 = [j for j in jobs if "scaffold_16_sample4" in j["name"]][0]
    wt_seq = j16["sequences"][0]["proteinChain"]["sequence"]
    h_seq  = j16["sequences"][1]["proteinChain"]["sequence"]
    l_seq  = j16["sequences"][2]["proteinChain"]["sequence"]

    # 位点安全校验：确保 105 号是 Arg(R)，109 号是 His(H)
    assert wt_seq[104] == "R" and wt_seq[108] == "H", f"位点异常: 105={wt_seq[104]}, 109={wt_seq[108]}"

    def mut(seq, d):
        arr = list(seq)
        for p1, aa in d.items():
            arr[p1 - 1] = aa
        return "".join(arr)

    seq_r105s = mut(wt_seq, {105: "S"})            # 仅切 R105，保留 H109
    seq_h109s = mut(wt_seq, {109: "S"})            # 仅切 H109，保留 R105
    seq_ss    = mut(wt_seq, {105: "S", 109: "S"})  # 双突变，配合多随机种子排除运气因素

    ablation_jobs = [
        ("hmpv_run4_scaf16_R105S_only_MPV458", seq_r105s, [101]),
        ("hmpv_run4_scaf16_H109S_only_MPV458", seq_h109s, [101]),
        ("hmpv_run4_scaf16_SS_seed101_MPV458", seq_ss,    [101]),
        ("hmpv_run4_scaf16_SS_seed202_MPV458", seq_ss,    [202]),
    ]

    payload = []
    for name, seq, seeds in ablation_jobs:
        payload.append({
            "name": name,
            "modelSeeds": seeds,  # 显式指定单个整数随机种子，确保 AlphaFold Server 100% 接收
            "sequences": [
                {"proteinChain": {"sequence": seq,   "count": 1}},
                {"proteinChain": {"sequence": h_seq, "count": 1}},
                {"proteinChain": {"sequence": l_seq, "count": 1}},
            ],
            "dialect": "alphafoldserver",
            "version": 1,
        })

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[已生成 4 任务深度消融包] {OUT_JSON}")
    print("包含：1) R105S单突  2) H109S单突  3) 双突seed101  4) 双突seed202")
    print("下一步：下载该 JSON -> alphafoldserver.com 点 Upload JSON 一键提交！")

if __name__ == "__main__":
    audit_all_zips_5models()
    generate_ablation_json()
