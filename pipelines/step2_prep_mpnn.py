import os, sys, glob, json, pickle, argparse
import numpy as np

def get_ca_dict_and_order(pdb_path):
    """提取 PDB 中所有主链 Cα 原子坐标；返回字典 {(链,残基号): xyz} 和按出现顺序排列的列表"""
    coords, order, seen = {}, [], set()
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[16] in (" ", "A") and line[12:16].strip() == "CA":
                key = (line[21], int(line[22:26]))
                if key not in seen:
                    seen.add(key)
                    order.append(key)
                    coords[key] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return coords, order

def kabsch_rmsd(P, Q):
    """Kabsch 刚体最优叠合算法：把点集 P 旋转平移对齐到 Q，返回均方根偏差 RMSD (Å)"""
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)  # 检查行列式符号，防止出现镜像翻转(左手变右手)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    return float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum(axis=1).mean()))

def calc_globularity(ca_arr):
    """计算球状紧致度双指标：回转半径 Rg(Å) 与 远程三级接触数 LR_Contacts(|i-j|>=12 且 Cα<8.0Å)"""
    L = len(ca_arr)
    rg = float(np.sqrt(((ca_arr - ca_arr.mean(0)) ** 2).sum(axis=1).mean()))
    # 用 NumPy 广播算 L x L 距离矩阵，无需额外库依赖
    dmat = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
    idx = np.arange(L)
    lr_mask = (idx[None, :] - idx[:, None]) >= 12
    lr_contacts = int((dmat[lr_mask] < 8.0).sum())
    return rg, lr_contacts

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rf_dir", required=True)
    p.add_argument("--ref_pdb", required=True)
    p.add_argument("--out_meta", required=True)
    p.add_argument("--out_fixed", required=True)
    args = p.parse_args()

    ref_ca, _ = get_ca_dict_and_order(args.ref_pdb)
    trb_files = sorted(glob.glob(os.path.join(args.rf_dir, "*.trb")))
    if not trb_files:
        sys.exit(f"[ERROR] 在 {args.rf_dir} 中未找到 .trb 文件")

    meta, fixed_dict = {}, {}
    print(f"\n[Step 2] 解析 {len(trb_files)} 个 RFdiffusion 骨架（同时体检 Rg 与远程三级接触防直棍）:")
    print(f"{'骨架名':<16} | {'长度':<4} | {'锁定位':<5} | {'表位RMSD':<8} | {'Rg(Å)':<7} | {'LR_Contacts':<11} | 形态初判")
    print("-" * 80)

    for trb in trb_files:
        pdb = trb.replace(".trb", ".pdb")
        if not os.path.exists(pdb):
            continue
        name = os.path.splitext(os.path.basename(pdb))[0]
        with open(trb, "rb") as f:
            data = pickle.load(f)  # .trb 本质是 Python pickle 文件，记录表位从原 PDB 到新骨架的编号映射

        hal_ca, ordered_keys = get_ca_dict_and_order(pdb)
        ref_idx = [(str(c), int(r)) for c, r in data.get("con_ref_pdb_idx", [])]
        hal_idx = [(str(c), int(r)) for c, r in data.get("con_hal_pdb_idx", [])]

        # 1. 计算骨架阶段的表位保真度
        P = np.array([hal_ca[k] for k in hal_idx])
        Q = np.array([ref_ca[k] for k in ref_idx])
        rf_motif_rmsd = kabsch_rmsd(P, Q) if len(P) > 0 else -1.0

        # 2. 计算整个新骨架的球状紧致度（提前发现有没有退化成直棍）
        ca_arr = np.array([hal_ca[k] for k in ordered_keys])
        rg, lrc = calc_globularity(ca_arr)
        tag = "球状紧致" if (rg <= 17.5 and lrc >= 40) else ("偏松/半折" if lrc >= 15 else "直棍预警")

        # 3. 构造 ProteinMPNN 所需的 1-indexed 固定位点字典（支持单段或多段不连续表位）
        chain_fixed = {}
        for ch, res in hal_idx:
            chain_fixed.setdefault(ch, []).append(res)
        for ch in chain_fixed:
            chain_fixed[ch] = sorted(list(set(chain_fixed[ch])))
        fixed_dict[name] = chain_fixed

        # 4. 记录 0-indexed 位置，供 Step 4 的 AF2 评估精准切片
        key_to_0idx = {k: i for i, k in enumerate(ordered_keys)}
        hal_0idx = [key_to_0idx[k] for k in hal_idx]

        meta[name] = {
            "rf_pdb": os.path.abspath(pdb),
            "length": len(ordered_keys),
            "ref_idx": ref_idx,
            "hal_idx": hal_idx,
            "hal_0idx": hal_0idx,
            "rf_motif_rmsd": round(rf_motif_rmsd, 4),
            "rf_rg": round(rg, 2),
            "rf_lrc": lrc,
        }
        print(f"{name:<16} | {len(ordered_keys):<4} | {len(hal_idx):<5} | {rf_motif_rmsd:6.3f} Å | {rg:6.2f}  | {lrc:<11} | {tag}")

    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    with open(args.out_fixed, "w") as f:
        f.write(json.dumps(fixed_dict) + "\n")

if __name__ == "__main__":
    main()
