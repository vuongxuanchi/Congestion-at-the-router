#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phuong an 1 (STT 3): GAN NHAN O CAP LUONG roi doi chieu voi chuan do kich ban sinh ra.

Khac voi kiem_chung_nhan.py (nhan luong = bo phieu da so cua nhan cua so), o day nhan luong duoc TINH LAI
truc tiep tu dac trung CA LUONG (khong dung nhan cua so), bang nguong tertile chi fit tren cac luong cua tap train.

  Luat A (CHINH, dat truoc khi xem ket qua): kich thuoc luong = tong byte. Mice < P33,3 ; Sheep P33,3-P66,7 ; Elephant > P66,7.
  Luat B (phu): toc do trung binh = tong byte / thoi luong (s).
  Luat C (phu): trung binh hang phan vi cua A va B (ECDF tren train), roi cat tertile tren train.
  Chia train/val/test: theo KHOA LUONG KICH BAN (bo tien to ..._runN_), 70/15/15, seed 42 - cung phan hoach voi CNN/WCNN.

Chuan tham chieu NS-3: lop do kich ban sinh ra, suy tu cong dich vu cua luong chieu di (nhu kiem_chung_nhan.py).
Chuan UKM: loai tan cong chiem da so trong luong (dominant_attack_type_context) - chi do Cramer V (khong co lop Mice/Sheep/Elephant tu nhien).

Chay (Colab):
  %cd /content/drive/MyDrive/Colab/#sualuanan/data1
  !python kiem_chung_nhan_luong.py --ns3 ns3_window_6.csv --ukm ukm_window_2.csv --out kq_kiem_chung_nhan_luong
Chi can pandas, numpy, scikit-learn, scipy. Chay vai chuc giay.
"""
import argparse, os, re
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import chi2_contingency

L = ["Mice", "Sheep", "Elephant"]

def gen_class(port):
    if 20000 <= port <= 20099: return "Elephant"
    if 21000 <= port <= 21099: return "Sheep"
    if 22000 <= port <= 22099: return "Mice"
    return None

def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    return dict(n=len(y), accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro", labels=L),
                kappa=cohen_kappa_score(y, p), **{f"recall_{c}": r for c, r in zip(L, rc)})

def cut(x, lo, hi):
    return np.where(x < lo, "Mice", np.where(x < hi, "Sheep", "Elephant"))

def ecdf_fit(x):
    s = np.sort(np.asarray(x, dtype=float))
    return lambda v: np.searchsorted(s, np.asarray(v, dtype=float), side="right") / len(s)

def label_rules(F, train_mask):
    """Tra ve dict ten_luat -> nhan luong; nguong chi fit tren F[train_mask]."""
    out = {}
    tr = F[train_mask]
    for name, col in (("A_tong_byte", "bytes"), ("B_toc_do_TB", "rate")):
        lo, hi = np.percentile(tr[col], [100 / 3, 200 / 3])
        out[name] = cut(F[col].to_numpy(), lo, hi)
        out[name + "_nguong"] = (float(lo), float(hi))
    fb, fr = ecdf_fit(tr["bytes"]), ecdf_fit(tr["rate"])
    s = (fb(F["bytes"]) + fr(F["rate"])) / 2
    st = (fb(tr["bytes"]) + fr(tr["rate"])) / 2
    lo, hi = np.percentile(st, [100 / 3, 200 / 3])
    out["C_ket_hop"] = cut(s, lo, hi)
    out["C_ket_hop_nguong"] = (float(lo), float(hi))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3", required=True); ap.add_argument("--ukm", required=True)
    ap.add_argument("--out", default="kq_kiem_chung_nhan_luong"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # ======================= NS-3 =======================
    d = pd.read_csv(a.ns3); d["gen"] = d.dst_port.map(gen_class)
    d = d[d.gen.notna()].copy()          # chi chieu di; chieu ACK nguoc bi loai (nhu kiem_chung_nhan.py)
    d["gid"] = d.flow_id.map(lambda f: re.sub(r"^.*?_run\d+_", "", str(f)))
    F = d.groupby("flow_id").agg(gen=("gen", "first"), aqm=("aqm_type", "first"), gid=("gid", "first"),
                                 bytes=("volume_window", "sum"), pkts=("pkt_count_window", "sum"),
                                 w_min=("window_id", "min"), w_max=("window_id", "max"), n_win=("window_id", "size"),
                                 vote=("label", lambda s: s.value_counts().idxmax())).reset_index()
    F["dur"] = (F.w_max - F.w_min + 1).clip(lower=1)            # cua so 1 s
    F["rate"] = F.bytes * 8 / F.dur                              # bit/s
    # chia theo khoa luong kich ban, 70/15/15, cung quy trinh voi train_ns3_multiseed.py
    g1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=a.seed)
    tr_i, rest_i = next(g1.split(F, groups=F.gid.to_numpy()))
    g2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=a.seed)
    va_rel, te_rel = next(g2.split(rest_i, groups=F.gid.to_numpy()[rest_i]))
    F["split"] = "train"; F.loc[F.index[rest_i[va_rel]], "split"] = "val"; F.loc[F.index[rest_i[te_rel]], "split"] = "test"
    assert set(F.gid[F.split == "train"]).isdisjoint(set(F.gid[F.split != "train"]))
    print(f"[NS-3] {len(F)} luong chieu di tu {F.gid.nunique()} nhom kich ban | train {int((F.split=='train').sum())} "
          f"val {int((F.split=='val').sum())} test {int((F.split=='test').sum())}")
    print("ti le lop sinh ra:", F.gen.value_counts(normalize=True).round(3).to_dict())

    R = label_rules(F, (F.split == "train").to_numpy())
    rows, cms = [], {}
    # nhan bo phieu cua so (cach da bao cao truoc day) de doi chieu
    F["rule_vote"] = F.vote
    names = [("A_tong_byte", "CHINH"), ("B_toc_do_TB", "phu"), ("C_ket_hop", "phu")]
    for name, tag in names:
        F["rule_" + name] = R[name]
    allrules = [("vote_cua_so", "da bao cao (bo phieu nhan cua so)")] + [(n, t) for n, t in names]
    for name, tag in allrules:
        col = "rule_vote" if name == "vote_cua_so" else "rule_" + name
        for s in ["all", "train", "val", "test"]:
            G = F if s == "all" else F[F.split == s]
            rows.append(dict(luat=name, ghi_chu=tag, tap=s, **metrics(G.gen, G[col])))
        G = F[F.split == "test"]
        cms[name] = pd.crosstab(G.gen, G[col]).reindex(index=L, columns=L, fill_value=0)
        cms[name].to_csv(f"{a.out}/ns3_luong_ma_tran_{name}_test.csv")
    Rt = pd.DataFrame(rows); Rt.round(4).to_csv(f"{a.out}/ns3_luong_chi_so.csv", index=False)
    print("\n[NS-3] muc khop voi lop do kich ban sinh ra (cap luong):")
    print(Rt[Rt.tap.isin(["all", "test"])][["luat", "tap", "n", "accuracy", "macro_f1", "kappa"]].round(4).to_string(index=False))
    print("\nNguong (fit tren train):", {k: v for k, v in R.items() if k.endswith("nguong")})
    print("\nMa tran nham lan tap test, luat A (hang = lop sinh ra, cot = nhan luat A):\n", cms["A_tong_byte"])
    # khop giua luat cap luong va bo phieu cua so (hai cach gan nhan co nhat quan khong)
    k_av = cohen_kappa_score(F.vote, F.rule_A_tong_byte, labels=L)
    print(f"\nkappa giua luat A (cap luong) va bo phieu nhan cua so: {k_av:.4f}")
    # on dinh theo tung lan chay AQM
    per = []
    for k, G in F.groupby("aqm"):
        per.append(dict(aqm=k, n=len(G), kappa_A=cohen_kappa_score(G.gen, G.rule_A_tong_byte, labels=L),
                        kappa_vote=cohen_kappa_score(G.gen, G.vote, labels=L)))
    pd.DataFrame(per).round(4).to_csv(f"{a.out}/ns3_luong_theo_aqm.csv", index=False)
    print("\nTheo co che AQM (tat ca luong):\n", pd.DataFrame(per).round(3).to_string(index=False))
    F.drop(columns=["w_min", "w_max"]).to_csv(f"{a.out}/ns3_luong_bang_luong.csv", index=False)

    # ======================= UKM =======================
    u = pd.read_csv(a.ukm)
    U = u.groupby("flow_id").agg(bytes=("volume_window", "sum"), pkts=("pkt_count_window", "sum"), n_win=("window_id", "size"),
                                 split=("split", "first"),
                                 attack=("dominant_attack_type_context", lambda s: s.value_counts().idxmax()),
                                 vote=("label", lambda s: s.value_counts().idxmax())).reset_index()
    lo, hi = np.percentile(U.loc[U.split == "train", "bytes"], [100 / 3, 200 / 3])
    U["rule_A"] = cut(U.bytes.to_numpy(), lo, hi)
    print(f"\n[UKM] {len(U)} luong, trong do {int((U.n_win==1).sum())} luong chi co 1 cua so (nhan cap luong trung nhan cap cua so)")
    outu = []
    for col in ("rule_A", "vote"):
        t = pd.crosstab(U.attack, U[col]).reindex(columns=L, fill_value=0)
        t.to_csv(f"{a.out}/ukm_luong_loai_tan_cong_x_{col}.csv")
        chi2, p, dof, _ = chi2_contingency(t.values)
        V = float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))
        outu.append(dict(nhan=col, n=len(U), cramer_v=V, chi2=chi2, dof=dof)); print(f"  Cramer V (loai tan cong x {col}) = {V:.3f}")
        print(t)
    U["multi"] = U.n_win >= 2
    Um = U[U.multi]
    if len(Um) > 50 and Um.rule_A.nunique() > 1 and Um.attack.nunique() > 1:
        t = pd.crosstab(Um.attack, Um.rule_A).reindex(columns=L, fill_value=0)
        t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
        chi2, p, dof, _ = chi2_contingency(t.values)
        outu.append(dict(nhan="rule_A (chi luong >=2 cua so)", n=len(Um), cramer_v=float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))), chi2=chi2, dof=dof))
        print(f"  Cramer V rieng luong >=2 cua so (n={len(Um)}) = {outu[-1]['cramer_v']:.3f}")
    pd.DataFrame(outu).to_csv(f"{a.out}/ukm_luong_cramer_v.csv", index=False)
    print(f"  kappa giua luat A (cap luong) va bo phieu cua so (UKM) = {cohen_kappa_score(U.vote, U.rule_A, labels=L):.4f}")
    print("\nXong. Cac tep ket qua nam trong", a.out)

if __name__ == "__main__":
    main()
