#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiem chung nhan Mice/Sheep/Elephant bang chuan DOC LAP voi luat gan nhan (STT 3, nhan xet TS. Nguyen Kim Quoc).
  C1 (NS-3): lop do kich ban NS-3 SINH RA, suy tu cong dich vu cua luong chieu di (client -> server):
             20000-20099 = Elephant (TCP BulkSend) | 21000-21099 = Sheep (UDP OnOff nhip vua) | 22000-22099 = Mice (UDP OnOff nhip ngan)
             (xem simulation_la50_v*.cc: elephantBasePort / sheepBasePort / miceBasePort). Cua so chieu ACK nguoc bi loai.
  C2 (UKM) : loai tan cong do tac gia bo UKMDDoSDN gan (cot dominant_attack_type_context trong ukm_window_*.csv).
Chay (Colab hoac may cuc bo):
  python3 kiem_chung_nhan.py --ns3 ns3_window_6.csv --ukm ukm_window_2.csv --out kq_kiem_chung_nhan
Dau ra: CSV ma tran nham lan, chi so tong hop, bang UKM; in tom tat ra man hinh.
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score, precision_recall_fscore_support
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
                kappa=cohen_kappa_score(y, p), **{f"recall_{c}": r for c, r in zip(L, rc)}, **{f"precision_{c}": q for c, q in zip(L, pr)})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ns3", required=True); ap.add_argument("--ukm", required=True); ap.add_argument("--out", default="kq_kiem_chung_nhan")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    # ---------- C1: NS-3
    d = pd.read_csv(a.ns3); d["gen"] = d.dst_port.map(gen_class)
    n_all, n_ack = len(d), int(d.src_port.map(gen_class).notna().sum())
    F = d[d.gen.notna()].copy()
    print(f"[NS-3] tong {n_all} cua so; chieu di {len(F)}; chieu ACK nguoc (loai) {n_ack}")
    ct = pd.crosstab(F.gen, F.label).reindex(index=L, columns=L, fill_value=0); ct.to_csv(f"{a.out}/ns3_ma_tran_nham_lan_cua_so.csv")
    (ct.div(ct.sum(1), axis=0) * 100).round(1).to_csv(f"{a.out}/ns3_ma_tran_nham_lan_cua_so_pct_hang.csv")
    rows = [dict(muc="cua so - tat ca", **metrics(F.gen, F.label))]
    for s, G in F.groupby("split"): rows.append(dict(muc=f"cua so - {s}", **metrics(G.gen, G.label)))
    for k, G in F.groupby("aqm_type"): rows.append(dict(muc=f"cua so - {k}", **metrics(G.gen, G.label)))
    g = F.groupby("flow_id").agg(gen=("gen", "first"), maj=("label", lambda s: s.value_counts().idxmax()),
                                 purity=("label", lambda s: s.value_counts(normalize=True).iloc[0])).reset_index()
    rows.append(dict(muc="luong (nhan da so cac cua so)", **metrics(g.gen, g.maj)))
    ctf = pd.crosstab(g.gen, g.maj).reindex(index=L, columns=L, fill_value=0); ctf.to_csv(f"{a.out}/ns3_ma_tran_nham_lan_luong.csv")
    R = pd.DataFrame(rows); R.round(4).to_csv(f"{a.out}/ns3_chi_so.csv", index=False)
    print(R[["muc", "n", "accuracy", "macro_f1", "kappa"]].round(4).to_string(index=False))
    print("do thuan nhat trung binh cua nhan trong 1 luong: %.3f" % g.purity.mean())
    print(ct, "\n", ctf)
    # ---------- C2: UKM
    u = pd.read_csv(a.ukm); t = pd.crosstab(u.dominant_attack_type_context, u.label).reindex(columns=L, fill_value=0)
    t.to_csv(f"{a.out}/ukm_loai_tan_cong_x_nhan.csv"); (t.div(t.sum(1), axis=0) * 100).round(1).to_csv(f"{a.out}/ukm_loai_tan_cong_x_nhan_pct_hang.csv")
    chi2, p, dof, _ = chi2_contingency(t.values); V = float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))
    print(f"[UKM] {len(u)} cua so; Cramer V = {V:.3f} (chi2={chi2:.0f}, dof={dof})"); print(t)
    pd.DataFrame([dict(n=len(u), cramer_v=V, chi2=chi2, dof=dof)]).to_csv(f"{a.out}/ukm_cramer_v.csv", index=False)
if __name__ == "__main__":
    main()
