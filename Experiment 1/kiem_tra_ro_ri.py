#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiem tra ro ri du lieu giua train va test (STT 4, nhan xet TS. Nguyen Kim Quoc).
  (1) Chia theo luong: co luong nao (flow_id) nam o hon mot tap hay khong.
  (2) Ro ri giua cac lan chay AQM: NS-3 chay 5 co che AQM tren CUNG kich ban (seed 10), nen cung mot luong kich ban
      (khoa 5 thanh phan src_ip, src_port, dst_ip, dst_port, protocol) xuat hien o ca 5 lan chay. flow_id gom ten lan chay, nen
      chia theo flow_id co the dat cung mot luong kich ban vao ca train lan test.
  (3) De xuat: chia theo NHOM = khoa 5 thanh phan (gom ca 5 lan chay), seed 42, xuat ns3_group_split.csv de huan luyen lai.
Chay: python3 kiem_tra_ro_ri.py --ns3 ns3_window_6.csv --ukm ukm_window_2.csv --out kq_kiem_tra_ro_ri
"""
import argparse, os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
K = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol"]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ns3", required=True); ap.add_argument("--ukm"); ap.add_argument("--out", default="kq_kiem_tra_ro_ri")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.ns3)
    print("[NS-3] cua so theo tap:", d.split.value_counts().to_dict())
    print("[NS-3] luong (flow_id) theo tap:", d.groupby("split").flow_id.nunique().to_dict(), "| tong", d.flow_id.nunique())
    print("[NS-3] flow_id nam o >1 tap:", int((d.groupby("flow_id").split.nunique() > 1).sum()))
    g = d.groupby(K).agg(runs=("aqm_type", "nunique"), tap=("split", "nunique")).reset_index()
    print(f"[NS-3] khoa 5 thanh phan: {len(g)} | co mat o 5 lan chay: {(g.runs == 5).sum()} | nam o ca train va test: {(g.tap > 1).sum()}")
    d["grp"] = d[K].astype(str).agg("|".join, axis=1)
    gs = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr, te = next(gs.split(d, groups=d.grp))
    m = d.iloc[:0][[]].copy()
    out = pd.DataFrame({"grp": d.grp.unique()}); tr_g = set(d.grp.iloc[tr]); out["split_de_xuat"] = out.grp.map(lambda x: "train" if x in tr_g else "test")
    out.to_csv(f"{a.out}/ns3_group_split.csv", index=False)
    print("[NS-3] de xuat chia theo nhom: ", out.split_de_xuat.value_counts().to_dict(), "(nhom). Khong nhom nao o ca hai tap.")
    g.to_csv(f"{a.out}/ns3_khoa5_theo_tap.csv", index=False)
    if a.ukm:
        u = pd.read_csv(a.ukm)
        print("[UKM] cua so theo tap:", u.split.value_counts().to_dict(), "| luong:", u.flow_id.nunique(), "| flow_id o >1 tap:", int((u.groupby("flow_id").split.nunique() > 1).sum()))
if __name__ == "__main__":
    main()
