#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Do toc do hoi tu cua DN-dCoD (khong nhan) va DN-dCoD (nhung nhan) theo mot dinh nghia co dinh dat TRUOC (STT 8).
Dinh nghia: tren duong reward trung binh truot k episode (mac dinh k=10), plateau = trung binh cua 20% episode cuoi cua MA;
 "episode hoi tu" = episode dau tien ma MA dat >= 90% muc cai thien tu MA dau den plateau va khong tut xuong duoi nguong do sau do (neu --sustained).
Dau vao: cac file nhat ky huan luyen dang dong '[bien_the] episode i/N steps=.. reward=..'  (moi file = 1 lan huan luyen, 1 seed).
Chay: python3 do_toc_do_hoi_tu.py --logs khong_nhan_s1.log:khong_nhan nhan_s1.log:nhan ... --k 10
Neu moi bien the chi huan luyen mot lan thi KHONG ket luan nhanh/cham hon; nen huan luyen >= 5 seed moi bien the va so sanh bang kiem dinh ghep cap.
"""
import argparse, re, json
import numpy as np
RE = re.compile(r"episode\s+(\d+)/(\d+).*?reward=(-?\d+(?:\.\d+)?)")
def parse(p):
    if p.lower().endswith(".json"):   # nhat ky dang results/dn_dcod/{job}_log.json, khoa episode_rewards
        return np.array(json.load(open(p, encoding="utf-8"))["episode_rewards"], dtype=float)
    r = {}
    for ln in open(p, encoding="utf-8", errors="ignore"):
        m = RE.search(ln)
        if m: r[int(m.group(1))] = float(m.group(3))
    return np.array([r[k] for k in sorted(r)])
def conv(x, k=10, frac=0.9, sustained=True):
    ma = np.convolve(x, np.ones(k) / k, mode="valid"); plateau = ma[int(0.8 * len(ma)):].mean(); base = ma[0]
    thr = base + frac * (plateau - base)
    ok = ma >= thr
    for i in range(len(ma)):
        if ok[i] and (not sustained or ok[i:].mean() >= 0.8): return i + k, plateau
    return None, plateau
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(); res = {}
    for item in a.logs:
        p, name = item.rsplit(":", 1); x = parse(p); e, pl = conv(x, a.k)
        res.setdefault(name, []).append(e); print(f"{name:10s} {p}: {len(x)} episode, episode hoi tu = {e}, plateau MA = {pl:.1f}")
    for n, v in res.items():
        v = [t for t in v if t is not None]; print(f"== {n}: n={len(v)}, trung vi = {np.median(v) if v else None}, cac gia tri = {v}")
if __name__ == "__main__": main()
