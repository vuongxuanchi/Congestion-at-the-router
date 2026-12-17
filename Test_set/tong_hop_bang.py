"""Tong hop ket qua phan_tich_aqm_10seed.py (moi dong = 1 co che x 1 seed) thanh bang trung binh +- do lech chuan,
va ghi bang rong (hang = seed, cot = co che) cho kiem dinh Friedman."""
import sys, pandas as pd
src = sys.argv[1]; group = sys.argv[2] if len(sys.argv) > 2 else 'B'
d = pd.read_csv(src)
order = {'B': ['droptail','codel','fqcodel','red','ared','pie','cake'],
         'A': ['codelreplay','dcodel','dn_dcod_khong_nhan','dn_dcod']}[group]
name = {'droptail':'DropTail','codel':'CoDel','fqcodel':'FQ-CoDel','red':'RED','ared':'ARED','pie':'PIE','cake':'CAKE',
        'codelreplay':'CoDel (phat lai)','dcodel':'dCoDel','dn_dcod_khong_nhan':'DN-dCoD (khong nhan)','dn_dcod':'DN-dCoD (nhung nhan)'}
cols = [('delay_mean_ms','Tre TB (ms)',2),('delay_p95_ms','p95 (ms)',2),('queue_len','Hang doi (goi)',2),
        ('loss_pct','Mat goi (%)',2),('throughput_mbps','Thong luong',2),('jain','Jain',3)]
order = [a for a in order if a in set(d.aqm)]
print(f"Doc {src}: {len(d)} dong, co che = {len(order)}, seed = {sorted(d.seed.unique().tolist())}")
print(f"{'Co che':22s}" + ''.join(f"{c[1]:>19s}" for c in cols))
for a in order:
    s = d[d.aqm == a]
    print(f"{name[a]:22s}" + ''.join(f"{s[c].mean():>11.{k}f} ± {s[c].std():<5.{k}f}" for c,_,k in cols))
w = d.pivot(index='seed', columns='aqm', values='delay_mean_ms')[order]
out = f"aqm_wide_avg_delay_ms_nhom{group}.csv"; w.to_csv(out)
rk = w.rank(axis=1).mean().sort_values()
print("\nThu hang tre trung binh (1 = thap nhat):", ', '.join(f"{name[a]} {r:.1f}" for a, r in rk.items()))
print(f"saved -> {out}")
