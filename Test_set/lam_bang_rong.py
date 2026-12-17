"""Tu dau ra nhom A (aqm_nhomA_10seed.csv) ghi bang rong aqm_wide_<chi tieu>_offline.csv
(hang = seed, cot = dcodel, dn_dcod_khong_nhan, dn_dcod) cho stat_tests_exp4.py va ve_line_3co_che.py."""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); cols = ["dcodel", "dn_dcod_khong_nhan", "dn_dcod"]
d = d.assign(avg_delay_ms=d.delay_mean_ms, p95_delay_ms=d.delay_p95_ms, avg_qlen=d.queue_len,
             loss_rate=d.loss_pct / 100, jain_index=d.jain)
for m in ["avg_delay_ms", "p95_delay_ms", "avg_qlen", "loss_rate", "throughput_mbps", "jain_index"]:
    w = d.pivot(index="seed", columns="aqm", values=m)[cols]; f = f"aqm_wide_{m}_offline.csv"; w.to_csv(f)
    print(f"{f:36s} {w.shape[0]} seed x {w.shape[1]} co che")
