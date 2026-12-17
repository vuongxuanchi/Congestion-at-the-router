# -*- coding: utf-8 -*-
"""Dung lai training_logs/frcnc_seed{N}.json (WCNN-init) tu nhat ky in ra man hinh.

Dung khi frcnc_seed0..2.json bi lan chay khoi tao ngau nhien ghi de.
Cach dung (Colab):
  !python dung_lai_log_frcnc.py --log /content/.../frcnc_wcnninit_log.txt \
      --results_dir /content/drive/MyDrive/Colab/#sualuanan/data1/results/ns3-6_groupsplit \
      --seeds 0 1 2
Buoc 1: tep frcnc_seed{N}.json hien co (noi dung khoi tao ngau nhien) duoc doi ten
        thanh frcnc_randinit_seed{N}.json (neu tep dich chua ton tai).
Buoc 2: dung lai frcnc_seed{N}.json cho WCNN-init tu nhat ky (lam tron 4 chu so).
Luu y: nhat ky chi in 4 chu so thap phan, precision/recall/F1 trong tep dung lai
co sai so lam tron <= 5e-5; f1_weighted, precision_weighted tinh tu F1/P theo support.
"""
import argparse, json, re, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--results_dir", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--no_backup", action="store_true")
a = ap.parse_args()

txt = Path(a.log).read_text(encoding="utf-8", errors="ignore")
blocks = {}
pat = re.compile(
    r"\[frcnc_ns3_agents\d+_seed(\d+)\] FINAL \(best-round global model\) test_acc=([\d.]+)\s*\n"
    r"\s*macro P/R/F1 = ([\d.]+) / ([\d.]+) / ([\d.]+)\s*\n"
    r"\s*Mice\s+P=([\d.]+) R=([\d.]+) F1=([\d.]+) support=(\d+)\s*\n"
    r"\s*Sheep\s+P=([\d.]+) R=([\d.]+) F1=([\d.]+) support=(\d+)\s*\n"
    r"\s*Elephant\s+P=([\d.]+) R=([\d.]+) F1=([\d.]+) support=(\d+)")
for m in pat.finditer(txt):
    s = int(m.group(1)); g = m.groups()
    acc, pm, rm, fm = map(float, g[1:5])
    pc = {}
    for i, c in enumerate(["Mice", "Sheep", "Elephant"]):
        p, r, f, sup = g[5 + 4 * i: 9 + 4 * i]
        pc[c] = {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(sup)}
    n = sum(v["support"] for v in pc.values())
    metrics = {"accuracy": acc, "precision_macro": pm, "recall_macro": rm, "f1_macro": fm,
               "precision_weighted": sum(v["precision"] * v["support"] for v in pc.values()) / n,
               "recall_weighted": acc,
               "f1_weighted": sum(v["f1"] * v["support"] for v in pc.values()) / n,
               "per_class": pc}
    blocks[s] = metrics

d = Path(a.results_dir) / "training_logs"
d.mkdir(parents=True, exist_ok=True)
for s in a.seeds:
    if s not in blocks:
        print(f"[!] khong tim thay seed {s} trong nhat ky"); continue
    cur = d / f"frcnc_seed{s}.json"
    bak = d / f"frcnc_randinit_seed{s}.json"
    if cur.exists() and not a.no_backup and not bak.exists():
        old = json.loads(cur.read_text())
        acc_old = old.get("test_metrics", {}).get("accuracy", 1)
        if acc_old < 0.87:   # noi dung khoi tao ngau nhien (~0.838)
            shutil.move(str(cur), str(bak))
            print(f"  doi ten {cur.name} -> {bak.name} (acc={acc_old:.4f})")
        else:
            print(f"  {cur.name} co acc={acc_old:.4f}: co ve la WCNN-init that, KHONG doi ten")
    if cur.exists():
        print(f"  {cur.name} van con, bo qua (dung --no_backup neu muon ghi de)") if a.no_backup is False else None
    if not cur.exists() or a.no_backup:
        cur.write_text(json.dumps({"job_name": f"frcnc_seed{s}", "model_type": "frcnc", "run_seed": s,
                                   "test_metrics": blocks[s],
                                   "note": "dung lai tu nhat ky man hinh (lam tron 4 chu so)"}, indent=2))
        print(f"  dung lai {cur.name}: acc={blocks[s]['accuracy']:.4f} "
              f"F1macro={blocks[s]['f1_macro']:.4f} F1w={blocks[s]['f1_weighted']:.4f}")
