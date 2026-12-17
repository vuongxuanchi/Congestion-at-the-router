"""Doc ket qua 10 seed cua CNN va WCNN, in bang trung binh +- do lech chuan (theo n, nhu Bang 5.1 va 5.4),
kiem dinh Welch t va Mann-Whitney U, va ve hinh do chinh xac theo seed (dang Hinh 5.3).
  NS-3 : results/ns3-6_groupsplit/cnn_vs_wcnn_summary.json (dau ra cua train_ns3_multiseed.py)
  UKM  : gia tri tung seed trong Experiment 4/stat_tests_exp4.py (PERSEED)"""
import sys, json, numpy as np
from scipy import stats
ns3_json, exp4_dir, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, exp4_dir); import stat_tests_exp4 as e4
d = json.load(open(ns3_json))
data = {"NS-3": (np.array(d["cnn"]["test_acc_per_seed"]), np.array(d["wcnn"]["test_acc_per_seed"])),
        "UKMDDoSDN": (np.array(e4.PERSEED["UKMDDoSDN"]["CNN (ReLU)"]), np.array(e4.PERSEED["UKMDDoSDN"]["WCNN (Wav-KAN)"]))}
print(f"Nguon NS-3: {ns3_json}")
print(f"{'Du lieu':10s} {'CNN (ReLU)':>18s} {'WCNN (Wav-KAN)':>18s} {'Chenh (diem %)':>15s} {'Welch t':>9s} {'p':>8s} {'MWU p':>8s}")
for k, (c, w) in data.items():
    t, p = stats.ttest_ind(w, c, equal_var=False); u = stats.mannwhitneyu(w, c, alternative="two-sided")
    print(f"{k:10s} {c.mean():>9.4f} ± {c.std():.4f} {w.mean():>9.4f} ± {w.std():.4f} {100*(w.mean()-c.mean()):>+15.2f} {t:>9.3f} {p:>8.4f} {u.pvalue:>8.4f}")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8)); s = np.arange(10); wd = 0.35
for ax, (k, (c, w)), yl in zip(axes, data.items(), [(0.875, 0.895), (0.85, 1.0)]):
    ax.bar(s - wd/2, c, wd, label="CNN (ReLU)", color="#2f6db5"); ax.bar(s + wd/2, w, wd, label="WCNN (Wav-KAN)", color="#2a9d5c")
    ax.axhline(c.mean(), color="#2f6db5", ls="--", lw=1); ax.axhline(w.mean(), color="#2a9d5c", ls="--", lw=1)
    ax.set_title(f"Độ chính xác kiểm thử theo seed - {k}", fontweight="bold"); ax.set_xlabel("Seed"); ax.set_ylabel("Test Accuracy")
    ax.set_xticks(s); ax.set_ylim(*yl); ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(out_png, dpi=110); print(f"saved -> {out_png}")
