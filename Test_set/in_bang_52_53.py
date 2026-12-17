"""In Bang 5.2 va 5.3 (trung binh +- do lech chuan, 10 seed) tu metrics_summary.csv va metrics_summary_per_class.csv."""
import sys, pandas as pd
d = sys.argv[1].rstrip('/')
f = lambda m, s: f"{m:.4f} ± {s:.4f}"
nm = {"cnn": "CNN (ReLU)", "wcnn": "WCNN (Wav-KAN)"}
a = pd.read_csv(f"{d}/metrics_summary.csv")
print("Bang 5.2 - NS-3 gop 5 AQM, n = 10")
print(f"{'Mo hinh':16s}{'Accuracy':>18s}{'Precision (macro)':>19s}{'Recall (macro)':>18s}{'F1 (macro)':>18s}{'F1 (weighted)':>18s}")
for _, r in a.iterrows():
    print(f"{nm[r.model]:16s}" + "".join(f"{f(r[c+'_mean'], r[c+'_std']):>18s}" for c in ["accuracy","precision_macro","recall_macro","f1_macro","f1_weighted"]))
p = pd.read_csv(f"{d}/metrics_summary_per_class.csv")
print("\nBang 5.3 - theo tung lop, n = 10")
print(f"{'Mo hinh':16s}{'Lop':10s}{'Precision':>18s}{'Recall':>18s}{'F1-score':>18s}")
for _, r in p.iterrows():
    print(f"{nm[r.model]:16s}{r['class']:10s}" + "".join(f"{f(r[c+'_mean'], r[c+'_std']):>18s}" for c in ["precision","recall","f1"]))
