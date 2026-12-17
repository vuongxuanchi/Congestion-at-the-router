"""Ve do tre TB, p95, hang doi, mat goi cua 7 co che (trung binh +- do lech chuan qua 10 seed) tu dau ra phan_tich_aqm_10seed.py."""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
o = ['droptail','codel','fqcodel','red','ared','pie','cake']; lb = ['DropTail','CoDel','FQ-CoDel','RED','ARED','PIE','CAKE']
g = d.groupby('aqm'); m = g.mean(numeric_only=True).loc[o]; s = g.std(numeric_only=True).loc[o]
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); x = np.arange(7); w = .38
ax[0].bar(x-w/2, m.delay_mean_ms, w, yerr=s.delay_mean_ms, label='Trễ trung bình', color='#2a7d4f', capsize=3)
ax[0].bar(x+w/2, m.delay_p95_ms, w, yerr=s.delay_p95_ms, label='Trễ p95', color='#9ccc9c', capsize=3); ax[0].legend(); ax[0].set_title('Độ trễ (ms)', fontweight='bold')
ax[1].bar(x, m.queue_len, .6, yerr=s.queue_len, color='#3d6fb6', capsize=3); ax[1].axhline(300, ls='--', c='gray', lw=1); ax[1].set_title('Độ dài hàng đợi (gói)', fontweight='bold')
ax[2].bar(x, m.loss_pct, .6, yerr=s.loss_pct, color='#c0623b', capsize=3); ax[2].set_title('Mất gói (%)', fontweight='bold')
for a in ax: a.set_xticks(x); a.set_xticklabels(lb, rotation=30); a.grid(alpha=.3, axis='y'); a.spines[['top','right']].set_visible(False)
fig.suptitle(f'Bảy cơ chế AQM trong NS-3, nhóm B (trung bình ± độ lệch chuẩn, {d.seed.nunique()} seed)', fontsize=13)
plt.tight_layout(); plt.savefig(out, dpi=110); print(f'saved -> {out}')
