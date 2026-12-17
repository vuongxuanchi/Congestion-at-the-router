# -*- coding: utf-8 -*-
"""Tinh 5 chi tieu cua cac co che AQM NS-3 tu vet out_ip_header_{aqm}_seed{S}_run{R}.csv,
cho nhieu seed, roi in bang trung binh +/- do lech chuan (dinh dang Bang 5.8).

Dinh nghia (theo V1, muc 4.2.3 va 4.1.2):
  - Do tre: sojourn = d_queue_ms cua cac su kien DEQUEUE (3.23); trung binh va p95 tren toan bo goi cua tung lan chay.
  - Do dai hang doi: MAC DINH la trung binh THEO THOI GIAN = tong sojourn cua cac goi DEQUEUE / 180 s (dinh luat Little, chinh xac,
    khong phu thuoc cot queue_size vi bo dem queue_size trong vet NS-3 cu bi lech); --queue_len event dung trung binh queue_size
    tai cac su kien ENQUEUE va DEQUEUE (cach cu cua V1).
  - Ti le mat goi: DROP / (ENQUEUE + DROP) (mac dinh, khop so lieu Bang 5.8 cu); --loss_denominator enq dung DROP / ENQUEUE (4.11 cua V1).
  - Thong luong: tong payload_size cua cac goi DEQUEUE * 8 / 180 s.
    payload_size ghep tu su kien TX theo (src_ip, dst_ip, identification), lay TX gan nhat truoc DEQUEUE (--payload_match exact),
    hoac theo cap IP gan nhat (--payload_match pair, cach cu, thuong lech thap).
  - Jain: x_i = tong byte da phuc vu cua luong i, luong = cap (src_ip, dst_ip); n = so luong.
  --scope data (mac dinh): chi chieu du lieu (direction = 0) cho moi chi tieu, khop Bang 5.9. --scope all: gop 2 chieu (cach cu cua Bang 5.8).
Cot queue_len_little va queue_len_event de doi chieu: neu event << little thi bo dem queue_size trong vet bi lech.

Cach dung (Colab / may chay):
  python phan_tich_aqm_10seed.py --data_dir /content/drive/MyDrive/Colab/#sualuanan/data1
"""
import argparse, os, sys, shutil, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default=os.environ.get("LUANAN_DATA_DIR", "."))
ap.add_argument("--aqms", nargs="+", default=["droptail", "codel", "fqcodel", "red", "ared", "pie", "cake"])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 11])
ap.add_argument("--run", type=int, default=1)
ap.add_argument("--scope", choices=["data", "all"], default="data")
ap.add_argument("--loss_denominator", choices=["enq_plus_drop", "enq"], default="enq_plus_drop")
ap.add_argument("--queue_len", choices=["little", "event"], default="little")
ap.add_argument("--payload_match", choices=["auto", "direct", "exact", "pair"], default="auto",
                help="auto: dung cot payload_size ngay tai DEQUEUE neu vet moi (v6+) co, nguoc lai ghep TX theo (src,dst,identification)")
ap.add_argument("--delivered_only", action="store_true",
                help="loai khoi do tre/thong luong/Jain cac goi DEQUEUE roi bi DROP ngay sau (CoDel/FQ-CoDel/CAKE loai goi sau khi lay ra khoi hang doi); mat goi = tong DROP / so goi den")
ap.add_argument("--buffer", type=int, default=300, help="bo dem (goi); dung nhan dien goi bi tha khi hang doi day trong vet mo phong offline")
ap.add_argument("--sim_time", type=float, default=180.0)
ap.add_argument("--out_csv", default=None)
ap.add_argument("--no_local_copy", action="store_true",
                help="doc truc tiep tu Drive (mac dinh: chep tung vet ve dia cuc bo cua Colab roi moi doc, tranh loi 'Transport endpoint is not connected')")
a = ap.parse_args()

DISPLAY = {"droptail": "DropTail", "codel": "CoDel", "fqcodel": "FQ-CoDel", "red": "RED",
           "ared": "ARED", "pie": "PIE", "cake": "CAKE",
           "codelreplay": "CoDel (phat lai)", "dcodel": "dCoDel", "dn_dcod_khong_nhan": "DN-dCoD (khong nhan)",
           "dn_dcod": "DN-dCoD (nhung nhan)"}
COLS = ["Timestamp", "event_type", "direction", "src_ip", "dst_ip", "identification",
        "payload_size", "queue_size", "d_queue_ms"]


def jain(x):
    x = np.asarray(x, float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum())) if len(x) and (x ** 2).sum() > 0 else float("nan")


def metrics(path):
    df = pd.read_csv(path, usecols=COLS, low_memory=False)
    for c in ["queue_size", "d_queue_ms", "payload_size", "identification"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    sel = (lambda d: d[d.direction == 0]) if a.scope == "data" else (lambda d: d)
    enq, deq, drp = [sel(df[df.event_type == t]) for t in ("ENQUEUE", "DEQUEUE", "DROP")]
    tx = df[df.event_type == "TX"][["Timestamp", "src_ip", "dst_ip", "identification", "payload_size"]].sort_values("Timestamp")
    # goi DEQUEUE roi bi DROP ngay (cung src, dst, identification, cung thoi diem): loai sau khi dequeue
    dd = deq[["Timestamp", "src_ip", "dst_ip", "identification"]].copy()
    dd["_i"] = np.arange(len(dd))
    dd = dd.sort_values("Timestamp")
    dr = drp[["Timestamp", "src_ip", "dst_ip", "identification"]].assign(_hit=1).sort_values("Timestamp")
    dm = pd.merge_asof(dd, dr, on="Timestamp", by=["src_ip", "dst_ip", "identification"],
                       direction="forward", tolerance=0.001)
    dropped_after = np.zeros(len(dd), bool)
    dropped_after[dm._i.values] = dm._hit.notna().values
    frac_da = float(dropped_after.mean()) if len(dd) else float("nan")
    n_da = int(dropped_after.sum())
    # vet MO PHONG OFFLINE (dCoDel, DN-dCoD, CoDel phat lai) khong co identification (toan 0) va khong co cap DEQUEUE-roi-DROP:
    # goi bi tha ngay trong hang doi, khong qua DEQUEUE; goi den = ENQUEUE + goi bi tu choi khi hang doi day (queue_size >= bo dem)
    is_sim = bool(len(deq)) and deq.identification.nunique() <= 1
    if is_sim:
        dropped_after[:] = False; frac_da = 0.0; n_da = 0
    deq = deq.assign(_da=dropped_after)
    deq_eff = deq[~deq._da] if a.delivered_only else deq
    d = deq_eff[["Timestamp", "src_ip", "dst_ip", "identification"]].sort_values("Timestamp")
    mode = a.payload_match
    if mode == "auto":
        mode = "direct" if deq_eff.payload_size.notna().mean() > 0.5 else "exact"
    if mode == "direct":
        m = deq_eff[["src_ip", "dst_ip", "payload_size"]].copy()
    elif mode == "exact":
        m = pd.merge_asof(d, tx, on="Timestamp", by=["src_ip", "dst_ip", "identification"],
                          direction="backward", tolerance=5.0)
    else:
        m = pd.merge_asof(d, tx.drop(columns="identification"), on="Timestamp", by=["src_ip", "dst_ip"],
                          direction="nearest", tolerance=0.02)
    garbage = float((~deq.src_ip.astype(str).str.startswith("10.")).mean())
    miss = float(m.payload_size.isna().mean())
    m["payload_size"] = m.payload_size.fillna(0.0)
    per_flow = m.groupby(["src_ip", "dst_ip"]).payload_size.sum()
    den = len(enq) + len(drp) if a.loss_denominator == "enq_plus_drop" else len(enq)
    if is_sim:
        den = len(enq) + int((drp.queue_size >= a.buffer).sum())
    elif a.delivered_only:
        den = len(enq) + (len(drp) - n_da)   # goi den = vao hang doi + bi loai truoc khi vao
    delay = deq_eff.d_queue_ms.dropna()
    delay_all = deq.d_queue_ms.dropna()
    return dict(
        delay_mean_ms=float(delay.mean()), delay_p95_ms=float(delay.quantile(0.95)),
        queue_len_event=float(pd.concat([enq.queue_size, deq.queue_size]).mean()),
        queue_len_little=float(delay_all.sum() / 1000.0 / a.sim_time),
        loss_pct=100.0 * len(drp) / den if den else float("nan"),
        throughput_mbps=float(m.payload_size.sum() * 8 / a.sim_time / 1e6),
        deq_dropped_frac=100.0 * frac_da, sim_trace=is_sim,
        jain=jain(per_flow.values), n_flows=int(len(per_flow)), payload_missing=miss, garbage_ip=garbage,
        t_end=float(df.Timestamp.max()),
    )


rows = []
out = a.out_csv or str(Path(a.data_dir) / "results" / f"aqm_10seed_{a.scope}.csv")
OPTS = f"{a.scope}|{a.payload_match}|{a.loss_denominator}|{a.queue_len}|{a.delivered_only}|{a.sim_time}"
done = {}
if Path(out).exists():          # chay tiep: bo qua cac (co che, seed) da tinh xong voi cung tuy chon
    try:
        old = pd.read_csv(out)
        if "opts" in old.columns:
            for _, rr in old[old.opts == OPTS].iterrows():
                done[(rr["aqm"], int(rr["seed"]))] = rr.to_dict()
        if done:
            print(f"[tiep tuc] da co {len(done)} lan chay xong trong {out}, se khong tinh lai")
    except Exception as e:
        print(f"[luu y] khong doc duoc {out} de chay tiep: {e}")


def save_rows():
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def local_copy(p):
    """Chep vet tu Drive ve dia cuc bo (thu lai toi 3 lan). Tra ve (duong dan doc, ham don dep)."""
    if a.no_local_copy:
        return p, (lambda: None)
    tmpdir = tempfile.mkdtemp(prefix="aqm_", dir="/content" if os.path.isdir("/content") else None)
    dst = Path(tmpdir) / p.name
    for k in range(3):
        try:
            shutil.copyfile(p, dst)
            return dst, (lambda: shutil.rmtree(tmpdir, ignore_errors=True))
        except OSError as e:
            print(f"  [thu lai {k+1}/3] chep {p.name}: {e}")
            time.sleep(5)
    shutil.rmtree(tmpdir, ignore_errors=True)
    sys.exit(f"Khong chep duoc {p.name}: Drive mat ket noi. Chay lai lenh mount (drive.mount(..., force_remount=True)) roi chay lai dung lenh nay, script se tiep tuc tu cho dang do.")


for aqm in a.aqms:
    for s in a.seeds:
        if (aqm, s) in done:
            r = {k: v for k, v in done[(aqm, s)].items()}
            rows.append(r)
            continue
        base = f"out_ip_header_{aqm}_seed{s}_run{a.run}"
        p = Path(a.data_dir) / f"{base}.csv"
        if not p.exists():   # Drive/trinh duyet hay doi ten thanh ..._run1_1.csv, ..._run1_2.csv: lay tep moi nhat
            cand = sorted(Path(a.data_dir).glob(f"{base}_*.csv"), key=lambda q: q.stat().st_mtime)
            if cand:
                p = cand[-1]
                if len(cand) > 1:
                    print(f"[luu y] {aqm} seed{s}: co {len(cand)} tep trung ten, dung tep moi nhat: {p.name}")
            else:
                print(f"[thieu] {base}.csv")
                continue
        src, cleanup = local_copy(p)
        try:
            r = metrics(src)
        finally:
            cleanup()
        r.update(aqm=aqm, seed=s, opts=OPTS)
        r["queue_len"] = r["queue_len_little"] if a.queue_len == "little" else r["queue_len_event"]
        rows.append(r)
        save_rows()
        if r["garbage_ip"] > 0.5:
            print(f"  [LOI VET] {p.name}: {r['garbage_ip']:.0%} dong DEQUEUE co src_ip khong phai 10.x: vet cu (IP header doc sai): thay bang vet moi co IP hop le")
        print(f"[{aqm} seed{s}] tre {r['delay_mean_ms']:.2f} ms, hang doi {r['queue_len']:.2f} (theo su kien {r['queue_len_event']:.2f}, Little {r['queue_len_little']:.1f}), "
              f"mat goi {r['loss_pct']:.2f}%, thong luong {r['throughput_mbps']:.2f}, Jain {r['jain']:.3f}, goi bi DROP ngay sau DEQUEUE {r['deq_dropped_frac']:.1f}%")
if not rows:
    sys.exit("Khong doc duoc vet nao: kiem tra --data_dir")
R = pd.DataFrame(rows)
save_rows()
print(f"\nluu tung lan chay -> {out}\n")
fmt = lambda x, k: f"{x:.{k}f}".replace(".", ",")
print(f"Bang 5.8 (trung binh ± do lech chuan, n = so seed; scope={a.scope}, payload={a.payload_match}, loss={a.loss_denominator})")
print(f"{'Co che':<10}{'n':>3}  {'Do tre (ms)':<18}{'p95 (ms)':<16}{'Hang doi (goi)':<18}{'Mat goi (%)':<16}{'Thong luong':<16}{'Jain':<14}")
for aqm in a.aqms:
    g = R[R.aqm == aqm]
    if g.empty: continue
    def ms(c, k): return f"{fmt(g[c].mean(), k)} ± {fmt(g[c].std(ddof=1) if len(g) > 1 else 0.0, k)}"
    print(f"{DISPLAY[aqm]:<10}{len(g):>3}  {ms('delay_mean_ms',2):<18}{ms('delay_p95_ms',2):<16}{ms('queue_len',2):<18}"
          f"{ms('loss_pct',2):<16}{ms('throughput_mbps',2):<16}{ms('jain',3):<14}")
ev = R.groupby("aqm").queue_len_event.mean(); lt = R.groupby("aqm").queue_len_little.mean()
low = [k for k in ev.index if ev[k] < 0.5 * lt[k]]
if low:
    print(f"\n[luu y] queue_size theo su kien thap hon nua so voi Little o: {', '.join(DISPLAY[k] for k in low)} -> cot queue_size trong vet bi lech; bang tren dung Little.")
