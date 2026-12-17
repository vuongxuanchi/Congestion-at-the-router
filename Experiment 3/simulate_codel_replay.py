# -*- coding: utf-8 -*-
"""Phat lai CoDel chuan (RFC 8289) tren CUNG vet DropTail, trong CUNG mo hinh phuc vu voi simulate_dcodel.py
(STT 9, TS. Nguyen Kim Quoc): cung ham doc vet (sd.load_arrivals: ghep payload_size tu TX gan nhat theo cap IP, +-20 ms),
cung hang doi FIFO 300 goi, cung dung luong 10 Mbps, cung dinh dang vet dau ra (TX/ENQUEUE/DEQUEUE/DROP/RX).
Khac dCoDel o cho: CoDel thao tac tai thoi diem DEQUEUE (thuat toan RFC 8289: target 5 ms, interval 100 ms, count,
drop_next = now + interval/sqrt(count)), con dCoDel quet hang doi moi 1 ms.

Dat file nay CUNG THU MUC voi simulate_dcodel.py. Chay (Colab):
  !python simulate_codel_replay.py --data_dir "/content/drive/MyDrive/Colab/#sualuanan/data1/data2" --seeds 1 2 3 4 5 6 7 8 9 11
Dau ra: out_ip_header_codelreplay_seed{S}_run1.csv (cung thu muc --out_dir, mac dinh = --data_dir).
Mac dinh chi mo phong chieu du lieu (direction 0), vi moi chi tieu chi tinh chieu nay; them --directions 0 1 neu can ca ACK.
"""
import argparse, math, os, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

# tim simulate_dcodel.py: cung thu muc voi script, trong --data_dir, hoac thu muc cha cua --data_dir (vd. data1 khi vet o data1/data2)
_here = Path(__file__).resolve().parent
_dd = None
for _i, _x in enumerate(sys.argv):
    if _x == "--data_dir" and _i + 1 < len(sys.argv):
        _dd = Path(sys.argv[_i + 1])
for _d in [_here] + ([_dd, _dd.parent] if _dd else []):
    if (_d / "simulate_dcodel.py").exists():
        sys.path.insert(0, str(_d)); break
else:
    sys.exit("Khong tim thay simulate_dcodel.py (cung thu muc voi script, trong --data_dir hoac thu muc cha). Hay chep no vao cung thu muc.")
import simulate_dcodel as sd

COLS = ["Timestamp", "event_type", "direction", "src_ip", "dst_ip", "protocol", "tos", "ttl",
        "identification", "fragment_offset", "MF", "DF", "payload_size", "tcp_ack_flag", "tcp_seq",
        "src_port", "dst_port", "queue_size", "d_queue_ms", "rtt_context", "rtt_ms"]
MTU = 1500.0


def simulate_codel_one_direction(arr, direction, target_ms, interval_ms):
    rate_bps = sd.BOTTLENECK_RATE_MBPS * 1e6
    queue = []
    st = dict(qbytes=0.0, first_above=0.0, drop_next=0.0, count=0, lastcount=0, dropping=False, server_free=0.0)
    events = []

    def row(kind, t_ms, p, qsize, dq="", direction_val=None):
        return dict(Timestamp=t_ms / 1000.0, event_type=kind, direction=direction if direction_val is None else direction_val,
                    src_ip=p["src_ip"], dst_ip=p["dst_ip"], protocol=p["protocol"], identification=0,
                    payload_size=p["payload_size"], tcp_ack_flag=p["tcp_ack_flag"], tcp_seq=p["tcp_seq"],
                    src_port=p["src_port"], dst_port=p["dst_port"], queue_size=qsize, d_queue_ms=dq, rtt_ms=0)

    def control_law(t, c):
        return t + interval_ms / math.sqrt(max(c, 1))

    def do_dequeue(now):
        if not queue:
            st["first_above"] = 0.0
            return None, False
        p = queue.pop(0)
        st["qbytes"] -= p["payload_size"]
        soj = now - p["enqueue_ms"]
        if soj < target_ms or st["qbytes"] <= MTU:
            st["first_above"] = 0.0
            return p, False
        if st["first_above"] == 0.0:
            st["first_above"] = now + interval_ms
            return p, False
        return p, now >= st["first_above"]

    def drop(now, p):
        events.append(row("DROP", now, p, len(queue)))

    def codel_dequeue(now):
        p, ok = do_dequeue(now)
        if p is None:
            st["dropping"] = False
            return None
        if st["dropping"]:
            if not ok:
                st["dropping"] = False
            else:
                while now >= st["drop_next"] and st["dropping"]:
                    drop(now, p)
                    st["count"] += 1
                    p, ok = do_dequeue(now)
                    if p is None:
                        st["dropping"] = False
                        return None
                    if not ok:
                        st["dropping"] = False
                    else:
                        st["drop_next"] = control_law(st["drop_next"], st["count"])
        elif ok:
            drop(now, p)
            p, _ = do_dequeue(now)
            st["dropping"] = True
            delta = st["count"] - st["lastcount"]
            st["count"] = delta if (delta > 1 and now - st["drop_next"] < 16 * interval_ms) else 1
            st["drop_next"] = control_law(now, st["count"])
            st["lastcount"] = st["count"]
            if p is None:
                return None
        return p

    def serve_up_to(now_ms):
        while queue and st["server_free"] <= now_ms:
            t = max(st["server_free"], queue[0]["enqueue_ms"])
            if t > now_ms:
                break
            p = codel_dequeue(t)
            if p is None:
                break
            xmit = p["payload_size"] * 8 / rate_bps * 1000.0
            st["server_free"] = t + xmit
            events.append(row("DEQUEUE", t, p, len(queue), dq=t - p["enqueue_ms"]))
            events.append(row("RX", t, p, "", direction_val=""))

    times = arr["Timestamp"].to_numpy() * 1000.0
    if len(arr) == 0:
        return events
    recs = arr.to_dict("records")
    for r, t in zip(recs, times):
        serve_up_to(t)
        p = dict(enqueue_ms=t, **{k: r[k] for k in ("src_ip", "dst_ip", "protocol", "payload_size", "tcp_ack_flag",
                                                      "tcp_seq", "src_port", "dst_port")})
        events.append(row("TX", t, p, "", direction_val=""))
        if len(queue) < sd.QUEUE_MAX_PACKETS:
            queue.append(p); st["qbytes"] += p["payload_size"]
            events.append(row("ENQUEUE", t, p, len(queue)))
        else:
            events.append(row("DROP", t, p, len(queue)))      # tail-drop: queue_size = 300
    serve_up_to(times[-1] + 2 * sd.T_INTERVAL_INIT_MS)
    return events


def copy_local(p):
    tmpdir = tempfile.mkdtemp(prefix="codel_", dir="/content" if os.path.isdir("/content") else None)
    dst = Path(tmpdir) / Path(p).name
    for k in range(3):
        try:
            shutil.copyfile(p, dst); return str(dst), tmpdir
        except OSError as e:
            print(f"  [thu lai {k+1}/3] {e}"); time.sleep(5)
    sys.exit("Khong chep duoc vet tu Drive: mount lai Drive (force_remount=True) roi chay lai (script bo qua cac seed da xong).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=sd.DATA_DIR)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 11])
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--directions", type=int, nargs="+", default=[0])
    ap.add_argument("--target_ms", type=float, default=5.0)
    ap.add_argument("--interval_ms", type=float, default=100.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out_dir or a.data_dir)
    for s in a.seeds:
        out = out_dir / f"out_ip_header_codelreplay_seed{s}_run{a.run}.csv"
        if out.exists() and out.stat().st_size > 1_000_000 and not a.force:
            print(f"[bo qua] {out.name} da co"); continue
        src = Path(a.data_dir) / f"out_ip_header_droptail_seed{s}_run{a.run}.csv"
        if not src.exists():
            print(f"[thieu] {src.name}"); continue
        local, tmpdir = copy_local(src)
        try:
            arrivals = sd.load_arrivals(local)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        evs = []
        for d in a.directions:
            sub = arrivals[arrivals["direction"] == d].sort_values("Timestamp")
            e = simulate_codel_one_direction(sub, d, a.target_ms, a.interval_ms)
            nq = sum(1 for x in e if x["event_type"] == "DEQUEUE"); nd = sum(1 for x in e if x["event_type"] == "DROP")
            print(f"[codel seed{s}] direction {d}: {len(sub)} goi den, {nq} DEQUEUE, {nd} DROP")
            evs.extend(e)
        df = pd.DataFrame(evs).sort_values("Timestamp", kind="stable")
        for c in COLS:
            if c not in df.columns: df[c] = ""
        df[COLS].to_csv(out, index=False)
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
