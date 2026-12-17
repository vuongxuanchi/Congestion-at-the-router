#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DO CHI PHI TINH TOAN cua FRCNC (WCNN Wav-KAN) va DN-dCoD (DQN): so tham so, kich thuoc mo hinh,
FLOPs, do tre suy luan (µs). KHONG train, KHONG chay lai thuc nghiem: chi dung kien truc (va, neu co,
file trong so da luu) roi do thoi gian 1 lan suy luan tren CPU.

Colab:
  D="/content/drive/MyDrive/Colab/#sualuanan/data1"
  !python3 "{D}/do_chi_phi_tinh_toan.py" --out_dir "{D}/results/chi_phi" \
      --frcnc_ckpt "{D}/results/ns3-6/frcnc/frcnc_ns3_agents50_seed0_best.pt" \
      --qnet_label "{D}/results/dn_dcod/<job_nhan>_qnet.pt" --qnet_nolabel "{D}/results/dn_dcod/<job_khong_nhan>_qnet.pt" \
      --trace "{D}/data2/out_ip_header_droptail_seed10_run1.csv"        # (tuy chon) do ca vong lap phat lai
Tat ca tham so --... deu tuy chon; thieu thi do tren kien truc voi trong so ngau nhien (chi phi nhu nhau).
Luu y: do tren CPU 1 luong (khong GPU) de so sanh voi bo dinh tuyen; ghi ro CPU/phien ban torch trong luan an.
"""
import os, sys, time, json, argparse, platform
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

SEQ_LEN, N_FEAT, N_CLASS = 48, 15, 3          # theo train_frcnc.py
STATE_DIM_NOLABEL, STATE_DIM_LABEL, N_ACT, HID = 4, 7, 4, 64


class Wavelet(nn.Module):
    """Wav-KAN da wavelet (K=3, Mexican Hat) - dung nhu train_frcnc.py::WaveletKANActivation."""
    def __init__(self, c, K=3):
        super().__init__()
        self.K = K
        self.scale = nn.Parameter(torch.ones(K, c))
        self.translation = nn.Parameter(torch.linspace(-1.5, 1.5, K).view(K, 1).repeat(1, c).clone())
        self.wavelet_weight = nn.Parameter(torch.full((K, c), 1.0 / K))
        self.base_weight = nn.Parameter(torch.full((c,), .5))
    def forward(self, x):  # (B, C, L)
        B, C, L = x.shape
        s = self.scale.view(1, self.K, C, 1).clamp(min=1e-3); b = self.translation.view(1, self.K, C, 1)
        u = (x.unsqueeze(1) - b) / s
        comb = (self.wavelet_weight.view(1, self.K, C, 1) * (1 - u ** 2) * torch.exp(-.5 * u ** 2)).sum(1)
        return comb + self.base_weight.view(1, -1, 1) * F.silu(x)


class WCNN(nn.Module):
    def __init__(self, act1_wavelet=False, act2_wavelet=True, K=3):
        super().__init__()
        self.conv1 = nn.Conv1d(N_FEAT, 32, 3, padding=1); self.bn1 = nn.BatchNorm1d(32)
        self.act1 = Wavelet(32, K) if act1_wavelet else nn.ReLU()
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1); self.bn2 = nn.BatchNorm1d(64)
        self.act2 = Wavelet(64, K) if act2_wavelet else nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1); self.fc1 = nn.Linear(64, 32); self.dropout = nn.Dropout(.2)
        self.fc2 = nn.Linear(32, N_CLASS)
    def forward(self, x):  # (B, L, F)
        x = x.transpose(1, 2); x = self.act1(self.bn1(self.conv1(x))); x = self.act2(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1); return self.fc2(self.dropout(F.relu(self.fc1(x))))


class QNet(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.fc1 = nn.Linear(sd, HID); self.fc2 = nn.Linear(HID, HID); self.fc3 = nn.Linear(HID, N_ACT)
    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def n_params(m): return sum(p.numel() for p in m.parameters())

def fwd(m, x):
    # STT14: do suy luan KHONG dung do thi tu dong dao ham (ban cu goi w(x1) khong boc no_grad nen tinh ca chi phi dung do thi)
    with torch.inference_mode():
        return m(x)

def flops(m, x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    return fc.get_total_flops()          # tinh ca phep nhan-cong (1 MAC = 2 FLOPs); chi conv/linear

def latency_us(fn, n=20000, warm=500, cuda=False):
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for _ in range(warm): fn()
    sync()
    t = np.empty(n)
    for i in range(n):
        a = time.perf_counter_ns(); fn(); sync(); t[i] = (time.perf_counter_ns() - a) / 1e3
    return dict(mean=t.mean(), median=np.median(t), p95=np.percentile(t, 95), p99=np.percentile(t, 99))

def file_kb(p): return os.path.getsize(p) / 1024 if p and os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./chi_phi")
    ap.add_argument("--frcnc_ckpt"); ap.add_argument("--qnet_label"); ap.add_argument("--qnet_nolabel")
    ap.add_argument("--trace", help="vet DropTail (tuy chon) de do ca vong lap phat lai theo goi")
    ap.add_argument("--n_iter", type=int, default=20000)
    ap.add_argument("--gpu", action="store_true", help="do them tren GPU (can runtime GPU); dong CPU van la so chinh")
    ap.add_argument("--avg_pkts_per_flow", type=float, default=None,
                    help="so goi TB moi luong de quy doi chi phi FRCNC ra µs/goi (tuy chon)")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    torch.set_num_threads(1); torch.manual_seed(0)
    info = dict(cpu=platform.processor() or platform.machine(), platform=platform.platform(),
                torch=torch.__version__, threads=1, device="cpu")
    try:
        import subprocess; info["cpu_model"] = subprocess.check_output("lscpu | grep 'Model name'", shell=True).decode().split(":")[1].strip()
    except Exception: pass

    rows = []
    # ---- FRCNC (WCNN Wav-KAN) ----
    a1, a2, K = False, True, 3
    sd = None
    if a.frcnc_ckpt and os.path.exists(a.frcnc_ckpt):
        ck = torch.load(a.frcnc_ckpt, map_location="cpu"); sd = ck.get("model_state", ck)
        a1 = "act1.scale" in sd; a2 = "act2.scale" in sd
        for k in ("act2.scale", "act1.scale"):
            if k in sd: K = sd[k].shape[0] if sd[k].ndim == 2 else 1; break
    w = WCNN(a1, a2, K).eval()
    if sd is not None: w.load_state_dict(sd)
    x1 = torch.randn(1, SEQ_LEN, N_FEAT); x64 = torch.randn(64, SEQ_LEN, N_FEAT)
    L1 = latency_us(lambda: fwd(w, x1), a.n_iter)
    L64 = latency_us(lambda: fwd(w, x64), max(a.n_iter // 20, 500))
    rows.append(dict(mo_hinh="FRCNC (WCNN Wav-KAN), 1 luong", tham_so=n_params(w), kb_fp32=n_params(w) * 4 / 1024,
                     kb_file=file_kb(a.frcnc_ckpt), flops=flops(w, x1),
                     us_mean=L1["mean"], us_median=L1["median"], us_p95=L1["p95"], us_p99=L1["p99"],
                     ghi_chu=f"input (1,{SEQ_LEN},{N_FEAT}); act1={'Wavelet' if a1 else 'ReLU'}, act2={'Wavelet K='+str(K) if a2 else 'ReLU'}; chay 1 lan/luong"))
    rows.append(dict(mo_hinh="FRCNC, batch 64 (µs/mau)", tham_so=n_params(w), kb_fp32=n_params(w) * 4 / 1024,
                     flops=flops(w, x64) / 64, us_mean=L64["mean"] / 64, us_median=L64["median"] / 64,
                     us_p95=L64["p95"] / 64, us_p99=L64["p99"] / 64, ghi_chu="chia deu cho 64 mau"))
    if a.avg_pkts_per_flow:
        rows.append(dict(mo_hinh="FRCNC quy doi µs/goi", us_mean=L1["mean"] / a.avg_pkts_per_flow,
                         us_median=L1["median"] / a.avg_pkts_per_flow, ghi_chu=f"chia {a.avg_pkts_per_flow:g} goi/luong"))
    # ---- DQN ----
    for name, sdim, path in (("DN-dCoD nhung nhan (state 7)", STATE_DIM_LABEL, a.qnet_label),
                             ("DN-dCoD khong nhan (state 4)", STATE_DIM_NOLABEL, a.qnet_nolabel)):
        q = QNet(sdim).eval()
        if path and os.path.exists(path):
            ck = torch.load(path, map_location="cpu"); assert ck["state_dim"] == sdim, f"{path}: state_dim={ck['state_dim']}"
            q.load_state_dict(ck["model_state"])
        s = torch.randn(1, sdim)
        def act(): 
            with torch.no_grad(): return int(q(s).argmax(1))
        Lq = latency_us(act, a.n_iter)
        rows.append(dict(mo_hinh=name, tham_so=n_params(q), kb_fp32=n_params(q) * 4 / 1024, kb_file=file_kb(path),
                         flops=flops(q, s), us_mean=Lq["mean"], us_median=Lq["median"], us_p95=Lq["p95"], us_p99=Lq["p99"],
                         ghi_chu="MLP 2 lop an x64; 1 quyet dinh/goi (forward + argmax)"))
    # ---- vong lap phat lai theo goi (tuy chon) ----
    if a.trace and os.path.exists(a.trace):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import dcod_env
        for lm, sdim in (("none", STATE_DIM_NOLABEL), ("external", STATE_DIM_LABEL)):
            env = dcod_env.DCoDEnv(a.trace, direction=0, label_mode=lm, max_steps=a.n_iter)
            if lm == "external": env.set_label_provider(lambda row: "Sheep")
            q = QNet(sdim).eval(); st = env.reset(); t = []
            for _ in range(min(a.n_iter, env.n - 1)):
                t0 = time.perf_counter_ns()
                with torch.no_grad(): ac = int(q(torch.from_numpy(st).unsqueeze(0)).argmax(1))
                st, r, done, _ = env.step(ac); t.append((time.perf_counter_ns() - t0) / 1e3)
                if done: break
            t = np.array(t)
            rows.append(dict(mo_hinh=f"Vong lap/goi (suy luan + env.step), {lm}", us_mean=t.mean(), us_median=np.median(t),
                             us_p95=np.percentile(t, 95), us_p99=np.percentile(t, 99),
                             ghi_chu="Python phat lai: gom ca mo phong hang doi + tinh phan thuong; la can tren, khong phai ban C trong router"))
    # ---- GPU (tham khao) ----
    if a.gpu:
        if not torch.cuda.is_available():
            print("[canh bao] --gpu nhung khong co CUDA (runtime Colab chua chon GPU hoac torch ban +cpu) -> bo qua")
        else:
            dev = torch.device("cuda"); info["gpu"] = torch.cuda.get_device_name(0)
            wg = w.to(dev).eval()
            for bs in (1, 64, 1024):
                xg = torch.randn(bs, SEQ_LEN, N_FEAT, device=dev)
                def f(): 
                    with torch.no_grad(): wg(xg)
                Lg = latency_us(f, 5000 if bs == 1 else 2000, 200, cuda=True)
                rows.append(dict(mo_hinh=f"[GPU] FRCNC, batch {bs} (µs/mau)", tham_so=n_params(w), us_mean=Lg["mean"] / bs,
                                 us_median=Lg["median"] / bs, us_p95=Lg["p95"] / bs, us_p99=Lg["p99"] / bs,
                                 ghi_chu=f"{info['gpu']}; da dong bo cuda; thoi gian ca lo chia {bs}"))
            for name, sdim in (("nhung nhan (state 7)", STATE_DIM_LABEL), ("khong nhan (state 4)", STATE_DIM_NOLABEL)):
                qg = QNet(sdim).to(dev).eval(); sg = torch.randn(1, sdim, device=dev)
                def g():
                    with torch.no_grad(): return int(qg(sg).argmax(1))      # int() ep dong bo nhu luc dung thuc te
                Lq = latency_us(g, 5000, 200, cuda=True)
                rows.append(dict(mo_hinh=f"[GPU] DN-dCoD {name}", tham_so=n_params(qg), us_mean=Lq["mean"], us_median=Lq["median"],
                                 us_p95=Lq["p95"], us_p99=Lq["p99"], ghi_chu=f"{info['gpu']}; 1 quyet dinh/goi gom ca chuyen ket qua ve CPU"))

    # ---- chi phi truyen thong FRL ----
    kb = n_params(w) * 4 / 1024
    comm = [dict(n_agent=n, kb_moi_vong_len=n * kb, mb_100_vong_len_xuong=2 * n * kb * 100 / 1024) for n in (6, 20, 50)]

    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out_dir, "chi_phi_mo_hinh.csv"), index=False)
    pd.DataFrame(comm).to_csv(os.path.join(a.out_dir, "chi_phi_truyen_thong_FRL.csv"), index=False)
    json.dump(info, open(os.path.join(a.out_dir, "may_do.json"), "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    print("\n=== MAY DO ===", json.dumps(info, ensure_ascii=False))
    print("\n=== CHI PHI MO HINH (µs: 1 luong CPU) ===")
    print(df.drop(columns=["ghi_chu"]).round(2).to_string(index=False))
    print("\n=== TRUYEN THONG FRL (tham so WCNN, fp32; len+xuong) ===")
    print(pd.DataFrame(comm).round(1).to_string(index=False))
    print("\nLuu o", a.out_dir)

if __name__ == "__main__":
    main()
