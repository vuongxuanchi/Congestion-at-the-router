# Congestion at the router: FRCNC và DN-dCoD

> **English summary.** Source code, data pointers and a reproduction guide for the PhD thesis *"An intelligent mechanism for congestion control at the router: FRCNC and DN-dCoD"* (Vương Xuân Chí, Nguyen Tat Thanh University). **FRCNC** classifies flows into Mice / Sheep / Elephant from raw packet sequences using federated learning; **DN-dCoD** is a DQN that tunes a dynamic CoDel (dCoDel) using the flow label. Everything is evaluated in NS-3 and by offline trace replay, not on router hardware. NS-3 traces (Data1): <https://doi.org/10.5281/zenodo.23831638>. UKMDDoSDN (Data2): <https://doi.org/10.17632/43nfv26gpk>. Section 5 below is the minimal path from raw data to the result tables.

---

**Cơ chế thông minh điều khiển tắc nghẽn tại bộ định tuyến: FRCNC và DN-dCoD.**
Mã nguồn, dữ liệu và hướng dẫn tái lập kết quả của luận án tiến sĩ của Vương Xuân Chí (Trường Đại học Nguyễn Tất Thành, khóa 22PIT1A), dưới sự hướng dẫn của TS. Nguyễn Kim Quốc và GS.TS. Phan Thị Tươi.

Mã nguồn tại thẻ `luan-an` ứng với bản luận án nộp. Mọi bảng kết quả trong luận án có thể tái lập theo quy trình ở mục 5 (Phụ lục C0 của luận án).

## 1. Tổng quan

Luận án đề xuất hai thành phần phối hợp tại bộ định tuyến:

| Thành phần | Chức năng | Mục trong luận án |
|---|---|---|
| **WCNN / FRCNC** | Phân loại luồng thành **Mice / Sheep / Elephant** từ chuỗi gói tin thô. WCNN là CNN có khối tích chập thứ hai dùng hàm kích hoạt Wav-KAN (ba wavelet Mexican Hat học được). FRCNC huấn luyện WCNN bằng học liên kết (FedAvg), mỗi bộ định tuyến là một tác tử; dữ liệu gói thô không rời khỏi bộ định tuyến. | 3.6.1, 5.1 |
| **dCoDel** | CoDel (RFC 8289) với Target và Interval điều chỉnh động. | 3.1.2, 3.6.2 |
| **DN-dCoD** | Mạng DQN điều chỉnh độ trễ mục tiêu của dCoDel. Trạng thái 7 chiều có nhãn FRCNC; trọng số phần thưởng β phụ thuộc nhãn. Bản không nhãn (trạng thái 4 chiều) dùng làm đối chứng. | 3.6.2, 5.3 |

Mọi kết quả thu từ mô phỏng NS-3 và phát lại vết ngoại tuyến (kể cả vết dựng từ bộ dữ liệu UKMDDoSDN). Chưa có kết quả đo trên bộ định tuyến thật.

## 2. Cấu trúc kho mã

```
.
├── README.md            quy trình tái lập (tệp này)
├── requirements.txt     phiên bản thư viện Python
├── LICENSE              giấy phép mã nguồn (MIT)
├── LICENSE-DATA.md      giấy phép dữ liệu (Data1: CC BY 4.0; Data2: theo tác giả UKMDDoSDN)
├── DATA/                cách tải và bố trí Data1, Data2
├── Experiment 1/        phân loại luồng (Phụ lục C1)
├── Experiment 2/        khử biến WCNN (Phụ lục C2)
├── Experiment 3/        kịch bản NS-3 và so sánh cơ chế quản lý hàng đợi (Phụ lục C3)
├── Experiment 4/        độ tin cậy thống kê (Phụ lục C4)
└── Experiment 5/        DN-dCoD điều khiển theo tham số ưu tiên (Phụ lục C5)
```

| Thư mục | Nội dung | Bảng và hình tạo ra |
|---|---|---|
| `Experiment 1/` | RF, XGBoost, SVM, CNN, WCNN, FRCNC; kiểm chứng nhãn; kiểm tra rò rỉ; tổng quát hóa | Bảng 5.1 đến 5.6, kiểm chứng nhãn (5.1.5) |
| `Experiment 2/` | Khử biến WCNN (v1 đến v4) | Bảng và hình khử biến |
| `Experiment 3/` | NS-3 vòng kín (nhóm B, 7 cơ chế), phát lại ngoại tuyến (nhóm A: CoDel phát lại, dCoDel, DN-dCoD), chi phí tính toán | Bảng 5.15, Bảng 5.16 và 5.17 (nhóm A), bảng chi phí (5.6) |
| `Experiment 4/` | Welch, Mann-Whitney, Wilcoxon + Holm, Friedman + Nemenyi | Kiểm định ở 5.1.2 và 5.3.2, biểu đồ theo seed |
| `Experiment 5/` | DN-dCoD theo tham số ưu tiên λ, thử đa tải, đối chứng UKM, quét độ nhạy | Mục 5.4 |

Danh sách từng tệp và chức năng ở mục 7 và Phụ lục C1 đến C5 của luận án.

## 3. Môi trường (Bảng C0.1)

| Thành phần | Giá trị |
|---|---|
| Mô phỏng NS-3 | NS-3.42, Ubuntu g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0; kịch bản `scratch/simulation_la50_v6b.cc`; biên dịch bằng `./ns3 build scratch/simulation_la50_v6b` |
| Huấn luyện và phân tích | Python 3.13.18; PyTorch 2.14.1 (CUDA 13.0, fp32), NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.16.3, statsmodels 0.15.0, Matplotlib 3.10.0 |
| Phần cứng | Huấn luyện và đo chi phí: Google Colab, CPU Intel Xeon 2,20 GHz, GPU NVIDIA L4. Chạy NS-3: máy ảo VMware cấp 2 lõi (vi xử lý máy chủ 11th Gen Intel Core i7-1185G7, 3,00 GHz), RAM 4 GB, ổ đĩa ảo 60 GB; mỗi vết khoảng 280 MB, 45 vết của nhóm B chiếm khoảng 12 GB |
| Seed | Phân loại: seed 0-9, seed chia dữ liệu 42. NS-3 nhóm B: seed 1-10, run = 1. Nhóm A: seed 1-9 và 11 (đánh giá), seed 10 (huấn luyện DQN). UKM: lần chạy 0 (huấn luyện), 1-10 (đánh giá) |

> `simulation_la50_v6b.cc` là `simulation_la50_v6.cc` thêm tùy chọn `--anim` (mặc định tắt NetAnim để chạy song song nhiều lần). Phần mô phỏng, lưu lượng và vết đầu ra của hai bản giống hệt nhau.

Cài thư viện Python:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Các tập ở `Experiment 4/` và `Experiment 5/` gọi lại mô-đun ở `Experiment 3/` (`analyze_aqm_comparison`, `dcod_env`, `train_dqn_dcod`, ...). Trước khi chạy, đặt:

```bash
export LUANAN_DATA_DIR=/duong/dan/data      # thư mục gốc dữ liệu (xem DATA/README.md)
export LUANAN_TRACE_DIR=/duong/dan/vet_ns3  # thư mục chứa vết out_ip_header_*.csv
export PYTHONPATH="$PWD/Experiment 3:$PYTHONPATH"
```

## 4. Dữ liệu

| Mã | Bộ dữ liệu | Nơi lưu | Dùng cho |
|---|---|---|---|
| Data1 | Vết gói tin NS-3 tự sinh (từ `Experiment 3/simulation_la50_v6b.cc`), có thêm 45 vết của nhóm B | Zenodo: <https://doi.org/10.5281/zenodo.23831638> | Thực nghiệm 1 đến 5 |
| Data2 | UKMDDoSDN (công khai) | Mendeley Data: <https://doi.org/10.17632/43nfv26gpk> (Bin Mokti, M. A., 2025) | Phân loại trên dữ liệu thực, môi trường AQM UKM |

Tên tệp vết: `out_ip_header_{cơ chế}_seed{S}_run1.csv`, với cơ chế thuộc `droptail codel fqcodel red ared pie cake`. Bảng cửa sổ và chuỗi gói cho phân loại: `ns3_window_6.csv`, `ns3_sequence_6.csv`, `ukm_window_2.csv`, `ukm_sequence_2.csv`. UKMDDoSDN dùng theo giấy phép của tác giả bộ dữ liệu và **không** được phân phối lại trong kho này. Cách bố trí thư mục: xem [`DATA/README.md`](DATA/README.md).

## 5. Quy trình tái lập tối thiểu, từ dữ liệu đến bảng kết quả (Bảng C0.2)

| Bước | Thư mục | Lệnh | Kết quả đầu ra và bảng đối chiếu |
|---|---|---|---|
| 1. Sinh vết NS-3 | `Experiment 3/` | `./chay_aqm_10seed.sh` (biến `DEST`, `QDISCS`, `SEEDS`, `P`; bỏ qua vết đã có) | `out_ip_header_{cơ chế}_seed{S}_run1.csv` (Data1) |
| 2. Phân tích nhóm B | `Experiment 3/` | `python phan_tich_aqm_10seed.py --delivered_only --payload_match auto --buffer 300` | Bảng 5.15 (7 cơ chế, 10 seed) |
| 3. Phát lại nhóm A | `Experiment 3/` | `python simulate_codel_replay.py` rồi `python eval_dcod_multiseed.py` | Bảng 5.16 và 5.17 (CoDel phát lại, dCoDel, DN-dCoD; Wilcoxon + Holm) |
| 4. Phân loại | `Experiment 1/`, `Experiment 4/` | `python train_ns3_multiseed.py`; `python train_ukm_multiseed.py`; `python stat_tests_exp4.py` | Bảng 5.2 đến 5.5 và bảng kiểm định CNN - WCNN |
| 5. Chi phí tính toán | `Experiment 3/` | `python do_chi_phi_tinh_toan.py` | Bảng chi phí tính toán (mục 5.6) |

Ví dụ đầy đủ tham số:

```bash
# Bước 1 - sinh vết (NS-3.42 đã cài; khoảng 1 giờ mỗi vết trên máy ảo 2 lõi)
cd "Experiment 3"
NS3_DIR=~/ns-allinone-3.42/ns-3.42 DEST="$LUANAN_TRACE_DIR" P=1 ./chay_aqm_10seed.sh
# Nhóm A cần thêm vết DropTail seed 11:
NS3_DIR=~/ns-allinone-3.42/ns-3.42 DEST="$LUANAN_TRACE_DIR" QDISCS=droptail SEEDS=11 ./chay_aqm_10seed.sh

# Bước 2 - nhóm B (seed 1-10)
python phan_tich_aqm_10seed.py --data_dir "$LUANAN_TRACE_DIR" --seeds 1 2 3 4 5 6 7 8 9 10 \
       --delivered_only --payload_match auto --buffer 300

# Bước 3 - nhóm A (đánh giá seed 1-9 và 11; seed 10 là vết huấn luyện DQN)
python simulate_codel_replay.py --data_dir "$LUANAN_TRACE_DIR" --seeds 1 2 3 4 5 6 7 8 9 11
python eval_dcod_multiseed.py --seeds 1 2 3 4 5 6 7 8 9 11

# Bước 4 - phân loại (GPU), rồi kiểm định
cd "../Experiment 1"
python train_ns3_multiseed.py
python train_ukm_multiseed.py
cd "../Experiment 4"
python stat_tests_exp4.py --cls

# Bước 5 - chi phí tính toán (CPU một luồng; thêm --gpu nếu có GPU)
cd "../Experiment 3"
python do_chi_phi_tinh_toan.py --out_dir ./chi_phi \
       --frcnc_ckpt <checkpoint FRCNC> --trace "$LUANAN_TRACE_DIR/out_ip_header_droptail_seed10_run1.csv"
```

Mọi tập Python đều có `--help`. Mỗi bước bỏ qua kết quả đã có, nên chạy lại được sau khi bị ngắt.

**Kiểm tra nhanh nhất (khoảng 1 giờ):** chạy Bước 1 cho một cơ chế và một seed (`QDISCS=pie SEEDS=1`), rồi chạy Bước 2 với `--aqms pie --seeds 1` và đối chiếu dòng tương ứng với Bảng 5.15.

Mỗi biến thể DQN chỉ được huấn luyện **một lần** (trên vết seed 10); 10 lần lặp là 10 kịch bản luồng đến, không phải 10 lần huấn luyện (luận án, mục 4.2.4).

### Các bước bổ sung

| Mục đích | Thư mục | Lệnh |
|---|---|---|
| FRCNC (50 tác tử) trên NS-3 và UKM | `Experiment 1/` | `python train_frcnc.py`, `python train_frcnc_ukm.py` |
| Mô hình cổ điển (RF, XGBoost, SVM) | `Experiment 1/` | `python train_classical_ml.py` |
| Kiểm chứng nhãn, kiểm tra rò rỉ | `Experiment 1/` | `python kiem_chung_nhan.py`, `python kiem_chung_nhan_luong.py`, `python kiem_tra_ro_ri.py` |
| Khử biến WCNN | `Experiment 2/` | `python train_wcnn_ablation.py`, `python plot_ablation_line.py` |
| Huấn luyện lại DN-dCoD | `Experiment 3/` | `python train_dqn_dcod.py`, `python run_dn_dcod_labeled.py`, `python train_dn_dcod_v2.py` |
| Friedman + Nemenyi cho AQM | `Experiment 4/` | `python stat_tests_exp4.py --collect_aqm ...` rồi `--wide_csv aqm_wide_avg_delay_ms.csv --lower_better` |
| Tham số ưu tiên λ, đa tải | `Experiment 5/` | `python pref_ctrl.py`, `python eval_da_tai.py`, `python sweep_ctrl3.py` |

## 6. Giá trị đối chiếu

Dùng bảng này để kiểm tra một lần chạy có tái lập được kết quả luận án không (chênh lệch nhỏ do phiên bản thư viện là bình thường):

| Đại lượng | Giá trị trong luận án |
|---|---|
| Accuracy CNN, NS-3 (10 seed) | 0,8863 ± 0,0018 |
| Accuracy WCNN, NS-3 (10 seed) | 0,8899 ± 0,0015 |
| FRCNC (50 tác tử), một lần đánh giá | 0,8725 |
| Thông lượng nhóm B (cả 7 cơ chế) | 9,57 đến 9,61 Mbps |
| Trễ trung bình nhóm B (ms) | ARED 9,22; RED 10,08; PIE 15,79; CAKE 34,65; CoDel 91,96; FQ-CoDel 115,38 |
| Trễ trung bình nhóm A (ms) | CoDel phát lại 7,79; dCoDel 6,44 |
| DN-dCoD (nhúng nhãn) so với dCoDel trên NS-3 | trễ -39%; mất gói +3,88 điểm phần trăm; thông lượng khoảng -2% |
| Chi phí suy luận DN-dCoD | khoảng 62,6 µs mỗi quyết định trên một luồng CPU (đo phần mềm) |

## 7. Danh mục tệp

### Experiment 3 (Phụ lục C3, gồm các tập thêm theo Bảng C0.3)

| Mã nguồn | Chức năng |
|---|---|
| `simulation_la50_v6b.cc` | Kịch bản NS-3 vòng kín: 50 nút, 300 luồng ba lớp, nút cổ chai 10 Mbps, bộ đệm 300 gói; chọn cơ chế bằng `--qdisc`; sinh vết ENQUEUE/DEQUEUE/DROP |
| `chay_aqm_10seed.sh` | Chạy 7 cơ chế × seed 1-10, bỏ qua vết đã có và kiểm tra kích thước tập vết |
| `phan_tich_aqm_10seed.py` | Tính trễ, p95, độ dài hàng đợi (theo định luật Little), mất gói, thông lượng, Jain cho nhóm B và nhóm A; chỉ tính gói đã chuyển đi (`--delivered_only`) |
| `simulate_codel_replay.py` | CoDel theo RFC 8289 (target 5 ms, interval 100 ms) phát lại trên vết DropTail, cùng mô hình phục vụ với `simulate_dcodel.py` |
| `simulate_dcodel.py` | dCoDel phát lại ngoại tuyến trên vết DropTail |
| `dcod_env.py` | Môi trường kiểu Gym cho DN-dCoD (có nhãn và không nhãn) |
| `train_dqn_dcod.py` | Huấn luyện DQN cho DN-dCoD |
| `compute_frcnc_labels.py` | Gán nhãn FRCNC cho từng cửa sổ (luồng, 1 s) của vết DropTail |
| `run_dn_dcod_labeled.py` | Nối nhãn FRCNC vào môi trường và huấn luyện DN-dCoD có nhãn |
| `train_dn_dcod_v2.py` | Huấn luyện lại DN-dCoD để theo dõi hội tụ (NS-3 và UKM) |
| `eval_dcod_multiseed.py` | Đánh giá dCoDel, DN-dCoD không nhãn và nhúng nhãn trên nhiều seed bằng chính sách đã huấn luyện |
| `run_ukm_dcod.py` | Thực nghiệm 3 trên vết dựng từ UKMDDoSDN |
| `analyze_aqm_comparison.py` | Tính 5 chỉ tiêu AQM theo mục 4.3.2 (dùng chung cho Thực nghiệm 4, 5) |
| `phan_tich_theo_lop.py` | Chỉ số theo lớp luồng Mice / Sheep / Elephant |
| `plot_dn_dcod_from_log.py` | Vẽ đường hội tụ DN-dCoD từ nhật ký có sẵn |
| `do_chi_phi_tinh_toan.py` | Số tham số, kích thước, FLOPs, độ trễ suy luận của FRCNC và DN-dCoD |

### Experiment 1, 2, 4, 5

| Thư mục | Tệp |
|---|---|
| `Experiment 1/` | `train_ns3_multiseed.py`, `train_ukm_multiseed.py` (CNN và WCNN, 10 seed); `train_frcnc.py`, `train_frcnc_ukm.py` (FRCNC); `train_classical_ml.py` (RF, XGBoost, SVM); `summarize_thuc_nghiem_1.py`; `analyze_generalization_all.py`; `kiem_chung_nhan.py`, `kiem_chung_nhan_luong.py` (kiểm chứng nhãn); `kiem_tra_ro_ri.py` (rò rỉ dữ liệu); `do_toc_do_hoi_tu.py` (tốc độ hội tụ DN-dCoD); `dung_lai_log_frcnc.py` và `logs/frcnc_wcnninit_log.txt` (dựng lại nhật ký FRCNC) |
| `Experiment 2/` | `train_wcnn_ablation.py`, `import_wcnn_as_v4.py`, `plot_ablation_line.py` |
| `Experiment 4/` | `stat_tests_exp4.py`, `plot_perseed_accuracy.py`, `ve_line_3co_che.py`, `ve_bieu_do_show.py` |
| `Experiment 5/` | `pref_ctrl.py`, `eval_da_tai.py`, `online_adapt.py`, `ukm_mo_rong.py`, `kiem_ctrl3.py`, `kiem_ctrl3_ns3.py`, `sweep_ctrl3.py`, `ve_ctrl3_3d.py`, `ve_ctrl3_sweep_3d.py`, `ve_phan_thuong_3d.py` |

## 8. Phạm vi và hạn chế

- Kết quả thu từ NS-3 và phát lại vết ngoại tuyến; **chưa** đo trên phần cứng bộ định tuyến, và phần phát lại không có phản hồi TCP đầu cuối.
- Mỗi biến thể DQN huấn luyện một lần; các kiểm định đa seed đo mức nhất quán theo kịch bản luồng đến, không đo phương sai của huấn luyện.
- Nhãn Mice / Sheep / Elephant là nhãn hành vi xác định theo phân vị; mức khớp với chuẩn độc lập ở mức vừa phải (kappa 0,274 ở cấp cửa sổ, 0,464 ở cấp luồng).
- Trong cấu hình này, CoDel và FQ-CoDel của NS-3 cho độ trễ cao hơn nhiều so với mục tiêu thiết kế; kết quả được ghi nhận như đo được và chưa giải thích nguyên nhân.

## 9. Giấy phép

- Mã nguồn: MIT, xem [`LICENSE`](LICENSE).
- Data1 (vết NS-3 trên Zenodo): CC BY 4.0, xem [`LICENSE-DATA.md`](LICENSE-DATA.md).
- Data2 (UKMDDoSDN): dùng theo giấy phép của tác giả bộ dữ liệu trên Mendeley Data; kho này không phân phối lại.

## 10. Trích dẫn

Nếu dùng mã hoặc vết NS-3 này, vui lòng trích dẫn:

```
Vương Xuân Chí. NS-3 Packet-Level Trace Dataset of Network Congestion at a Bottleneck Link.
Zenodo (2026). https://doi.org/10.5281/zenodo.23831638
```

và luận án: Vương Xuân Chí, *Cơ chế thông minh điều khiển tắc nghẽn tại bộ định tuyến: FRCNC và DN-dCoD*, Luận án tiến sĩ, Trường Đại học Nguyễn Tất Thành (2026).

## 11. Liên hệ

Mở Issue trong kho này nếu có câu hỏi về việc tái lập.

