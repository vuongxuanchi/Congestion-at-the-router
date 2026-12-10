# Congestion at the router: FRCNC và DN-dCoD

> **English summary.** Source code, data pointers and a reproduction guide for the PhD thesis *"An intelligent mechanism for congestion control at the router: FRCNC and DN-dCoD"* (Vương Xuân Chí, Nguyen Tat Thanh University). **FRCNC** classifies flows into Mice / Sheep / Elephant from raw packet sequences using federated learning; **DN-dCoD** is a DQN that tunes a dynamic CoDel (dCoDel) using the flow label. Everything is evaluated in NS-3 and by offline trace replay, not on router hardware. NS-3 traces: <https://doi.org/10.5281/zenodo.23831638>. The code at tag `luan-an` matches the thesis version V5.

---

**Cơ chế thông minh điều khiển tắc nghẽn tại bộ định tuyến: FRCNC và DN-dCoD.**
Mã nguồn, dữ liệu và hướng dẫn tái lập kết quả của luận án tiến sĩ của Vương Xuân Chí (Trường Đại học Nguyễn Tất Thành), dưới sự hướng dẫn của TS. Nguyễn Kim Quốc và GS.TS. NGND Phan Thị Tươi.

Mã nguồn tại thẻ `luan-an` ứng với bản **Luận án V5**. Các bảng kết quả trong luận án có thể tái lập theo các bước ở mục 5.

## 1. Tổng quan

Luận án đề xuất hai thành phần phối hợp tại bộ định tuyến:

| Thành phần | Chức năng | Mục trong luận án |
|---|---|---|
| **WCNN / FRCNC** | Phân loại luồng thành **Mice / Sheep / Elephant** từ chuỗi gói tin thô. WCNN là CNN có khối tích chập thứ hai dùng hàm kích hoạt Wav-KAN (ba wavelet Mexican Hat học được). FRCNC huấn luyện WCNN bằng học liên kết (FedAvg), mỗi bộ định tuyến là một tác tử; dữ liệu gói thô không rời khỏi bộ định tuyến. | 3.6.1, 5.1 |
| **dCoDel** | CoDel (RFC 8289) với Target và Interval điều chỉnh động. | 3.1.2, 3.6.2 |
| **DN-dCoD** | Mạng DQN điều chỉnh độ trễ mục tiêu của dCoDel. Trạng thái 7 chiều có nhãn FRCNC; trọng số phần thưởng β phụ thuộc nhãn. Bản không nhãn (trạng thái 4 chiều) dùng làm đối chứng. | 3.6.2, 5.3 |

Mọi kết quả thu từ mô phỏng NS-3 và phát lại vết ngoại tuyến (kể cả vết dựng từ bộ dữ liệu UKMDDoSDN). Chưa có kết quả đo trên bộ định tuyến thật.

## 2. Cấu trúc thư mục

| Thư mục | Nội dung | Phụ lục luận án | Bảng và hình tạo ra |
|---|---|---|---|
| `DATA/` | Liên kết và tệp mẫu nhỏ của các bộ dữ liệu (mục 4) | C0 | không |
| `Experiment 1/` | Phân loại luồng: RF, XGBoost, SVM, CNN, WCNN, FRCNC; kiểm chứng nhãn; kiểm tra rò rỉ; tổng quát hóa | C1 | Bảng 5.1-5.6, kiểm chứng nhãn (5.1.5) |
| `Experiment 2/` | Khử biến WCNN (v1 đến v4) | C2 | Bảng và hình khử biến |
| `Experiment 3/` | So sánh cơ chế quản lý hàng đợi: NS-3 vòng kín (nhóm B, 7 AQM), phát lại ngoại tuyến (nhóm A: CoDel phát lại, dCoDel, DN-dCoD) | C3 | Bảng 5.14 và các bảng nhóm A |
| `Experiment 4/` | Độ tin cậy thống kê: Welch, Mann-Whitney, Wilcoxon + Holm, Friedman + Nemenyi | C4 | Kiểm định ở 5.1.2 và 5.3.2, biểu đồ theo seed |
| `Experiment 5/` | DN-dCoD điều khiển theo tham số ưu tiên λ, thử đa tải, đối chứng UKM, quét độ nhạy | C5 | Mục 5.4 |

Danh sách từng tệp mã và chức năng nằm ở Phụ lục C1 đến C5 của luận án.

## 3. Môi trường

| Thành phần | Giá trị dùng cho kết quả trong luận án |
|---|---|
| NS-3 | NS-3.42, Ubuntu 22.04.5 LTS (64-bit) trên máy ảo VMware; g++ 11.4.0 |
| Máy ảo | 2 lõi, RAM 4 GB, đĩa 60 GB. Mỗi vết khoảng 280 MB; 45 vết của nhóm B chiếm khoảng 12 GB |
| Huấn luyện và phân tích | Google Colab, Python 3.13.18, PyTorch 2.14.1 (CUDA 13.0, fp32), NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.16.3, statsmodels 0.15.0, Matplotlib 3.10.0 |
| Đo chi phí tính toán | Colab, CPU Intel Xeon 2,20 GHz (một luồng), GPU NVIDIA L4, **PyTorch 2.11.0** |

Cài thư viện Python:

```bash
pip install -r requirements.txt
```

> Số đo chi phí tính toán (mục 5.6 của luận án) dùng PyTorch 2.11.0; các kết quả khác không phụ thuộc vào sự khác biệt phiên bản này.

## 4. Dữ liệu

| Bộ dữ liệu | Nơi lưu | Dùng cho |
|---|---|---|
| Vết gói tin NS-3 (sinh từ kịch bản trong `Experiment 3/`) | Zenodo: <https://doi.org/10.5281/zenodo.23831638> | Thực nghiệm 1 đến 5 |
| UKMDDoSDN (công khai) | Mendeley Data: <https://doi.org/10.17632/43nfv26gpk> (Bin Mokti, M. A., 2025) | Phân loại trên dữ liệu thực và môi trường AQM UKM |

Tên tệp vết theo mẫu `out_ip_header_{cơ chế}_seed{S}_run1.csv`. Các bảng cửa sổ và chuỗi gói dùng cho phân loại là `ns3_window_6.csv`, `ukm_window_2.csv`, `ukm_sequence_2.csv`. Dữ liệu UKMDDoSDN dùng theo giấy phép của tác giả bộ dữ liệu và không được phân phối lại ở đây.

## 5. Tái lập nhanh

Chạy lệnh trong thư mục ghi ở cột đầu. Sửa biến đường dẫn ở đầu mỗi tệp (hoặc truyền tham số, xem `--help`) để trỏ tới bản dữ liệu của bạn.

| Bước | Thư mục | Lệnh | Đối chiếu với |
|---|---|---|---|
| 1. Sinh vết NS-3 | `Experiment 3/` | `./ns3 build scratch/simulation_la50_v6` rồi `./chay_aqm_10seed.sh` (biến `DEST`, `QDISCS`, `SEEDS`, `P`; bỏ qua vết đã có) | 7 cơ chế × seed 1-10 |
| 2. Phân tích nhóm B | `Experiment 3/` | `python phan_tich_aqm_10seed.py --delivered_only --payload_match auto --buffer 300` | Bảng 5.14 |
| 3. Phát lại nhóm A | `Experiment 3/` | `python simulate_codel_replay.py` rồi `python eval_dcod_multiseed.py` | Các bảng nhóm A (CoDel phát lại, dCoDel, DN-dCoD) |
| 4. Phân loại | `Experiment 1/` | `python train_ns3_multiseed.py`, `python train_ukm_multiseed.py`, `python train_frcnc.py` | Bảng 5.1-5.6 |
| 5. Khử biến | `Experiment 2/` | `python train_wcnn_ablation.py` | Bảng khử biến |
| 6. Thống kê | `Experiment 4/` | `python stat_tests_exp4.py` | Kiểm định CNN so với WCNN và các cơ chế AQM |
| 7. Chi phí | `Experiment 3/` hoặc thư mục gốc | `python do_chi_phi_tinh_toan.py --gpu --frcnc_ckpt <checkpoint> --trace <vết DropTail>` | Bảng chi phí ở mục 5.6 |

**Kiểm tra nhanh nhất (khoảng 1 giờ):** chạy Bước 1 cho một cơ chế và một seed (ví dụ `pie`, seed 1), rồi chạy Bước 2 trên vết đó và đối chiếu dòng tương ứng với Bảng 5.14.

### Seed

| Thực nghiệm | Seed |
|---|---|
| Phân loại (CNN, WCNN) | 0-9; seed chia dữ liệu 42 |
| NS-3 nhóm B | 1-10, run 1 |
| Nhóm A (phát lại ngoại tuyến) | đánh giá seed 1-9 và 11; seed 10 là vết huấn luyện DQN |
| UKM | lần chạy 0 để huấn luyện, lần chạy 1-10 để đánh giá |

Mỗi biến thể DQN chỉ được huấn luyện **một lần**; 10 lần lặp là 10 kịch bản luồng đến, không phải 10 lần huấn luyện (luận án, mục 4.2.4).

## 6. Giá trị đối chiếu

Dùng bảng này để kiểm tra một lần chạy có tái lập được kết quả luận án không (chênh lệch nhỏ do phiên bản thư viện là bình thường):

| Đại lượng | Giá trị trong luận án |
|---|---|
| Accuracy CNN, NS-3 (10 seed) | 0,8863 ± 0,0018 |
| Accuracy WCNN, NS-3 (10 seed) | 0,8899 ± 0,0015 |
| FRCNC (50 tác tử), một lần đánh giá | 0,8725 |
| Thông lượng nhóm B (cả 7 AQM) | 9,57 đến 9,61 Mbps |
| Trễ trung bình nhóm B (ms) | ARED 9,22; RED 10,08; PIE 15,79; CAKE 34,65; CoDel 91,96; FQ-CoDel 115,38 |
| Trễ trung bình nhóm A (ms) | CoDel phát lại 7,79; dCoDel 6,44 |
| DN-dCoD (nhúng nhãn) so với dCoDel trên NS-3 | trễ -39%; mất gói +3,70 điểm phần trăm; thông lượng khoảng -2% |
| Chi phí suy luận DN-dCoD | khoảng 62,6 µs mỗi quyết định trên một luồng CPU (đo phần mềm) |

## 7. Phạm vi và hạn chế

- Kết quả thu từ NS-3 và phát lại vết ngoại tuyến; **chưa** đo trên phần cứng bộ định tuyến, và phần phát lại không có phản hồi TCP đầu cuối.
- Mỗi biến thể DQN huấn luyện một lần; các kiểm định đa seed đo mức nhất quán theo kịch bản luồng đến, không đo phương sai của huấn luyện.
- Nhãn Mice / Sheep / Elephant là nhãn hành vi xác định theo phân vị; mức khớp với chuẩn độc lập ở mức vừa phải (kappa 0,274 ở cấp cửa sổ, 0,464 ở cấp luồng).
- Trong cấu hình này, CoDel và FQ-CoDel của NS-3 cho độ trễ cao hơn nhiều so với mục tiêu thiết kế; kết quả được ghi nhận như đo được và chưa giải thích nguyên nhân.

## 8. Giấy phép

- Mã nguồn: License cc-by-4.0 Creative Commons Attribution 4.0 International
- Dữ liệu vết NS-3 trên Zenodo: CC BY 4.0.
- Bộ dữ liệu UKMDDoSDN: theo giấy phép của tác giả bộ dữ liệu (Mendeley Data); không phân phối lại trong kho này.

## 9. Trích dẫn

Nếu dùng mã hoặc vết NS-3 này, vui lòng trích dẫn:

```
Vương Xuân Chí. NS-3 Packet-Level Trace Dataset of Network Congestion at a Bottleneck Link.
Zenodo (2026). https://doi.org/10.5281/zenodo.23831638
```

và luận án: Vương Xuân Chí, *Cơ chế thông minh điều khiển tắc nghẽn tại bộ định tuyến: FRCNC và DN-dCoD*, Luận án tiến sĩ, Trường Đại học Nguyễn Tất Thành (2026).

## 10. Liên hệ

Vương Xuân Chí (vuongxuanchi). Mở Issue trong kho này nếu có câu hỏi về việc tái lập.

