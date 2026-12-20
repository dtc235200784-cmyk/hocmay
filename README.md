# ANS-CL

Học tương phản tự giám sát kết hợp lựa chọn mẫu âm thích nghi cho dữ liệu mất cân bằng.

## Chạy web

Cần Python 3.10 trở lên. Bấm đúp `chay_web.bat`. Lần đầu máy tự cài thư viện (cần Internet, khoảng 200 MB), sau đó
trình duyệt mở <http://127.0.0.1:8000>. Những lần sau không cần Internet, chỉ có phông chữ sẽ đổi sang Segoe UI.
Nếu cổng 8000 đang bận, web tự chuyển sang cổng kế tiếp và in địa chỉ ra cửa sổ lệnh.

Trong VS Code: File → Open Folder, chọn thư mục này, mở Terminal → New Terminal rồi gõ `.\chay_web.bat`.
Nhấn Ctrl + C trong Terminal để tắt web.

Hoặc chạy bằng tay:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe server.py --open
```

Muốn hiện tên sinh viên, lớp, giảng viên, trường thì điền vào `static/thong_tin.json`. Các dòng này nằm dưới tiêu đề ở trang Tổng quan; để trống thì không hiện.

| Phần | Dùng để |
|---|---|
| Tổng quan | Quả cầu 600 ảnh xếp theo đặc trưng tự học, phân phối mất cân bằng, ý tưởng bằng hình |
| Phương pháp | Hình minh họa tương tác, công thức, quy trình huấn luyện |
| Soi mẫu âm | Chọn một ảnh, xem từng chiến lược đẩy những ảnh nào ra xa |
| Kết quả | So sánh với SimCLR và HCL, từng seed, bỏ bớt thành phần, ma trận nhầm lẫn |
| Dự đoán | Tải ảnh lên hoặc chọn ảnh test, xem dự đoán và ảnh tương tự |
| Huấn luyện | Chạy một lượt nhỏ ngay trên web, xem embedding đổi sau mỗi epoch |

## Phương pháp

Với neo i, mỗi mẫu âm j có trọng số `w_ij ∝ k_ij · h_ij · r_j`, chuẩn hóa để trung bình bằng 1:

- `k_ij` lọc âm giả: giảm trọng số phần `q_i = 1,5 · ρ_i · (ρ_i / ρ_tb)` mẫu âm giống neo nhất.
- `h_ij = exp(β · s_ij / τ)` ưu tiên mẫu âm khó.
- `r_j = ρ_j^(-γ)` tăng trọng số mẫu âm đến từ vùng thưa.

`ρ` là mật độ cục bộ, ước lượng không cần nhãn từ bộ nhớ embedding của toàn tập huấn luyện. Mẫu âm gồm các ảnh trong lô và
1.024 ảnh lấy từ bộ nhớ. 15% epoch đầu giữ `w = 1`, 15% tiếp theo tăng dần.

Toàn bộ phần này nằm trong `anscl/losses.py`.

## Thực nghiệm

- Dữ liệu: Fashion-MNIST, cắt thành phân phối đuôi dài, lớp nhiều nhất 2.000 ảnh, lớp ít nhất 20 ảnh, tổng 4.964 ảnh.
- Mạng: CNN 4 lớp tích chập, đặc trưng 128 chiều, 30 epoch, lô 256, τ = 0,2.
- 5 seed. Mỗi seed đổi cách chia dữ liệu và xoay thứ tự lớp, để mỗi lớp đều có lúc nằm ở đầu và ở đuôi.
- Siêu tham số chọn trên các seed khác và không dùng tập test, xem `outputs/chon_sieu_tham_so.md`.

Độ chính xác (%) trên 10.000 ảnh test, trung bình 5 seed: cả 10 lớp ± độ lệch chuẩn / riêng lớp đuôi.

| Phương pháp | Nhãn cân bằng | Nhãn đuôi dài | kNN | Đẩy nhầm ở epoch cuối |
|---|---|---|---|---|
| SimCLR | 79,0 ± 0,6 / 77,8 | 72,3 ± 2,5 / 44,4 | 74,3 ± 0,6 / 74,4 | 58% |
| HCL | 79,1 ± 0,4 / 77,4 | 72,9 ± 2,0 / 46,3 | 74,7 ± 0,9 / 74,7 | 56% |
| ANS-CL | 78,8 ± 0,8 / 77,3 | 72,0 ± 2,0 / 44,2 | 74,4 ± 0,7 / 73,9 | 38% |
| ANS-CL, bỏ mẫu âm từ bộ nhớ | 79,4 ± 0,5 / 78,4 | 72,5 ± 2,1 / 44,7 | 74,4 ± 0,7 / 73,6 | 38% |
| ANS-CL, bỏ lọc âm giả | 79,0 ± 0,5 / 78,0 | 72,9 ± 2,5 / 46,0 | 74,5 ± 0,6 / 74,6 | 66% |
| ANS-CL, bỏ ưu tiên mẫu khó | 79,0 ± 0,7 / 77,4 | 72,4 ± 1,9 / 45,3 | 74,5 ± 0,7 / 73,6 | 32% |
| ANS-CL, bỏ cân bằng vùng thưa | 78,9 ± 0,5 / 78,0 | 72,5 ± 2,1 / 45,2 | 74,0 ± 0,6 / 73,4 | 40% |

### Đọc kết quả

- **Chưa chứng minh được ANS-CL chính xác hơn SimCLR.** Chênh lệch theo cặp ở cả 10 lớp là -0,2 điểm với khoảng tin cậy
  95% từ -1,0 đến +0,7. HCL cũng không tách biệt rõ với SimCLR.
- **Cơ chế lọc hoạt động đúng ý.** Phần lực đẩy rơi vào ảnh cùng lớp giảm từ 58% (SimCLR) xuống 38%.
- **Giảm đẩy nhầm không tự kéo theo độ chính xác.** Trang Soi mẫu âm gợi ý một lý do: ở seed 0, đẩy nhầm giảm mạnh ở lớp
  đầu và giữa nhưng lại tăng ở vài lớp hiếm (Váy liền, Quần dài, Túi xách).
- **Bỏ riêng từng thành phần không làm kết quả đổi rõ rệt.** Bản không dùng bộ nhớ có số trung bình cao nhất ở phép đo nhãn
  cân bằng, nhưng khoảng tin cậy so với SimCLR vẫn chứa 0 (-0,1 đến +1,0).

Giới hạn: một bộ dữ liệu nhỏ 28×28, mạng nhỏ, 30 epoch, một mức mất cân bằng. Cần GPU để kiểm tra trên CIFAR-10-LT
hoặc ImageNet-LT trước khi kết luận chung.

Chạy lại từ đầu (khoảng 2 phút rưỡi mỗi lượt trên CPU 2 nhân, tự bỏ qua lượt đã xong):

```powershell
.venv\Scripts\python.exe run_experiments.py
.venv\Scripts\python.exe build_web_data.py
```

Thêm mức mất cân bằng khác bằng `run_experiments.py --ir 100 10`, trang Kết quả sẽ tự có nút chuyển.
Muốn thay toàn bộ số liệu thì xóa thư mục `outputs/runs` trước.

Kiểm thử: `.venv\Scripts\python.exe -m pytest tests`

## Cấu trúc

```
anscl/data.py        đọc dữ liệu, tạo tập đuôi dài
anscl/augment.py     tăng cường ảnh
anscl/model.py       bộ mã hóa CNN và đầu chiếu
anscl/losses.py      SimCLR, HCL, ANS-CL, bộ nhớ mật độ
anscl/trainer.py     vòng lặp huấn luyện
anscl/evaluate.py    đầu tuyến tính, kNN, phân tích âm giả
anscl/report.py      tổng hợp kết quả
run_experiments.py   chạy thực nghiệm
build_web_data.py    tạo dữ liệu cho web
server.py            máy chủ FastAPI
static/              giao diện: app.js (các trang), globe.js (quả cầu), force.js (hình lực đẩy),
                     story.js (hình minh họa), charts.js (biểu đồ), weights.js (công thức trọng số)
outputs/             kết quả từng lượt (runs/), mô hình (models/), bảng ket_qua.csv
tests/               kiểm thử
```

## Tài liệu tham khảo

- T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020.
- J. Robinson, C.-Y. Chuang, S. Sra, S. Jegelka. *Contrastive Learning with Hard Negative Samples*. ICLR 2021.
- C.-Y. Chuang, J. Robinson, Y.-C. Lin, A. Torralba, S. Jegelka. *Debiased Contrastive Learning*. NeurIPS 2020.
- H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747, 2017.
