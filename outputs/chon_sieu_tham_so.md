# Nhật ký chọn siêu tham số

Chọn trên seed phát triển 100, 101, 102 (IR = 100, 25 epoch). Đánh giá trên 10.000 ảnh **train chưa dùng**,
không đụng tới tập test. Kết quả chính thức dùng seed 0-4, là các cách chia khác.
Số trong bảng là chênh lệch điểm phần trăm so với SimCLR cùng seed: cả 10 lớp / lớp đuôi.

| Cấu hình | Seed | Nhãn cân bằng | Nhãn đuôi dài | kNN |
|---|---|---|---|---|
| Chỉ trong lô, γ=0,5, lọc ρ | 100 | -0,5 / -1,3 | 0,0 / +1,1 | -0,4 / +0,2 |
| Chỉ trong lô, γ=0,5, lọc ρ | 101 | 0,0 / -0,8 | +0,8 / +3,2 | -0,3 / +0,4 |
| + bộ nhớ, γ=0,5, lọc ρ | 100 | -0,4 / +1,2 | -1,0 / -0,9 | +0,4 / +1,3 |
| + bộ nhớ, γ=0,5, lọc ρ | 101 | 0,0 / -0,8 | +0,6 / +3,1 | +0,1 / -0,2 |
| + bộ nhớ, γ=1, lọc ρ | 100 | -0,1 / +2,0 | -0,7 / -0,2 | +0,1 / -0,9 |
| + bộ nhớ, γ=1, lọc ρ | 101 | 0,0 / -0,9 | +0,7 / +1,2 | -0,2 / -0,2 |
| + bộ nhớ, γ=0,5, không lọc | 100 | -0,4 / -0,1 | +0,2 / +2,8 | +0,8 / +1,0 |
| + bộ nhớ, γ=0,5, không lọc | 101 | -0,2 / -1,3 | +0,7 / +3,2 | +1,0 / +1,1 |
| + bộ nhớ, γ=1, không lọc | 100 | +0,1 / +0,9 | +0,4 / +3,2 | +1,2 / +1,5 |
| + bộ nhớ, γ=1, không lọc, β=0 | 100 | -0,1 / +0,6 | -0,3 / +0,4 | +0,5 / +0,1 |
| + bộ nhớ, γ=1, không lọc, β=0 | 101 | 0,0 / -1,1 | +0,8 / +1,7 | +0,4 / +0,9 |
| + bộ nhớ, γ=1, lọc mạnh, β=0 | 100 | +0,2 / +0,7 | -1,1 / -3,5 | +1,0 / +3,3 |
| + bộ nhớ, γ=2, lọc mạnh, β=0,5 | 100 | -1,0 / -1,5 | -2,1 / -5,8 | +0,6 / +3,8 |
| + bộ nhớ, γ=1, lọc mạnh (3ρ·ρ/ρtb) | 100 | -0,3 / +1,9 | -0,8 / -1,5 | +1,9 / +3,8 |
| + bộ nhớ, γ=1, lọc mạnh (3ρ·ρ/ρtb) | 101 | +0,2 / 0,0 | +0,3 / +1,9 | -0,7 / -1,4 |
| + bộ nhớ, γ=1, lọc mạnh (3ρ·ρ/ρtb) | 102 | -0,6 / -0,4 | -1,8 / -4,3 | +0,1 / +0,3 |
| **+ bộ nhớ, γ=1, lọc vừa (1,5ρ·ρ/ρtb)** | 100 | 0,0 / +1,7 | -0,4 / -1,8 | +0,9 / +1,9 |
| **+ bộ nhớ, γ=1, lọc vừa (1,5ρ·ρ/ρtb)** | 101 | +0,2 / +0,6 | +1,0 / +2,5 | +0,4 / +1,1 |
| **+ bộ nhớ, γ=1, lọc vừa (1,5ρ·ρ/ρtb)** | 102 | +0,2 / +1,6 | 0,0 / +0,2 | +0,1 / 0,0 |

Chọn cấu hình in đậm vì chênh lệch không âm ở "nhãn cân bằng" và "kNN" trên cả ba seed.

Giới hạn cần nhớ: phần lớn biến thể khác chỉ chạy 1-2 seed, và chênh lệch giữa các cấu hình cùng cỡ với
dao động giữa các seed. Biến thể "không lọc" cũng cho kết quả tốt, nên vai trò của bộ lọc được kiểm tra lại
ở phần bỏ bớt thành phần với 5 seed chính thức.
