# sga-lab

Mô phỏng chính xác ở quy mô nhỏ của bài báo **"Symplectic Group-Algebra
Quantum LDPC Codes Beyond the CSS Barrier"** (Yu và cộng sự,
arXiv:2612.29199, nộp 17/12/2026): https://arxiv.org/abs/2612.29199

## Bài toán

Mã qLDPC kiểu CSS tách check thành thuần `X` và thuần `Z`, không bao giờ
dùng `Y`. Bài báo định nghĩa trọng lượng syndrome một qubit tối thiểu
`sigma(H) = min |s(P_q)|` và chứng minh (Theorem 1): qubit chỉ chạm tối đa
hai loại Pauli thì bậc `w_q >= 2 sigma`, còn check cân bằng `X/Y/Z` chỉ cần
`w_q >= ceil(3 sigma/2)` — tiết kiệm tới 25% check ở cùng `sigma`, mở vùng
design-rate `R_design in (1 - 2 sigma/w, 1 - ceil(3 sigma/2)/w]` mà CSS
không vào được. Để vào vùng đó, họ lift ma trận cơ sở nhỏ trên đại số nhóm
`F2[G]` thành ma trận check Pauli hỗn hợp giao hoán (mã SGA): giao hoán
tương đương một đẳng thức đại số duy nhất `H_X H_Z^* + H_Z H_X^* = 0`
(Proposition 1). Lift abelian hình dạng cố định bị chặn `d = O(1)`, lift
non-abelian đạt `k, d = Theta(n)` ngay trong vùng CSS không vào được
(Theorem 2). Mã hữu hạn của họ rút block length tới 58% so baseline CSS
(ví dụ weight-6 `[[72,12,8]]`, weight-12 `[[294,148,12]]`, design rate tới
2/3), khoảng cách được chứng nhận chính xác bằng solver binary-symplectic
PauliVise, tính non-CSS thật được chứng nhận bằng test projector affine
(Proposition A.2) và lạm phát trọng lượng khi symplectic halving
(Proposition A.1).

## Mô phỏng ở đây làm gì

Thư viện chuẩn thuần, số học GF(2) mặt nạ bit chính xác:

- **Oracle khoảng cách chính xác**: liệt kê toán tử Pauli theo trọng lượng
  tăng dần, kiểm tra syndrome bằng 0 và không thuộc không gian hàng
  stabilizer — cùng nhiệm vụ logic với PauliVise, làm bằng brute-force ở
  `n <= 36`.
- **Lift SGA tổng quát**: nhóm hữu hạn bất kỳ qua bảng nhân (`Z_m`,
  `(Z_2)^r`, `S_3`, dihedral `D_m`, quaternion `Q_8`, tích trực tiếp), đại
  số nhóm `F2[G]`, antipode, biểu diễn chính quy phải, tiêu chuẩn giao
  hoán Proposition 1, số hạng tự giao hoán `D = a b^* + b a^*`.
- **Tái lập hai ví dụ của bài báo**: `[[12,4,3]]` trên `Z_4` (Eq. 9) và
  `[[18,6,4]]` trên `S_3` (Eq. 10), kèm phổ logical theo trọng lượng.
- **Kiểm chứng Table 1**: tính lại `k d^2/n`, dấu dagger (vượt trần CSS)
  và trần Theorem 1 cho cả 16 mã công bố.
- **Test non-LC-CSS**: relaxation affine Proposition A.2 (hệ tuyến tính
  GF(2) theo biến `(a_q, b_q, c_q)`) và bản chính xác liệt kê khung cục bộ
  khi bỏ qua điều kiện `b_q c_q = 0` không đủ.
- **Tìm kiếm ngẫu nhiên** base matrix 2x3 cho SGA và CSS group-algebra
  cùng hình dạng, seed cố định; giải mã ML chính xác dưới nhiễu
  depolarizing (liệt kê lỗi theo trọng lượng, khoảng chặn đuôi xác suất).

Không mô phỏng: mạch trích syndrome bare-ancilla, hook error, decoder
PauliSieve và số liệu logical error ở mức mạch của bài báo.

## Phát hiện chính (benchmark 15 bảng, ~26 giây)

- **Hai ví dụ tái lập đúng tuyệt đối**: `[[12,4,3]]` weight 5, đúng 8/12
  qubit có counts `(1X,1Y,2Z)` như bài báo, 32 logical trọng lượng 3;
  `[[18,6,4]]` weight 6, `w_q = 4`, `sigma = 2`, 141 logical trọng lượng
  4, không logical nào nhẹ hơn. Cả hai bị relaxation affine chứng nhận
  non-LC-CSS, và halving inflation đều đúng `+1` (mean weight CSS cha ít
  nhất 6 và 7 so 5 và 6).
- **Table 1 khớp 16/16**: `k d^2/n` tính lại trùng số công bố, dấu dagger
  đúng định nghĩa vượt trần CSS, và nhiều mã bão hòa đúng trần non-CSS
  (`[[84,22,10]]`, `[[360,91,18]]`, `[[294,148,12]]`, `[[414,277,8]]`...
  có `R_design` bằng đúng `1 - ceil(3 sigma/2)/w`).
- **Rào cản giao hoán cắn rất mạnh**: base matrix 2x3 ngẫu nhiên chỉ giao
  hoán 0-3,7% tùy nhóm, tỉ lệ tụt theo `|G|`; trên `Z_m` với `m >= 6`
  tìm kiếm ngẫu nhiên gần như không ra mã nào — đúng lý do bài báo cần
  tìm kiếm dẫn hướng đối xứng thay vì lấy mẫu mù.
- **Nhưng khi ra mã thì SGA thắng CSS cùng hình dạng rõ rệt**: tìm kiếm
  ngẫu nhiên (12.000 mẫu/nhóm, seed cố định) tìm được mã `d >= 3` rate
  1/3 trên `Z_4, Z_5, S_3, D_4, Q_8` — gồm tự tìm lại `[[18,6,4]]`
  (weight 7 so weight 6 của bài báo), `[[24,8,4]]` trên `D_4` và
  `[[24,9,3]]` trên `Q_8` vượt design rate nhờ rank thiếu — trong khi
  CSS group-algebra cùng hình dạng (Jx=Jz=1, L=3) không tìm được **mã
  `d >= 3` nào** trên cả 7 nhóm. Mọi mã SGA tìm được đều được chứng nhận
  non-LC-CSS.
- **Giàu involution = ít ràng buộc**: tỉ lệ cặp đơn thức có `D = 0` là
  100% trên `(Z_2)^3`, 75% `D_4`, 67% `S_3`, nhưng chỉ 25% `Q_8` và 14%
  `Z_7` — cơ chế đếm ở Appendix A.3 đo được trực tiếp. Nghịch lý nhỏ:
  `(Z_2)^3` dễ giao hoán nhất nhưng tìm kiếm không ra mã `d >= 3` nào,
  vì mọi phần tử đều cấp 2 làm lift thoái hóa.
- **Relaxation affine có dương tính giả**: `[[5,1,3]]` làm relaxation
  Proposition A.2 nhất quán (ngoại lệ trace-1 bài báo có nhắc) nhưng test
  chính xác liệt kê khung cục bộ chứng nhận nó không phải LC-CSS. Ngược
  lại Steane với generator trộn `Y` vẫn nhất quán cả hai test — counts
  ba Pauli ở mức danh sách check không có nghĩa mã là non-CSS thật.
- **Trần actual-rate Proposition A.4 sắc**: `[[5,1,3]]` chạm đúng đẳng
  thức `(w+1) r = 4n - b` và rate `1/5 = 1 - 4/(w+1)`; Example 1 cũng
  nằm đúng trên trần two-axis `1/3` ở `w = 5` nhờ `b = 8` qubit ba trục.
- **Rate không miễn phí ở mức giải mã**: dưới depolarizing, ML chính xác
  cho logical error mỗi logical qubit của `[[12,4,3]]` cao hơn Steane
  `[[7,1,3]]` và `[[5,1,3]]` ở mọi `p` đo (ví dụ `p = 0,01`:
  `1,08e-3` so `1,58e-3` cho cả khối Steane 1 logical và `9,78e-4` của
  mã 5 qubit) — lợi thế của SGA nằm ở overhead tại cùng `sigma`/weight,
  không phải ở khoảng cách trần.
- **Chứng nhận khoảng cách là chỗ đắt**: liệt kê Pauli trọng lượng
  `<= d` tốn 271 nghìn ứng viên ở `[[18,6,4]]` nhưng `8,8e19` ở
  `[[72,12,8]]` và `8,8e21` ở `[[124,32,12]]` — khoảng trống mà
  PauliVise (branch-and-bound + đối xứng) phải lấp.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 benchmarks/bench_sga.py            # 15 bang, ~26 giay
```

## Cấu trúc

- `sga_lab/core.py` — GF(2), Pauli/check matrix, oracle khoảng cách, nhóm
  và đại số nhóm, lift SGA/CSS, hai ví dụ của bài báo, test
  Proposition A.1/A.2/A.4, tìm kiếm ngẫu nhiên, giải mã ML.
- `tests/test_core.py` — 23 test: tham số hai ví dụ, Theorem 1,
  Proposition 1 trên 4 nhóm, `D` triệt tiêu trên involution, mã đã biết
  (Steane, 5 qubit), giải mã ML.
- `benchmarks/bench_sga.py` — 15 bảng: bậc tối thiểu theo sigma, trần
  design-rate, kiểm chứng Table 1, tái lập hai ví dụ, tiêu chuẩn giao
  hoán, tỉ lệ `D = 0`, tìm kiếm SGA so CSS, lift abelian/non-abelian hình
  dạng cố định, test LC-CSS, halving inflation, trần actual-rate, giải mã
  ML, chi phí chứng nhận khoảng cách.

## English summary

Exact small-scale simulation of Yu et al., "Symplectic Group-Algebra
Quantum LDPC Codes Beyond the CSS Barrier" (arXiv:2612.29199). Pure
standard-library GF(2) bitmask arithmetic: brute-force exact distance
oracle (Pauli enumeration by weight), general finite-group SGA/CSS lifts,
reproduction of both paper examples ([[12,4,3]] over Z_4 and [[18,6,4]]
over S_3, including the 8/12 incidence counts and logical weight spectra),
an audit of all 16 Table 1 codes against Theorem 1 ceilings (16/16 match,
several saturating the non-CSS ceiling exactly), Proposition A.1/A.2/A.4
tests (including the [[5,1,3]] trace-1 false-consistent case for the
affine relaxation), and seeded random search showing SGA lifts find
rate-1/3 d>=3 codes on five groups -- independently rediscovering
[[18,6,4]] -- while matched-shape CSS group-algebra search finds none.
23 tests, 15 benchmark tables (~26 s).
