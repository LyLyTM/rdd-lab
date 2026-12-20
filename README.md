# rdd-lab — Học xếp hạng cho relaxed decision diagram bằng cách tối ưu trực tiếp cận

Mô phỏng chính xác bài báo **Ben Mhamed, Ajaoud, Kamal-Idrissi &
El Fallah-Seghrouchni, "Learning to compile relaxed decision
diagrams by optimizing the bound"** (arXiv:2612.28741, nộp
17/12/2026; đã đọc abstract + toàn văn HTML Mục 1–7 và Phụ lục
B/C/D/F).

Bài báo nghiên cứu TSP với drone (TSP-D). Lab này **đơn giản hoá có
chủ đích sang TSP thường** để mọi đại lượng bài báo chỉ ước lượng
được ở quy mô lớn — optimum, cost-to-go chính xác của từng trạng
thái, backward value của từng nút nới lỏng — đều tính chính xác
tuyệt đối ở đây (Held–Karp, khoảng cách nguyên). Cơ chế được giữ
nguyên văn:

- Trạng thái `(served, last)`, phân lớp theo `|served|`; chỉ gộp
  trong cùng bucket (cùng `last`, tương tự bucket `(i_c, i_t)` của
  bài báo); gộp = giao các served set (giá trị dễ dãi nhất), nên
  đường ngắn nhất của diagram luôn là cận dưới hợp lệ với **mọi**
  quy tắc xếp hạng (Proposition 1 của bài báo — kiểm chứng với
  theta ngẫu nhiên và bảng hằng ±10⁶).
- Phân bổ độ rộng đúng Algorithm 1: mỗi bucket không rỗng được
  reserve một node, quét ứng viên theo score tăng dần, thành viên
  cuối chưa giữ của bucket tốn 0, phần dư mỗi bucket sụp vào node
  reserve của nó, cỡ lớp đúng `max(W, #bucket)` — kể cả ví dụ
  `{4,6,9}`/`{5,7,8}`, `W=4` ở Mục 3.1 (có test).
- Score `f + h`, `h` là bảng theo `(lớp, bucket)` — hằng trong
  bucket nên chỉ tác động qua phân bổ độ rộng thừa giữa các
  bucket; `h_0` là cost-to-go thô từ backward pass width-one bỏ
  qua served set (walk cho phép lặp — yếu hơn hẳn bản có nhân tử
  Lagrange của bài báo, và hệ quả đo được ở dưới).
- Imitation: target exact/relaxed (diagram rộng 2W/8W) gộp
  min/mean theo bucket, fit ridge trên 18 đặc trưng bucket;
  policy học trực tiếp: `h_theta = h_0 + L·theta·phi` huấn luyện
  bằng (1+1)-ES trên gap của diagram biên dịch, không target,
  không instance đã giải.

Cấu hình chính: n=12 khách, W=32, train 8 instance uniform
(seed 100–107), test 20 instance rời (seed 1000–1019), gap điểm
`(OPT−LB)/OPT·100` so optimum chính xác. Benchmark 15 bảng
~195 giây; 27 test ~10 giây; thư viện chuẩn thuần.

## Phát hiện chính

- **Cơ chế thiên lệch tái lập tuyệt đối.** Bias
  `min_{x∈X(u)} h*(x) − b(u) ≥ 0` (phương trình (3)) đúng trên
  2.385/2.385 nút của diagram rộng; nút singleton (exact) bias
  trung bình 54,3 gần bằng nút gộp 55,6 — bias do phần nới lỏng
  *bên dưới* nút quyết định, không phải do chính nút đó bị gộp;
  tương quan cỡ nhóm–bias **−0,40** (đúng Phụ lục S của bài báo:
  ở độ sâu cố định bias tương quan âm với cỡ nhóm). Bảng relaxed
  thấp hơn exact-min 73 đơn vị ở lớp 2, còn 0,9 ở lớp 10; độ
  phân tán mean−min trong bucket lên tới 91 ở lớp 8.
- **Per-state oracle thảm hoạ, đúng Mục 4.4.** Xếp hạng bằng
  `f + h*` chính xác từng trạng thái cho gap **44,2** so root
  distance 22,6 và bảng bucket relaxed 21,6 — thông tin chi tiết
  nhất lại phá phân bổ độ rộng nhất, vì score per-state sắp xếp
  lại *trong* bucket và dồn node vào vài bucket thắng. Ngược lại
  lookup containing-node từ diagram rộng trùng đúng bảng bucket
  (21,60) ở quy mô này. Thêm đặc trưng per-state vào policy học
  trực tiếp cũng không giúp (test 22,73 so 22,42 tuyến tính).
- **Huấn luyện trực tiếp trên cận thắng imitation relaxed, nhưng
  biên độ nhỏ hơn bài báo nhiều.** Learned (3 seed ES 120 bước,
  khởi tạo ridge) test 22,46 so ridge relaxed-2W-min 23,32
  (thắng 13/20 instance), transfer n=14: 32,60 so 33,51; thắng
  ridge ở mọi cỡ n≥10 và gain tăng theo n (+0,53/+0,69/+0,91 tại
  n=10/12/14) dù tỉ lệ độ rộng thừa giảm. Nhưng exact-min
  imitation vẫn nhỉnh hơn ở n=12 (22,21) — ngược kết luận
  "exact target không cứu được imitation" của bài báo ở quy mô
  này; min thắng mean khi dùng làm bảng trực tiếp (exact 23,4 so
  28,0) nhưng với target relaxed, fit policy trên mean lại thắng
  min (22,34 so 23,32) — thứ tự đảo giữa hai cách dùng. Thêm dữ liệu imitation
  4→64 instance không cải thiện (23,98→23,74, không đơn điệu):
  thiên lệch không rửa trôi, đúng cơ chế bài báo.
- **`f + h` nguyên vẹn là quá tay ở TSP thường.** Quét
  `f + beta·h`: beta tối ưu chỉ ~0,25 cho h₀ (21,90), ~0,5 cho
  exact-min (21,87) và relaxed-min (20,98); beta=1 cho 25,50/
  23,37/21,60. Round 0 (`f+h₀`) *tệ hơn* root distance (25,50 so
  22,57) vì h₀ walk-lặp quá thô so bản Lagrange của bài báo
  (ở đó round 0 thắng root 5,65 điểm); hệ số theta trên đặc trưng
  h₀/L mà ridge/learned học được đều âm (−0,61 → −0,61…−0,76) —
  policy học cách *trừ* bớt h₀. Nhiễu nhân 10%/30%/100% lên h₀:
  26,28/29,97/38,45; xáo trộn h₀ giữa bucket 34,55; trung bình
  hoá h₀ theo `last` trùng hệt root distance (bảng hằng theo lớp
  không đổi thứ tự — kiểm chứng đẳng thức).
- **Ở sàn bucket, xếp hạng vô nghĩa; độ rộng mua được nhiều hơn
  xếp hạng ở TSP thường.** W=12 = số bucket: mọi quy tắc trùng
  gap 50,44. Root distance nội suy tại cùng số arc với learned
  (kể cả arc tiền tính h₀) đạt 19,38 so learned 22,42 — ngược
  bài báo, nơi root ở 5× arc vẫn thua; self-guided f+h 5 vòng
  đạt 19,47 tại 4,4× arc. Thứ hạng chỉ đáng giá khi arc bị
  tính giá thật và h₀ đủ mạnh.
- **Độ hạt bucket quyết định hơn cả policy.** Bucket global (một
  bucket duy nhất, gộp xuyên `last`) gap **16,89** — tốt hơn mọi
  policy trên bucket=last; bucket `(last, parity)` 26,74;
  `(last, first-served)` 42,78. Tổn thất khi chỉ một lớp bị cap
  W=32 đỉnh ở lớp giữa (19,3 ở lớp 6/12, 0 ở hai đầu). Bound
  không đơn điệu theo độ rộng: 2/160 cặp kề vi phạm (đúng cảnh
  báo phân hoạch không lồng nhau của bài báo).
- **Transfer chọn lọc.** Policy đóng băng thắng ridge trên
  uniform n=10/14 và centre (34,69 so 35,82) nhưng thua trên
  clustered (25,68 so 24,92), grid, asymmetric; circle gap 0
  mọi quy tắc (relaxation đã chặt). Train instance seed 100–107
  dễ bất thường (root gap train 15,0 so test 22,6) — ghi rõ để
  không đọc chênh train/test thành overfit thuần tuý.

## Giới hạn

TSP thường thay TSP-D; h₀ không có nhân tử Lagrange và không có
ng-route memory; đặc trưng 18 thay 22; quy mô n≤14, W≤96 thay
15–40 khách W=1024; gap so optimum chính xác thay upper bound
ensemble. Số liệu của bài báo (thắng ridge 4,4–5,8 điểm, root
11,8–15,7) không tái lập ở quy mô/đơn giản hoá này và lab không
khẳng định chúng sai — các cơ chế định tính (bias phương trình
(3), per-state oracle, thiên lệch không rửa theo dữ liệu, shuffle
control 26,81 tệ hơn root) thì tái lập.

## Chạy

```bash
python3 -m unittest discover -s tests      # 27 test, ~10 giây
python3 benchmarks/bench_rdd.py            # 15 bảng, ~195 giây
```

LyLyTM cộng tác cùng leader @MinhTriTM.

## English summary

Exact small-scale simulation of Ben Mhamed et al., "Learning to
compile relaxed decision diagrams by optimizing the bound"
(arXiv:2612.28741), simplified from TSP-with-drone to plain TSP so
the optimum, exact cost-to-go and relaxed backward values are all
computable exactly (Held-Karp, integer distances, pure stdlib).
Faithful mechanism: bucket-restricted merging (intersection of
served sets), the paper's Algorithm 1 width allocation, f+h bucket
tables, ridge imitation of exact/relaxed min/mean targets, and a
linear policy trained directly on the compiled bound by a (1+1)
evolution strategy. Headlines (n=12, W=32): the relaxation bias of
eq. (3) holds on all 2,385 nodes, singleton nodes are as biased as
merged ones, and bias correlates −0.40 with group size, as the
paper's appendix reports; per-state exact f+h* ranking is
disastrous (gap 44.2 vs root 22.6); direct bound training beats
relaxed-target imitation (22.46 vs 23.32, transfer n=14 32.60 vs
33.51) but by far less than in the paper, and exact-min imitation
still edges it at n=12; f+h at full weight is too much here
(optimal beta ≈ 0.25–0.5, round 0 loses to root distance because
the coarse h0 lacks the paper's Lagrangian multipliers); at the
bucket floor ranking is meaningless (all rules 50.44); merge
granularity matters more than the policy (global bucket 16.89);
width monotonicity fails on 2/160 adjacent pairs.

## 中文摘要

对 Ben Mhamed 等人《Learning to compile relaxed decision diagrams
by optimizing the bound》(arXiv:2612.28741)的精确小规模模拟:
将带无人机的 TSP 简化为普通 TSP,使最优值、精确 cost-to-go 与
松弛后向值都可精确计算(Held–Karp、整数距离、纯标准库)。
机制忠实保留:桶内合并(served 集取交)、论文 Algorithm 1 的
宽度分配、f+h 桶表、exact/relaxed min/mean 目标的 ridge 模仿、
以及用 (1+1) 进化策略直接对编译下界训练的线性策略。主要发现
(n=12, W=32):式 (3) 的松弛偏差在全部 2,385 个节点上成立,
单点节点与合并节点偏差相近,偏差与组大小相关系数 −0.40;
逐状态精确 f+h* 排序灾难性地差(gap 44.2 对 root 22.6);
直接对下界训练胜过松弛目标模仿(22.46 对 23.32),但幅度远小于
论文;f+h 全权重在此过强(最优 beta 约 0.25–0.5);合并粒度比
策略更重要(全局桶 16.89)。
