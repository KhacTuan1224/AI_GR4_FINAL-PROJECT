# Phân luồng giao thông bằng A* và Elephant Herding Optimization

> Đồ án cuối kỳ học phần Trí tuệ Nhân tạo — Trường Công nghệ và Thiết kế, UEH.
>
> Repo: [KhacTuan1224/AI_GR4_FINAL-PROJECT](https://github.com/KhacTuan1224/AI_GR4_FINAL-PROJECT)
> Bảng phân công nhóm: [Google Sheets](https://docs.google.com/spreadsheets/d/1O8XQoBpgW4ngoUJ53p5x8KPiBlLfUjBYkNQUgETu9p0/edit?usp=sharing)

## Giới thiệu

Dự án mô phỏng bài toán **phân luồng giao thông nhiều cặp điểm đi–điểm đến (OD)** trên mạng có hướng. Chương trình cài đặt A* để tìm đường và phân bổ nhu cầu tăng dần theo từng gói; Elephant Herding Optimization (EHO) tìm cách chia luồng trên các đường ứng viên. Hai cách tiếp cận được đánh giá bằng cùng mô hình chi phí và hiển thị trong ứng dụng desktop.

> **Phạm vi mô hình:** đây là bài toán traffic assignment với chi phí cạnh phụ thuộc lưu lượng theo hàm BPR. A* trong dự án là phương pháp phân luồng tăng dần; EHO tối ưu trên tập đường ứng viên hữu hạn. Các kết quả là nghiệm gần đúng trong cấu hình đã chọn, không phải lời giải chính xác cho mọi biến thể của bài toán max-flow/min-cost-flow.

## Tính năng

- Chọn mạng có sẵn hoặc sinh mạng lưới / mạng ngẫu nhiên với seed để tái lập dữ liệu.
- Chạy sáu kịch bản K1–K6: nhu cầu thấp, nhu cầu cao, nhiều OD, đóng cạnh do sự cố, giờ cao điểm và giới hạn sức chứa cứng.
- Chọn heuristic A*: `h = 0` (Dijkstra), Euclid, Manhattan hoặc ALT; chỉnh trọng số `w`, số gói `N`, và loại chi phí SO/UE.
- Chạy các biến thể EHO V0–V4, chỉnh tham số quần thể và ngân sách đánh giá, xem đường hội tụ và bản đồ luồng.
- So sánh A* với EHO trên cùng mạng và kịch bản; xuất bảng kết quả ra CSV, JSON hoặc PNG.
- Chạy các thí nghiệm E1–E7 trong notebook và lưu kết quả CSV trong `experiments/results/`.

## Cài đặt và chạy

Yêu cầu **Python 3.10 trở lên**. Tại thư mục gốc dự án, tạo môi trường ảo và cài các thư viện:

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Khởi chạy giao diện:

```bash
python demo.py
```

Ứng dụng mở ở tab **Dữ liệu** với mạng Sioux Falls và kịch bản K3 làm cấu hình ban đầu. Chọn **Áp dụng**, sau đó chuyển sang tab A*, EHO hoặc So sánh để chạy thuật toán. Các lần chạy giữ cùng mạng và nhu cầu cho đến khi bạn áp dụng cấu hình dữ liệu khác.

## Sử dụng giao diện

### Dữ liệu

- Chọn mạng trong `data/networks/` hoặc sinh lưới ô vuông / đồ thị ngẫu nhiên.
- Đặt seed, số cặp OD và kịch bản. Với mạng Sioux Falls, có thể chỉ lấy `top-k` cặp OD có nhu cầu lớn nhất để rút gọn thí nghiệm.
- Xem danh sách nhu cầu OD, bản đồ mạng và (sau khi chạy thuật toán) luồng tô màu theo tỷ lệ `x/c`.
- Lưu mạng tự tạo theo định dạng tệp mà dự án hỗ trợ.

### A*

- Chọn heuristic, trọng số `w`, số gói `N` và loại chi phí.
- Chạy phân luồng, so sánh bốn heuristic hoặc phát hoạt hình thứ tự mở rộng nút trong một lần tìm đường.
- Bảng kết quả ghi TSTT, nhu cầu chưa phục vụ, tải cực đại `x/c`, số lần gọi A*, số nút mở rộng và thời gian chạy.

### EHO

- Chọn biến thể V0–V4 và chỉnh `α`, `β`, số clan, số voi mỗi clan, số voi tách, `nKEL`, số đường Yen `K`, ngân sách đánh giá và seed.
- Xem fitness tốt nhất / trung bình theo số lần đánh giá cùng bản đồ luồng của nghiệm cuối.
- V4 có thể đưa nghiệm A* vào quần thể ban đầu. Vì vậy, khi báo cáo kết quả, cần ghi rõ EHO có dùng warm-start từ A* hay không.

### So sánh

Chạy A* và EHO trên cùng bộ dữ liệu. Bảng hiển thị TSTT, mục tiêu có phạt, unmet, vi phạm giới hạn cứng, `max x/c`, thời gian và khối lượng tính toán. Có thể xuất bảng và biểu đồ sau khi chạy.

## Mô hình và cách tính

Với mỗi cạnh `e`, thời gian đi được tính theo hàm BPR:

```text
t_e(x_e) = t0_e * (1 + alpha_e * (x_e / c_e) ** beta_e)
```

Trong đó `x_e` là lưu lượng, `t0_e` là thời gian tự do và `c_e` là tham số sức chứa trong hàm BPR. Tổng thời gian đi của hệ thống (TSTT):

```text
TSTT = sum_e x_e * t_e(x_e)
```

- **A* phân luồng tăng dần:** chia nhu cầu từng cặp OD thành `N` gói; lần lượt tìm đường ngắn nhất theo chi phí cạnh hiện tại rồi cập nhật lưu lượng. SO dùng chi phí biên `t(x) + x * t'(x)`; UE dùng thời gian đi `t(x)`. Đây là thủ tục tham lam theo gói, nên nghiệm có thể phụ thuộc `N` và thứ tự phân bổ. Chế độ UE ở đây không phải thuật toán hội tụ Wardrop như Frank–Wolfe hoặc MSA.
- **EHO:** mỗi cá thể mã hóa tỷ lệ luồng trên các đường ứng viên của từng cặp OD. Các tỷ lệ được chuẩn hóa để tổng luồng trên mỗi OD bằng nhu cầu. Tập ứng viên gồm tối đa `K` đường Yen và có thể bổ sung các đường A* đã sử dụng.
- **Hàm mục tiêu EHO:** TSTT cộng hình phạt cho nhu cầu không phục vụ và lượng luồng vượt giới hạn cứng. Hệ số phạt mặc định trong mã là 1000 cho mỗi thành phần.
- **Giới hạn cứng:** `c_e` trong BPR tự nó không cấm luồng vượt `c_e`. Giới hạn cứng dùng `limit_e`; kịch bản K6 đặt `limit_e = tỷ_lệ * c_e`. Vì vậy `max x/c > 1` vẫn có thể đi cùng mức vi phạm bằng 0 khi mạng không bật giới hạn cứng.

### Các kịch bản

| Mã | Ý nghĩa |
|---|---|
| K1 | Một cặp OD chính, nhu cầu thấp (mặc định bằng 0,1 lần nhu cầu gốc). |
| K2 | Một cặp OD chính, nhu cầu cao (mặc định bằng 3 lần nhu cầu gốc). |
| K3 | Nhiều cặp OD; có thể giới hạn vào `top-k` OD lớn nhất. |
| K4 | Sự cố đóng một số cạnh, ưu tiên giữ đường đi cho các cặp OD. |
| K5 | Nhu cầu tăng theo hệ số tải (mặc định 1,5). |
| K6 | Bật sức chứa cứng `limit = tỷ_lệ * c`. |

### Các biến thể EHO

| Biến thể | Thay đổi so với EHO chuẩn |
|---|---|
| V0 | EHO chuẩn theo phần cài đặt tham chiếu, không elitism. |
| V1 | Thêm elitism `nKEL`. |
| V2 | Cho điểm đối xứng (opposition) cạnh tranh với cá thể tách đàn. |
| V3 | Cập nhật matriarch theo hướng nghiệm tốt nhất của clan. |
| V4 | Khởi tạo một cá thể từ phân luồng A*, khi nghiệm đó nằm trong tập đường ứng viên. |

## Dữ liệu

Các mạng mẫu đã nằm trong repo, gồm Braess, Sioux Falls, các lưới và đồ thị ngẫu nhiên. Dữ liệu thô TNTP của Sioux Falls nằm trong `data/raw/siouxfalls/`; các tệp đã chuyển sang định dạng của chương trình nằm trong `data/networks/`.

Một mạng ở định dạng nội bộ là một thư mục gồm:

```text
nodes.txt   # id x y
edges.txt   # u v t0 capacity alpha beta limit
demand.txt  # ma trận nhu cầu OD; hàng là điểm đi, cột là điểm đến
```

Các dòng bắt đầu bằng `#` được xem là chú thích. Mạng là đồ thị có hướng; `limit` có thể là `inf` nếu cạnh không có sức chứa cứng. Bộ đọc dữ liệu cũng hỗ trợ các tệp TNTP mạng và trips.

## Chạy A* từ dòng lệnh

Ví dụ phân luồng trên 30 cặp OD lớn nhất của Sioux Falls bằng heuristic ALT:

```bash
python -m algorithms.astar.run --network siouxfalls --scenario K3 --top-k 30 --heuristic alt --packets 20 --cost SO
```

So sánh bốn heuristic trên một cấu hình:

```bash
python -m algorithms.astar.run --network grid_10x10 --scenario K3 --compare
```

Với một lần chạy A* thông thường, kết quả mặc định được ghi vào `experiments/results/astar/`. Tùy chọn `--compare` in bảng so sánh ra console. Dùng `--help` để xem các tham số khác hoặc `--out <đường-dẫn>` để chọn tệp đầu ra cho một lần chạy.

## Thí nghiệm và kiểm thử

Các notebook ghi lại thiết kế thí nghiệm, kết quả và biểu đồ:

| Notebook | Nội dung |
|---|---|
| `experiments/astar_E1_E3.ipynb` | E1–E3: heuristic, Weighted A*, số gói và SO/UE. |
| `experiments/eho_E4_E5.ipynb` | E4–E5: độ nhạy tham số và so sánh các biến thể EHO. |
| `experiments/compare_E6.ipynb` | E6: so sánh A* và EHO trên các mạng/kịch bản. |
| `experiments/compare_E7.ipynb` | E7: thời gian chạy theo kích thước mạng. |

Mở notebook bằng Jupyter Lab hoặc Jupyter Notebook, rồi chạy các cell theo thứ tự. Các module `.py` tương ứng chứa hàm thí nghiệm và ghi bảng CSV vào `experiments/results/`.

Chạy bộ kiểm thử hiện có từ thư mục gốc:

```bash
python -m unittest discover -s tests
```

## Cấu trúc thư mục

```text
algorithms/astar/   A* và phân luồng tăng dần
algorithms/eho/     EHO, mã hóa luồng, cấu hình và biến thể
data/               Bộ đọc, bộ sinh mạng, mạng mẫu và kịch bản
domain/             Mô hình mạng, hàm BPR, chỉ số và ghi kết quả
experiments/        Notebook, mã thí nghiệm và kết quả CSV
gui/                Ứng dụng desktop PySide6 và biểu đồ
paths/              Thuật toán Yen sinh đường ứng viên
tests/              Kiểm thử đơn vị
demo.py             Điểm khởi chạy giao diện
```

## Thư viện chính

Các phụ thuộc được khai báo trong [`requirements.txt`](requirements.txt): NumPy, Matplotlib, pandas, PySide6 và Jupyter.
