# TV2 - Lõi EHO theo Algorithm 11 (sách Swarm Intelligence Algorithms: A Tutorial, chương 12)

| Mã  | Hạn   | Kết quả                                                                                                                                                                                   |
| --- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| B01 | 02/12 | [EHOConfig](../../../algorithms/eho/config.py) kiểm tra α, β, kích thước clan, số voi tách, số elite và seed. `n_kel` là tên trong Python của `nKEL`.                                     |
| B02 | 04/12 | [Khởi tạo quần thể](../../../algorithms/eho/population.py) theo thứ tự `(clan, voi, chiều)` với một NumPy Generator cho mỗi lượt chạy.                                                    |
| B03 | 05/12 | [Toán tử EHO](../../../algorithms/eho/operators.py): clan updating (12.1), matriarch (12.2-12.3), tách voi đực (12.4), cắt biên `[p_min, p_max]`.                                         |
| B04 | 06/12 | [Script benchmark](../../tv2_benchmarks.py) chạy qua `solver.solve`, [CSV](convergence.csv), [Sphere](sphere.png) và [Rastrigin](rastrigin.png).                                          |
| B05 | 10/12 | [Solver](../../../algorithms/eho/solver.py): `p_best` từng clan và global best giữ qua các thế hệ (dòng 30-33), elitism `nKEL` tùy chọn, lịch sử best / mean / đa dạng / số lần đánh giá. |
| B06 | 13/12 | Điều kiện dừng `max_generations` (Gmax), `max_evaluations`, `stagnation_generations`, `time_limit`; `callback(record)` trả `True` để dừng (cho GUI).                                      |
| B07 | 13/12 | [tests/test_eho.py](../../../tests/test_eho.py): kiểm tra tay từng công thức 12.1-12.4, điều kiện dừng, lịch sử, elitism.                                                                 |

Các công thức theo sách:

| Bước                    | Công thức                                                                             | Trong code                                                     |
| ----------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Voi thường trong clan c | $p^{t+1}_{jc} = p^t_{jc} + \alpha (p_{best,c} - p^t_{jc}) \cdot r$ (12.1)             | `p_best` là vị trí tốt nhất clan **đạt được từ trước tới nay** |
| Matriarch               | $p^{t+1} = \beta \cdot p_{center,c}$ (12.2), $p_{center,c}$ là trung bình clan (12.3) | tâm tính trên vị trí cũ                                        |
| Voi đực (kém nhất)      | $p = p_{min} + rand \cdot (p_{max} - p_{min} + 1)$ (12.4)                             | giữ nguyên `+1` như sách, sau đó cắt về `[p_min, p_max]`       |
| Giữ cá thể tốt nhất     | Algorithm 11, dòng 30-33                                                              | `clan_leaders`, `global_best` trong solver                     |

Với miền `[0, 1]`, công thức 12.4 cho `2 * rand`: khoảng một nửa số tọa độ của voi đực mới vượt 1 và bị cắt về biên 1. Bộ mã hóa luồng của TV3 yêu cầu `z` nằm trong `[0, 1]` nên bắt buộc phải cắt biên.

## Chạy lại

Từ thư mục gốc của repo, dùng Python 3.10 trở lên trong môi trường ảo.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.tv2_benchmarks
```

Lần chạy được lưu dùng Python 3.14.8, NumPy 2.5.5 và Matplotlib 3.11.2. Cấu hình V0 có `D=2`, α = 0,5, β = 0,1, 5 clan, 10 voi mỗi clan, 1 voi tách mỗi clan và `n_kel=0`. Mỗi lượt chạy có 100 thế hệ cập nhật và 5.050 lượt đánh giá, gồm 50 lượt ở thế hệ 0. Fitness tính trên `x = -5.12 + 10.24 * z`. Hai hàm có tối ưu lý thuyết bằng 0 tại `z = (0.5, 0.5)`. [Sphere](https://www.sfu.ca/~ssurjano/spheref.html) · [Rastrigin](https://www.sfu.ca/~ssurjano/rastr.html)

## Kết quả thực đo

| Hàm       | Seed | Tốt nhất ở thế hệ 0 | Tốt nhất đã gặp đến thế hệ 100 |
| --------- | ---: | ------------------: | -----------------------------: |
| Sphere    |   11 |          0,33083647 |                     0,02542718 |
| Sphere    |   23 |          2,91904657 |                     0,02409299 |
| Sphere    |   37 |          1,79439072 |                     0,03851880 |
| Rastrigin |   11 |         10,81871310 |                     0,19146331 |
| Rastrigin |   23 |          9,06668858 |                     0,71556716 |
| Rastrigin |   37 |         12,15671140 |                     1,23130881 |

Cả hai hàm đều hội tụ về gần tối ưu 0, chứng tỏ cài đặt chạy đúng. So với bản trước khi sửa theo sách (Sphere 0,003-0,007), kết quả kém hơn vì hai điểm của sách: voi đực mới theo 12.4 thường bị đẩy ra biên, và voi thường bám theo `p_best` đã nhớ thay vì con tốt nhất hiện tại. Rastrigin seed 23 dừng cải thiện từ thế hệ 82.
