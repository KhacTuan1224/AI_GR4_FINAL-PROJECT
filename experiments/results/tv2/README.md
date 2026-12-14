# TV2 - Benchmark lõi EHO đến 08/12/2026

| Mã  | Hạn   | Kết quả                                                                                                                                               |
| --- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| B01 | 02/12 | [EHOConfig](../../../algorithms/eho/config.py) kiểm tra α, β, kích thước clan, số voi tách, số elite và seed. `n_kel` là tên trong Python của `nKEL`. |
| B02 | 04/12 | [Khởi tạo quần thể](../../../algorithms/eho/population.py) theo thứ tự `(clan, voi, chiều)` với một NumPy Generator cho mỗi lượt chạy.                |
| B03 | 05/12 | [Toán tử EHO](../../../algorithms/eho/operators.py) dùng vị trí và fitness trước cập nhật, xếp hạng ổn định và cắt biên.                              |
| B04 | 06/12 | [Script benchmark](../../tv2_benchmarks.py), [CSV](convergence.csv), [Sphere](sphere.png) và [Rastrigin](rastrigin.png).                              |
| B05 | 10/12 | Chưa có `solver.py` trên các nhánh `main` và `hung-tv3` khi kiểm tra. Elitism và lịch sử solver thuộc mốc B05.                                        |

Clan updating kéo các voi thường về phía matriarch theo một hệ số ngẫu nhiên riêng cho từng chiều. Matriarch chuyển đến β nhân với tâm cũ của clan. Separating thay các voi kém nhất bằng mẫu đều mới để duy trì khả năng khám phá. Trong miền liên tục `[0, 1]`, dùng `LB + (UB - LB) * r` để mẫu nằm đúng miền. [Bài tổng quan EHO, mục 2.2](https://www.mdpi.com/2227-7390/8/9/1415)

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
| Sphere    |   11 |          0,33083647 |                     0,00653916 |
| Sphere    |   23 |          2,91904657 |                     0,00282021 |
| Sphere    |   37 |          1,79439072 |                     0,00346346 |
| Rastrigin |   11 |         10,81871310 |                     0,03967430 |
| Rastrigin |   23 |          9,06668858 |                     0,17660609 |
| Rastrigin |   37 |         12,15671140 |                     0,06529697 |

Cột `best_so_far` theo dõi giá trị tốt nhất đã gặp. Quần thể V0 ở mỗi thế hệ chỉ nhận đầu ra của ba toán tử. Rastrigin vẫn cách tối ưu 0 khoảng 0,03967-0,17661. Seed 23 dừng cải thiện sau thế hệ 44 trong ngân sách đã chọn. Đoạn nằm ngang trên biểu đồ chỉ cho thấy điểm tốt nhất đã gặp giữ nguyên trong giai đoạn đó.
