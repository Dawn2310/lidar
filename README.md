# JetRacer: lidar, đèn giao thông, biển báo

Xe Waveshare JetRacer ROS (Jetson Nano, RPLIDAR A1): chạy bằng lidar, né vật cản và tự dựng bản đồ.
Đèn giao thông và biển báo nằm ở kho riêng: https://github.com/Dawn2310/smart-cite

Code chạy làn của vòng trước nằm trong lịch sử git của kho này (tag `final`, tag chỉ có trên máy, chưa đẩy lên GitHub). Bản chép của nó cũng có trong kho smart-cite.

## Chạy

Chạy được trên xe bất kỳ, không cài gì lên xe. Code nằm tạm trong `/tmp` của xe và tự xóa khi tắt.

```powershell
.\lai_lidar.bat IP xem    # chỉ vẽ bản đồ, không lái (trang http://IP:8092)
.\lai_lidar.bat IP        # lái: xe chỉ đi khi bấm Chạy, phím cách là dừng
.\xem_xe.bat IP           # xem camera, lidar và hiệu chỉnh ống kính (trang http://IP:8091)
.\xoa_code.bat IP         # dừng và xóa sạch khỏi xe
powershell -ExecutionPolicy Bypass -File laptop\dong_goi.ps1   # tạo file zip trong dist\
```

Các bước cho lần đầu trên một xe: xem `HUONG_DAN.txt`.

Xe tự dừng khi mất lidar, mất tín hiệu khung xe, hoặc khi quay ngược lệnh lái. Trang web im quá 3 giây thì xe đứng chờ,
nối lại thì tự đi tiếp, quá 60 giây thì dừng hẳn. Nếu xe khởi động lại giữa chừng, `run.ps1` tự gửi code và chạy lại.

Tốc độ chỉnh trên trang (Bảng tốc độ). Ba mức sẵn và giới hạn từng thanh nằm ở `MODES` và `LIMITS` trong `drive_lidar.py`.
Trên xe mới, xe giữ tối đa 0,25 m/s cho tới khi khúc cua đầu tiên cho thấy lái đúng chiều.
Xe đã có hồ sơ trong `cars/` (đã đo độ lái) thì chạy nhanh ngay.

## Thư mục

- `lidar_drive/`: chương trình lái, chạy trên xe.
  - `slam.py`: khớp vòng quét vào bản đồ (cùng nguyên lý với [iris_lama](https://github.com/iris-ua/iris_lama)).
  - `planner.py`: né bằng 225 cung mà xe bẻ lái được (`LocalPlanner`), tìm đường có tính hướng đầu xe (`HeadingField`),
    quay đầu nhiều điểm khi bị chặn (`plan_turn`). Chỗ lidar đang nhìn thì chỉ tính điểm quét mới, bản đồ chỉ bù chỗ khuất.
  - `driver.py`: điều khiển, lùi khi kẹt, tự đo độ lái thật và chiều quét lidar.
  - `drive_lidar.py`, `lidar.html`, `start_lidar.sh`: nối ROS, trang web, khởi động.
  - `sim.py`, `bench.py`: mô phỏng và so với Disparity Extender. `replay.py`: chạy lại dữ liệu đã ghi.
  - `config.json`: thông số xe và tốc độ.
- `viewer/`: trang xem trực tiếp và hiệu chỉnh ống kính.
- `laptop/`: `run.ps1` gửi code, chạy, tải dữ liệu về rồi xóa khỏi xe; `capture.py` chụp ảnh để gán nhãn, `copy_driver.ps1` cài driver Waveshare sang xe khác.
- `common/`: đọc RPLIDAR A1 thẳng từ cổng USB (`lidar_a1.py`), tìm ROS trên xe.
- `cars/`: thông số riêng từng xe, tự ghi sau khi chạy (hướng lidar, độ lái).
- `tests/`: chạy `python -m pytest -q`.

## Cần đo trên xe

Trong `lidar_drive/config.json` các số này đang là ước lượng: `wheelbase_m`, `half_width_m`, và tính từ trục bánh sau:
`front_m` (tới mũi xe), `rear_m` (tới đuôi xe), `lidar_x_m` (tới tâm lidar).

## Thu ảnh

Khi trang xem đang chạy: `python laptop/capture.py --jetson IP --name den-do`. Ảnh vào `data/raw/`.
Mỗi lượt lái ghi dữ liệu và bản đồ (pgm, yaml), tải về `data/runs/` khi tắt.

## Giới hạn

- Đã chạy thật trên hai xe. jetracer-3 đi 14 m giữa các vật cản, khe hẹp nhất khoảng 5 cm. jetracer-2 đi 105 m ở mức "Rất nhanh", không sập nguồn.
- Các phần sau chỉ mới thử trong mô phỏng, dựng từ bản đồ sa bàn thật: đánh dấu ngõ cụt và đường thông, tránh đi vào 4 góc rồi phải lùi ra. Cần chạy thử trên xe.
- Lidar chỉ thấy một mặt phẳng ngang: không thấy vật thấp hơn nó, vạch kẻ và đèn.
- Chưa dự đoán hướng đi của vật di động: trong mô phỏng xe vẫn va với chúng.
- Các mức tốc độ trên 0,35 m/s mới chỉ chạy trong mô phỏng, nơi bánh không trượt.
