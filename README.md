# Jetson Nano Claude

Chương trình tự lái cho **Waveshare JetRacer ROS AI Kit** (Jetson Nano, ROS Melodic, lái Ackermann) trên sa bàn đường đen viền trắng. Viết mới hoàn toàn, không dùng lại logic của `jetracer_v1`. Dự án cũ chỉ đóng góp ảnh và nhãn đã gán.

## Xe chính và bản thử

Mở [bảng điều khiển chính](http://10.3.72.103:8090/) hoặc nhấp đúp `chay_xe.bat`. Khi phiên đã chạy, tệp này mở lại bảng điều khiển. Khi cần khởi động xe chính, nó dùng camera CSI và `experiments/race.json`. Tag Git `jetson-8090-20261128` lưu mốc mã đã đối chiếu với xe. Lệnh `git show jetson-8090-20261128 --no-patch` hiển thị cả thông số lái và hiệu chuẩn tại mốc đó.

Để thử cách bám tâm và phanh mới, dừng xe rồi kết thúc phiên 8090 bằng Ctrl+C trong terminal đang chạy xe. Nhấp đúp `trial_8091/chay_thu.bat`, đợi terminal báo sẵn sàng rồi mở [bảng điều khiển thử](http://10.3.72.103:8091/). Xe chờ nút **Chạy**. Cổng 8091 dùng bản mã riêng tại `~/jetson_trials/lane-8091/car` và lưu cài đặt trong `trial_8091/state` bên cạnh thư mục đó. Lần chạy đầu sao chép hiệu chuẩn camera từ xe chính. Khi thử xong, dừng xe, nhấn Ctrl+C trong terminal 8091 rồi mở `chay_xe.bat` để trở về bản chính.

Để dựng lại bản thử trên cùng xe từ laptop, chạy `ssh jetson@10.3.72.103 "mkdir -p ~/jetson_trials/lane-8091"` rồi `scp -r car trial_8091 jetson@10.3.72.103:jetson_trials/lane-8091/` từ thư mục dự án khi phiên thử đã kết thúc.

## Cách xe lái

```
Camera ──► mạng nhận đường (GPU) ──► bản đồ nhìn từ trên xuống (mét) ──► dò tâm làn
                                                                          │
   /cmd_vel ◄── Pure Pursuit 50 Hz ◄── lập tốc độ theo độ cong ◄── bộ nhớ làn (odometry)
```

| Tầng | Cách làm | File |
|---|---|---|
| Nhận đường | ResNet18 (đã học ImageNet) + bộ giải mã U-Net, chạy TensorRT FP16 trên GPU. Có dự phòng ONNX Runtime và OpenCV. | `car/jnc/segmenter.py` |
| Hình học | Đổi mask sang lưới nhìn từ trên xuống tính bằng mét. Có hiệu chỉnh méo ống kính góc rộng. | `geometry.py` |
| Dò làn | Bước dọc tâm làn, chiếu tia vuông góc tìm hai mép. Nếu chỉ thấy một mép thì tâm = mép ± nửa bề rộng làn. Đi được cả cua chữ U. | `lane.py` |
| Bộ nhớ làn | Nối các đoạn tâm làn qua nhiều khung hình trong hệ toạ độ odometry, nên khúc cua đã thấy từ xa vẫn được nhớ khi camera không còn thấy. | `memory.py` |
| Điều khiển | Pure Pursuit trên vị trí dự báo (bù độ trễ camera và servo), chạy 50 Hz, tách khỏi camera. | `control.py`, `planning.py` |
| Tốc độ | Giới hạn gia tốc ngang trong cua, phải phanh kịp trước mọi khúc cua và trước điểm cuối đoạn đã thấy, giữ 25% tay lái để sửa sai. | `planning.py` |
| Tự hiệu chỉnh | Tự học hệ số tay lái thật khi ôm cua ổn định. Tự đo bề rộng làn. | `control.py`, `lane.py` |
| Giao diện | Máy chủ web chạy ngay trên xe: video, đồ thị, cài đặt, hiệu chuẩn, ghi CSV. Tự dừng khi mất kết nối. | `server.py`, `web/` |

## Thư mục

```
car/        chương trình chạy trên Jetson (Python 3, tương thích JetPack 4)
  drive.py      chương trình chính       start.sh  bật driver + camera + drive.py
  config.json   thông số mặc định        setup_check.sh  kiểm tra Jetson, tạo engine GPU
  models/road.onnx  mô hình nhận đường
laptop/     deploy.ps1 (gửi và chạy trên xe), capture.py (thu ảnh để gán nhãn)
training/   build_dataset.py, model.py, train.py, sources.json
tools/      simulate.py (mô phỏng vòng kín), replay.py (chạy nhận thức trên ảnh đã thu)
tests/      unit test: python -m pytest
```

## 1. Chuẩn bị Jetson (một lần)

Laptop và Jetson phải cùng mạng. Trong PowerShell ở thư mục `Jetson Nano Claude`:

```powershell
powershell -ExecutionPolicy Bypass -File laptop\deploy.ps1 -Jetson 10.3.72.103 -Check
```

Lệnh này chép thư mục `car` lên `~/jetson_nano_claude`, kiểm tra Python 3, OpenCV, rospy, TensorRT và cổng khung xe, rồi tạo TensorRT engine (lần đầu mất 1–3 phút). Engine được lưu ở `~/.cache/jetson_nano_claude`, nên các lần sau không phải tạo lại.

- Nếu dòng `rospy từ Python 3` báo lỗi, chạy trên Jetson: `pip3 install --user rospkg catkin_pkg`.
- Nếu không có TensorRT, xe dùng OpenCV trên CPU. Cách này chậm, nên giữ tốc độ thấp.

Để không phải nhập mật khẩu hai lần mỗi lần chạy, tạo khoá SSH một lần trên laptop bằng `ssh-keygen`, rồi chép khoá công khai vào `~/.ssh/authorized_keys` trên Jetson.

## 2. Chạy

```powershell
.\chay_xe.bat
```

Xe luôn khởi động ở trạng thái đứng yên. Khi bật `server.require_key`, terminal in thêm khoá điều khiển ở cuối đường link. Nhấn Ctrl+C trong terminal khởi động xe để dừng và thoát.

Cấu hình xe chính dùng CSI qua GStreamer. Có thể chỉ định nguồn khác qua tham số `-Camera` của `laptop/deploy.ps1`.

### Hiệu chuẩn camera (bắt buộc, làm lại khi đổi góc camera)

1. Đặt xe thẳng giữa một **đoạn đường thẳng**.
2. Đặt một tờ A4 phẳng trên mặt đường đen trước xe, cạnh dài hướng về phía trước, không chạm vạch trắng.
3. Đo khoảng cách từ **trục bánh sau** tới **mép gần** của tờ giấy.
4. Trên bảng điều khiển, nhập số đo rồi bấm **Hiệu chuẩn**. Lấy giấy ra trước khi chạy.

Từ cùng một khung hình, chương trình làm ba việc: tìm 4 góc tờ giấy để tính phép biến đổi ảnh → mặt đất, đo độ méo ống kính bằng cách làm thẳng hai mép làn, và đo bề rộng làn. Kết quả lưu ở `~/.config/jetson_nano_claude/calibration.json`.

### Cài đặt trên bảng điều khiển

- **Tốc độ tối đa** giới hạn lệnh trên đoạn thẳng. Phiên chính dùng trần 1,4 m/s. Encoder báo tốc độ xe đạt được.
- **Gia tốc ngang**: nút chính để chạy nhanh hơn trong cua. Bắt đầu với 0,9 m/s², tăng dần 0,2 mỗi lượt.
- **Dừng khi mất kết nối**: nếu trình duyệt im lặng quá số giây này, xe dừng. Đặt 0 để tắt, ví dụ khi thi đấu không cần laptop.
- Phím **cách** dừng xe ngay.

Ô **Đang giới hạn bởi** cho biết lý do tốc độ đang bị giới hạn: cua phía trước, tầm nhìn, góc lái, tầm nhìn ngắn hay mất làn tạm thời. Đây là chỗ đầu tiên cần xem khi muốn xe chạy nhanh hơn.

### Thông số nên đo một lần

Trong `car/config.json`:
- `vehicle.wheelbase_m`: khoảng cách trục trước – trục sau (mặc định 0,20 m, **hãy đo lại**).
- `vehicle.lane_width_m`: bề rộng mặt đường đen, chỉ dùng khi hiệu chuẩn chưa đo được.

Hệ số tay lái (`steer_gain`) xe tự học khi ôm cua và lưu lại giữa các phiên.

## 3. Thu ảnh và train lại

```powershell
python laptop\capture.py --jetson 10.3.72.103 --lap cua-u-1     # xe đang chạy chương trình, đẩy xe bằng tay
```

Gán nhãn trên CVAT bằng polygon tên `road`, xuất theo định dạng CVAT 1.1, rồi thêm thư mục ảnh và file nhãn vào `training/sources.json`.

```powershell
cd training
python build_dataset.py            # chia train / val / test theo thời gian, bỏ ảnh sát nhau
python train.py                    # chọn epoch theo val, báo điểm test → runs/<thời gian>/
python train.py --include-val      # bản cuối: train cả val
copy runs\<thời gian>\road.onnx ..\car\models\road.onnx
```

`train.py` kiểm tra file ONNX bằng cả ONNX Runtime lẫn OpenCV trước khi lưu, và vẽ `worst_test.png` cho những ảnh test khó nhất. Engine GPU trên xe tự tạo lại khi mô hình thay đổi.

## 4. Kiểm tra trên laptop

```powershell
python -m pytest                                              # 28 test, khoảng 10 giây
python tools\simulate.py --v-max 1.2 --a-lat 1.5 --laps 3 --plot sim.png
python tools\replay.py <thư mục ảnh> --calibration calibration.json --out replay
```

`simulate.py` mô phỏng toàn bộ chuỗi (nhận thức → bộ nhớ → điều khiển) trên một sa bàn có cua chữ U. Mô phỏng có độ trễ, mất khung, lỗ loá, sai số chiều dài cơ sở, sai số tay lái và odometry. Các tuỳ chọn như `--hfov`, `--latency`, `--steer-gain`, `--drop`, `--glare` dùng để thử độ bền.

## Kết quả đã kiểm chứng

**Mô hình nhận đường**, đo trên cùng tập test 36 ảnh lấy rải theo thời gian:

| | IoU | Boundary-F1 (mép ±2 px) |
|---|---|---|
| Mô hình cũ trên xe (128×96, CPU) | 98,3% | 94,7% |
| Mô hình mới (ResNet18-UNet 192×144) | **98,9%** | **97,2%** |

Mô hình cũ được train trên cách chia khác, nên có thể đã thấy một phần ảnh test này.

**Mô phỏng vòng kín**: sa bàn 11,9 m, làn 0,5 m, cua chữ U bán kính 0,5 m, camera góc 88°, tay lái thật yếu hơn lệnh 12%, 10 kịch bản × 3 vòng. Kết quả: 10/10 kịch bản hoàn thành.

| Kịch bản | Thời gian/vòng | Bánh chạm vạch |
|---|---|---|
| Mặc định (0,5 m/s, a_lat 0,9) | 24,5 s | không |
| 1,2 m/s, a_lat 1,5 | 16–18 s | không |
| 1,2 m/s, a_lat 2,0, camera 110° | 14–15 s | không |
| Mất 15% khung hình + 60% ảnh bị lỗ loá | 16–18 s | không |
| Độ trễ ảnh 0,15 s | 16–17 s | không |
| Tay lái yếu 18% (chưa hiệu chỉnh) | 19–20 s | 2,2 cm trong 2,7 s |

## Ghi chú kiểm tra phần cứng

Ngày 28/11/2026, xe chính báo TensorRT, khung xe và odometry đang hoạt động. Khi chuyển sang xe mới, kiểm tra các mục sau.

- TensorRT engine và đường gọi CUDA qua ctypes trên JetPack 4. Chạy `-Check` để xem thời gian mỗi khung.
- rospy trên Python 3 của image Waveshare.
- Topic odometry `/odom_raw` có tốc độ thật không. Nếu không có, xe ước lượng theo lệnh và bảng điều khiển hiện `không có`.
- Góc nhìn thật của camera. Mô phỏng cho thấy camera càng rộng thì đi cua chữ U càng tốt.
- Bản đồ vòng (`lap.enabled`) mặc định **tắt**. Trong mô phỏng nó không làm xe nhanh hơn, vì ở 1,2 m/s camera đã nhìn đủ xa để tự phanh kịp.

Lượt đầu nên chạy ở 0,3–0,5 m/s, a_lat 0,9, bật dừng khi mất kết nối, và có người đứng cạnh sa bàn.
