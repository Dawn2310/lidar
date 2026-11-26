#!/usr/bin/env bash
# Check that this Jetson can run Jetson Nano Claude and build the GPU engine.
#   bash setup_check.sh            check only
#   bash setup_check.sh --build    also build the TensorRT engine now (1-3 min)
set -o pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/ros_env.sh" || echo '  [--]  gói ROS "jetracer" (xem thông báo ở trên)'

status=0
check() {
    local label="$1" code="$2" hint="$3"
    if python3 -c "$code" >/dev/null 2>&1; then
        echo "  [OK]  $label"
    else
        echo "  [--]  $label"
        [[ -n "$hint" ]] && echo "        $hint"
        status=1
    fi
}

echo "Python: $(python3 --version 2>&1)"
check "numpy" "import numpy" "sudo apt-get install python3-numpy"
check "OpenCV cho Python 3" "import cv2" "OpenCV của JetPack (python3) chưa có."
check "OpenCV có GStreamer (cho --camera csi)" \
      "import cv2,re,sys; sys.exit(0 if re.search(r'GStreamer:\s+YES', cv2.getBuildInformation()) else 1)" \
      "Chỉ cần khi dùng --camera csi. Mặc định dùng camera qua ROS."
check "rospy từ Python 3" \
      "import sys; sys.path.insert(0, '$here'); from jnc.ros_io import import_rospy; import_rospy()" \
      "pip3 install --user rospkg catkin_pkg"
check "TensorRT (GPU)" "import tensorrt" \
      "Không có TensorRT: xe sẽ dùng OpenCV trên CPU (chậm, nên giữ tốc độ thấp)."
check "Thư viện CUDA runtime" \
      "import sys; sys.path.insert(0, '$here'); from jnc.segmenter import _CudaRuntime; _CudaRuntime()" \
      "Kiểm tra /usr/local/cuda/lib64."
[[ -r /dev/ttyACM0 && -w /dev/ttyACM0 ]] && echo "  [OK]  /dev/ttyACM0 (khung xe)" || { echo "  [--]  /dev/ttyACM0 (khung xe)"; status=1; }

if [[ "$1" == --build ]]; then
    echo "Tạo TensorRT engine cho mô hình đường..."
    python3 - "$here" <<'EOF'
import sys, time
sys.path.insert(0, sys.argv[1])
from jnc import config
from jnc.segmenter import RoadSegmenter
import numpy as np
seg = RoadSegmenter(sys.argv[1] + "/models/road.onnx", "tensorrt", config.CACHE_DIR)
frame = np.zeros((480, 640, 3), np.uint8)
for _ in range(5):
    seg.predict(frame)
t = time.time()
for _ in range(30):
    seg.predict(frame)
print("TensorRT: %.1f ms/khung (gồm resize)" % ((time.time() - t) / 30 * 1000))
EOF
fi
exit $status
