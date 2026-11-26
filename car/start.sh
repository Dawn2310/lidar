#!/usr/bin/env bash
# Start the chassis driver (and the ROS camera node if used), then drive.py.
# Arguments are passed to drive.py, e.g.:  bash start.sh --camera csi
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/ros_env.sh" || exit 1

camera=ros
for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == --camera ]]; then
        j=$((i + 1))
        camera="${!j}"
    fi
done

children=()
cleanup() {
    if ((${#children[@]})); then
        kill -TERM "${children[@]}" 2>/dev/null || true
        wait "${children[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM

node_running() {
    timeout 3 python2 -c 'import sys, rosnode; sys.exit(0 if rosnode.rosnode_ping(sys.argv[1], max_count=1) else 1)' \
        "$1" >/dev/null 2>&1
}

if ! node_running /jetracer; then
    if [[ ! -r /dev/ttyACM0 || ! -w /dev/ttyACM0 ]]; then
        echo 'Không mở được /dev/ttyACM0. Kiểm tra cáp USB khung xe và quyền nhóm dialout.' >&2
        exit 1
    fi
    echo 'Khởi động driver khung xe.'
    roslaunch jetracer jetracer.launch &
    children+=("$!")
fi
for attempt in $(seq 1 25); do
    if timeout 2 rosnode list >/dev/null 2>&1; then
        break
    fi
    if ((attempt == 25)); then
        echo 'ROS master chưa chạy. Xem log driver ở trên.' >&2
        exit 1
    fi
    sleep 0.4
done

if [[ "$camera" == ros ]]; then
    if ! node_running /csi_cam_0; then
        echo 'Khởi động node camera CSI.'
        roslaunch jetracer csi_camera.launch &
        children+=("$!")
    fi
elif [[ "$camera" == csi ]] && node_running /csi_cam_0; then
    echo 'Node /csi_cam_0 đang giữ camera. Tắt nó hoặc bỏ --camera csi.' >&2
    exit 1
fi

for node in /lane_v1; do
    if node_running "$node"; then
        echo "Dừng node cũ $node đang điều khiển xe."
        timeout 5 rosnode kill "$node" || true
    fi
done

python3 -u "$here/drive.py" "$@"
