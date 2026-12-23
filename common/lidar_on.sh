# Usage: source lidar_on.sh; lidar_on FOLDER
# Makes sure /scan is there. Remembers what it started; lidar_off stops only that.
lidar_pid=
roscore_pid=

ours() { pgrep -f 'python3 .*lidar_a1\.py' >/dev/null; }

lidar_on() {
    if ! python3 -c 'import numpy, cv2' 2>/dev/null; then
        echo 'Xe này thiếu numpy hoặc OpenCV cho Python 3. Cài: sudo apt-get install python3-numpy python3-opencv' >&2
        return 1
    fi
    if pgrep -x rplidarNode >/dev/null || ours; then
        echo 'Lidar đang chạy sẵn, dùng luôn.'
        return 0
    fi
    local busy
    busy="$(python3 "$1/lidar_a1.py" --holders)"
    if [[ -n "$busy" ]]; then
        echo
        echo 'Chương trình khác đang giữ cổng lidar:'
        ps -o pid=,user=,lstart=,args= -p "${busy// /,}" | cut -c1-150
        if [[ ! -t 0 ]]; then
            echo 'Tắt nó trước rồi chạy lại.' >&2
            return 1
        fi
        echo 'Tắt thì người đang dùng nó mất việc đang làm (ví dụ bản đồ chưa lưu).'
        read -r -p 'Gõ TAT rồi Enter để tắt nó, hoặc chỉ Enter để thoát: ' answer
        [[ "${answer^^}" == TAT ]] || return 1
        kill -TERM $busy 2>/dev/null
        for _ in $(seq 1 20); do
            [[ -z "$(python3 "$1/lidar_a1.py" --holders)" ]] && break
            sleep 0.3
        done
        if [[ -n "$(python3 "$1/lidar_a1.py" --holders)" ]]; then
            echo 'Nó chưa chịu tắt hoặc có người bật lại.' >&2
            return 1
        fi
    fi
    echo 'Khởi động lidar.'
    if ! timeout 4 rosnode list >/dev/null 2>&1; then
        setsid roscore >"$1/roscore.log" 2>&1 &
        roscore_pid=$!
        for _ in $(seq 1 25); do timeout 2 rosnode list >/dev/null 2>&1 && break; sleep 0.4; done
    fi
    setsid python3 -u "$1/lidar_a1.py" >"$1/lidar.log" 2>&1 &
    lidar_pid=$!
    for _ in $(seq 1 44); do            # up to 22 s: about five attempts
        grep -q 'Lidar A1:' "$1/lidar.log" && break
        kill -0 "$lidar_pid" 2>/dev/null || break
        sleep 0.5
    done
    cat "$1/lidar.log"
    if ! grep -q 'Lidar A1:' "$1/lidar.log"; then
        echo 'Không khởi động được lidar. Nhìn xem đầu lidar có quay không: không quay thì cắm lại dây lidar vào bo mạch, rồi tắt và bật nguồn xe.' >&2
        return 1
    fi
}

lidar_off() {
    local pid
    for pid in $lidar_pid $roscore_pid; do
        kill -TERM "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
    done
    lidar_pid= roscore_pid=
}

# Remove this copy of the code from the car. Logs go to the data folder, which
# the laptop collects. Only ever deletes a folder named /tmp/jnc_*.
self_delete() {
    [[ "$1" == /tmp/jnc_* && -d "$1" ]] || return 0
    mkdir -p "$HOME/jnc_data/logs"
    cp "$1"/*.log "$HOME/jnc_data/logs/" 2>/dev/null
    rm -rf -- "$1"
}
