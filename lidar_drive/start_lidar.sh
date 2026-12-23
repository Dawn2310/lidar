#!/usr/bin/env bash
# Start lidar driving. Starts the lidar and chassis drivers only if none is
# running, and on exit stops only what it started.
#   bash start_lidar.sh                drive (nothing moves before "Chạy" on the page)
#   bash start_lidar.sh --lidar-only   map and preview only, never moves the car
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/ros_env.sh" || exit 1
source "$here/lidar_on.sh"

if pgrep -f 'python3 .*drive_lidar\.py' >/dev/null; then
    echo 'Chương trình lái lidar đang chạy ở cửa sổ khác. Tắt nó trước.' >&2
    exit 1
fi
started=()
main=
cleanup() {
    [[ -n "$main" ]] && kill -TERM "$main" 2>/dev/null && wait "$main" 2>/dev/null
    for pid in "${started[@]}"; do kill -INT "$pid" 2>/dev/null; done
    for pid in "${started[@]}"; do
        for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
        kill -KILL "$pid" 2>/dev/null
    done
    lidar_off
    self_delete "$here"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM

lidar_on "$here" || exit 1
if [[ " $* " != *" --lidar-only "* ]]; then
    if pgrep -x jetracer >/dev/null && timeout 5 rosnode list 2>/dev/null | grep -qx /jetracer; then
        echo 'Driver khung xe đang chạy sẵn, dùng luôn.'
    else
        echo 'Khởi động driver khung xe.'
        setsid roslaunch jetracer jetracer.launch >"$here/chassis.log" 2>&1 &
        started+=($!)
        sleep 4
    fi
fi

# setsid: Ctrl+C reaches only this script, which then stops things in order
# (first the car, then the drivers).
setsid python3 -u "$here/drive_lidar.py" "$@" &
main=$!
wait "$main"
main=
