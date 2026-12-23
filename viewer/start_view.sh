#!/usr/bin/env bash
# Start the live view page. Starts the lidar driver only if none is running.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/ros_env.sh" || exit 1
source "$here/lidar_on.sh"

# Only one viewer at a time: it holds the camera. Wait for the old one to finish
# completely, because it also stops the lidar if it had started it.
if pgrep -f 'python3 .*/jnc_[a-zA-Z0-9_]*/view\.py' >/dev/null; then
    echo 'Tắt trang xem cũ.'
    pkill -TERM -f 'python3 .*/jnc_[a-zA-Z0-9_]*/view\.py'
    for _ in $(seq 1 40); do
        pgrep -f 'bash .*/start_view\.sh' | grep -vx -e "$$" -e "$PPID" | grep -q . || pgrep -f 'python3 .*/jnc_[a-zA-Z0-9_]*/view\.py' >/dev/null || break
        sleep 0.3
    done
fi

cleanup() {
    lidar_off
    self_delete "$here"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM

lidar_on "$here" || echo 'Không có lidar, vẫn mở trang để xem camera.'

python3 -u "$here/view.py" "$@" &
view=$!
trap 'kill -TERM "$view" 2>/dev/null; wait "$view"; exit 130' INT
trap 'kill -TERM "$view" 2>/dev/null; wait "$view"; exit 143' HUP TERM
wait "$view"
