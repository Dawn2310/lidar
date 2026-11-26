# Source ROS and the workspace that contains the Waveshare "jetracer" package.
# Usage: source ros_env.sh   (set JNC_WS=/path/to/workspace to choose one)

ros_setup=
for distro in melodic noetic kinetic; do
    if [[ -r "/opt/ros/$distro/setup.bash" ]]; then
        ros_setup="/opt/ros/$distro/setup.bash"
        break
    fi
done
if [[ -z "$ros_setup" ]]; then
    echo 'Không tìm thấy ROS trong /opt/ros.' >&2
    return 1
fi
source "$ros_setup"

jnc_ws_found=
candidates=()
[[ -n "$JNC_WS" ]] && candidates+=("$JNC_WS/devel/setup.bash")
candidates+=("$HOME/jetracer_ws/devel/setup.bash" "$HOME/catkin_ws/devel/setup.bash")
for f in "$HOME"/*/devel/setup.bash "$HOME"/*/*/devel/setup.bash; do
    candidates+=("$f")
done
for setup in "${candidates[@]}"; do
    [[ -r "$setup" ]] || continue
    if (source "$setup" && rospack find jetracer >/dev/null 2>&1); then
        source "$setup"
        jnc_ws_found="$(dirname "$(dirname "$setup")")"
        break
    fi
done
if [[ -z "$jnc_ws_found" ]]; then
    echo 'Không tìm thấy gói ROS "jetracer" của Waveshare trong các workspace dưới' "$HOME" >&2
    echo 'Đã thử:' >&2
    for setup in "${candidates[@]}"; do [[ -r "$setup" ]] && echo "  $setup" >&2; done
    echo 'Nếu workspace ở chỗ khác, chạy với: JNC_WS=/duong/dan/workspace' >&2
    return 1
fi
echo "ROS workspace: $jnc_ws_found"
