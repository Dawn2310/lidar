#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
if pgrep -f "$HOME/jetson_nano_claude/drive[.]py" >/dev/null ||
   ss -H -ltn 'sport = :8090' | grep -q .; then
    echo 'Phiên chính 8090 đang mở. Kết thúc phiên đó bằng Ctrl+C trước khi chạy thử.' >&2
    exit 2
fi
export JNC_STATE_DIR="$here/state"
mkdir -p "$JNC_STATE_DIR"
exec 9>"$JNC_STATE_DIR/session.lock"
flock -n 9 || { echo 'Phiên thử đang mở.' >&2; exit 2; }
if [[ ! -f "$JNC_STATE_DIR/calibration.json" ]]; then
    cp "$HOME/.config/jetson_nano_claude/calibration.json" "$JNC_STATE_DIR/calibration.json"
fi
exec bash "$here/../car/start.sh" --camera csi --config "$here/config.json" --port 8091
