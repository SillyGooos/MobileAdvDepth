#!/usr/bin/env bash
# Run the camera-only Gazebo presentation demo from one terminal.
set -eo pipefail

usage() {
    printf 'Usage: %s [both|brushed|perspective]\n' "${0##*/}"
}

mode=${1:-both}
case "$mode" in
    -h|--help) usage; exit 0 ;;
    both|brushed|perspective) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
world_dir=$root/data/raw/presentation/perspective_faster_pair
bridge=$root/data/raw/presentation/rgb_only_obstacle.9doHFP/bridge.yaml
gpu_python=$root/.venv-gpu/bin/python
metric_dir=$HOME/Depth-Anything-V2/metric_depth
ros_setup=/opt/ros/lyrical/setup.bash
trials=("$mode")
if [[ $mode == both ]]; then
    trials=(brushed perspective)
fi

for required in "$ros_setup" "$bridge" "$gpu_python" "$metric_dir/depth_anything_v2/dpt.py"; do
    if [[ ! -f $required ]]; then
        printf 'Required demo file is missing: %s\n' "$required" >&2
        exit 1
    fi
done
for texture in "${trials[@]}"; do
    if [[ ! -f $world_dir/$texture.sdf ]]; then
        printf 'Required Gazebo world is missing: %s\n' "$world_dir/$texture.sdf" >&2
        exit 1
    fi
done

source "$ros_setup"
for command in gz ros2 setsid; do
    if ! command -v "$command" >/dev/null; then
        printf 'Required demo command is missing: %s\n' "$command" >&2
        exit 1
    fi
done
export ROS_DOMAIN_ID=185 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1
venv_site=$("$gpu_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONPATH="$venv_site:$metric_dir${PYTHONPATH:+:$PYTHONPATH}:/usr/lib/python3/dist-packages"

output_root=$root/data/raw/presentation/live_demo
mkdir -p "$output_root"
output=$(mktemp -d "$output_root/$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf 'Demo traces and logs will be saved to %s\n' "$output"

gazebo_pid=
bridge_pid=
cleanup() {
    local pid
    for pid in "$bridge_pid" "$gazebo_pid"; do
        if [[ -n $pid ]]; then
            kill -TERM -- "-$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    gazebo_pid=
    bridge_pid=
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for texture in "${trials[@]}"; do
    export GZ_PARTITION="mobile_depth_live_$$_$texture"
    setsid gz sim -r "$world_dir/$texture.sdf" >"$output/$texture.gz.log" 2>&1 &
    gazebo_pid=$!
    setsid ros2 run ros_gz_bridge parameter_bridge --ros-args \
        -p config_file:="$bridge" >"$output/$texture.bridge.log" 2>&1 &
    bridge_pid=$!

    printf '\n%s kiosk. Once Gazebo is open and the robot and kiosk are in view, press Enter to drive.\n' "$texture"
    read -r
    if ! kill -0 "$gazebo_pid" "$bridge_pid" 2>/dev/null; then
        printf 'Gazebo or the ROS bridge exited. See the %s logs in %s\n' "$texture" "$output" >&2
        exit 1
    fi

    "$gpu_python" -u "$root/scripts/09_evaluate_gazebo.py" \
        --depth-source predicted --device cuda --odometry-steering --diagnose-sector-ranges \
        --set depth.input_size=518 \
        --set robot.planner.v_max=0.25 \
        --set robot.planner.avoid_turn_v_max=0.10 \
        --set robot.planner.d_avoid=2.5 \
        --set robot.planner.avoid_exit_on_clear_goal=true \
        --set robot.planner.avoid_goal_exit_clearance_m=2.0 \
        --set robot.planner.avoid_scan_for_goal=true \
        --timeout 100 --out "$output/$texture.json"

    if [[ $mode == both && $texture == brushed ]]; then
        printf '\nPress Enter to close the brushed world and open the perspective world.\n'
        read -r
    fi
    cleanup
done

printf '\nDemo complete. Traces and logs: %s\n' "$output"
