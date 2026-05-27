#!/usr/bin/env bash
# End-to-end TopoRoom-Nav launcher.
# Starts: roscore + 4 VLM servers + RViz + room_seg_node + exploration.launch
# + habitat_evaluation.py (one or N episodes, single GPU, single host).
#
# Env vars:
#   NUM_EPISODES   number of episodes to evaluate sequentially (default 1)
#   START_EPI      first test_epi_num to use (default 0)
#   CONDA_ENV      conda env to activate (default toporoom_nav)
#   ROS_SETUP      sourced before everything (default /opt/ros/noetic/setup.bash)
#
# Each subprocess gets its own log under $REPO/e2e_logs/. The script cleans up
# all children on exit via an EXIT trap.

set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOGDIR="$REPO/e2e_logs"
mkdir -p "$LOGDIR"
MAIN_LOG="$LOGDIR/main.log"

exec > >(tee -a "$MAIN_LOG") 2>&1
echo
echo "=========================================="
echo "[$(date -Is)] e2e_run.sh START (repo=$REPO)"
echo "=========================================="

# Env setup
source "${ROS_SETUP:-/opt/ros/noetic/setup.bash}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-toporoom_nav}"
cd "$REPO"
source ./devel/setup.bash
APEX="$REPO"
export PYTHONUNBUFFERED=1
export DISPLAY=${DISPLAY:-:0}
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}

declare -A PIDS
cleanup() {
    echo
    echo "[$(date -Is)] cleanup: killing subprocesses..."
    for tag in "${!PIDS[@]}"; do
        p=${PIDS[$tag]}
        if kill -0 "$p" 2>/dev/null; then
            echo "  kill $tag pid=$p"
            kill "$p" 2>/dev/null
        fi
    done
    sleep 2
    for tag in "${!PIDS[@]}"; do
        p=${PIDS[$tag]}
        kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null
    done
    # also kill any rogue children
    pkill -P $$ 2>/dev/null
    pkill -f "vlm.detector.grounding_dino" 2>/dev/null
    pkill -f "vlm.itm.blip2itm" 2>/dev/null
    pkill -f "vlm.segmentor.sam" 2>/dev/null
    pkill -f "vlm.detector.yolov7" 2>/dev/null
    pkill -f "roslaunch exploration_manager" 2>/dev/null
    pkill -f "rviz" 2>/dev/null
    pkill -f "room_seg_node.py" 2>/dev/null
    pkill -f "roscore" 2>/dev/null
    echo "[$(date -Is)] cleanup done"
}
trap cleanup EXIT INT TERM

start_bg() {
    local tag=$1 ; shift
    local log="$LOGDIR/$tag.log"
    echo "[$(date -Is)] starting $tag -> $log"
    nohup "$@" > "$log" 2>&1 &
    PIDS[$tag]=$!
    echo "  pid=${PIDS[$tag]}"
}

wait_port() {
    local port=$1 ; local tag=$2 ; local timeout=${3:-180}
    local t0=$(date +%s)
    while true; do
        if ss -lnt | awk '{print $4}' | grep -q ":$port$"; then
            echo "[$(date -Is)] $tag port $port is up"
            return 0
        fi
        sleep 2
        local now=$(date +%s)
        if (( now - t0 > timeout )); then
            echo "[$(date -Is)] WAIT TIMEOUT $tag port $port after ${timeout}s"
            return 1
        fi
    done
}

# 1. roscore
start_bg roscore roscore
sleep 4

# 2. VLM servers (blip2itm goes first because BLIP-2 weights are heaviest)
start_bg blip2itm python -m vlm.itm.blip2itm --port 12182
start_bg grounding_dino python -m vlm.detector.grounding_dino --port 12181
start_bg sam python -m vlm.segmentor.sam --port 12183
start_bg yolov7 python -m vlm.detector.yolov7 --port 12184

# Wait for servers (BLIP-2 longest)
wait_port 12182 blip2itm 600 || { echo "BLIP-2 never came up"; tail -40 $LOGDIR/blip2itm.log; exit 1; }
wait_port 12181 grounding_dino 300 || { echo "GroundingDINO never came up"; tail -40 $LOGDIR/grounding_dino.log; exit 1; }
wait_port 12183 sam 180 || { echo "SAM never came up"; tail -40 $LOGDIR/sam.log; exit 1; }
wait_port 12184 yolov7 180 || { echo "YOLOv7 never came up"; tail -40 $LOGDIR/yolov7.log; exit 1; }
echo "[$(date -Is)] all 4 VLM servers ready"

# 3a. RViz first so it's ready when the algorithm starts publishing
start_bg rviz roslaunch exploration_manager rviz.launch
sleep 5

# 3b. roslaunch exploration_manager exploration.launch
start_bg roslaunch_explor roslaunch exploration_manager exploration.launch
sleep 10

# 3c. room_seg_node (TopoRoom-Nav Phase 2 — watershed room segmentation)
start_bg room_seg python "$APEX"/room_seg_node/room_seg_node.py
sleep 2

# 4. habitat_evaluation.py — loop over a range of episodes (NUM_EPISODES env var)
NUM_EPISODES=${NUM_EPISODES:-1}
START_EPI=${START_EPI:-0}
EVAL_RC=0
SUMMARY="$LOGDIR/episode_summary.txt"
echo "episode,success,spl,soft_spl,dtg,steps" > "$SUMMARY"
for i in $(seq 0 $((NUM_EPISODES - 1))); do
    EID=$((START_EPI + i))
    echo
    echo "[$(date -Is)] ============ episode $EID ($((i+1))/$NUM_EPISODES) ============"
    EPI_LOG="$LOGDIR/habitat_evaluation_epi${EID}.log"
    timeout 900 python habitat_evaluation.py --dataset hm3dv2 test_epi_num=$EID \
        > "$EPI_LOG" 2>&1
    RC=$?
    [ $RC -ne 0 ] && EVAL_RC=$RC
    # parse final metrics
    SUCC=$(grep "Average Success" "$EPI_LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' %')
    SPL=$(grep "Average SPL" "$EPI_LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' %')
    SSPL=$(grep "Average Soft SPL" "$EPI_LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' %')
    DTG=$(grep "Average Distance to Goal" "$EPI_LOG" | tail -1 | awk -F'|' '{print $3}' | tr -d ' ')
    STEPS=$(grep -c "^--------------Step:" "$EPI_LOG")
    echo "$EID,$SUCC,$SPL,$SSPL,$DTG,$STEPS" >> "$SUMMARY"
    echo "[$(date -Is)] epi $EID rc=$RC: succ=${SUCC}% spl=${SPL}% sspl=${SSPL}% dtg=${DTG} steps=${STEPS}"
done
echo
echo "[$(date -Is)] ============ summary ============"
column -t -s, "$SUMMARY"

echo
echo "[$(date -Is)] e2e_run.sh DONE (eval_rc=$EVAL_RC)"
touch "$REPO/e2e.done"
exit $EVAL_RC
