#!/usr/bin/env bash
# TopoRoom-Nav env install + smoke test (chained).
# Idempotent-ish: each step is guarded so reruns are cheap.
#
# Env vars:
#   CONDA_ENV     target conda env name (default toporoom_nav)
#   CONDA_BASE    conda installation root (default $HOME/miniconda3)
#   HABLAB        path to a habitat-lab v0.3.1 source clone (default ../habitat-lab)
#   LOG           log file (default $REPO/install.log)

set -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOG="${LOG:-$REPO/install.log}"
exec > >(tee -a "$LOG") 2>&1
echo
echo "=========================================="
echo "[$(date -Is)] install_pipeline.sh START (repo=$REPO)"
echo "=========================================="

# 1. Wait for any concurrent PyTorch install (e.g. a previous step backgrounded).
echo "[$(date -Is)] waiting for any running pip torch install to finish..."
for i in $(seq 1 360); do  # up to 60min
    if ! pgrep -af "pip install.*torch==2.5.0" > /dev/null; then break; fi
    sleep 10
done
echo "[$(date -Is)] pytorch install process is no longer running (or never was)."

# 2. Activate env.
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-toporoom_nav}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" || { echo "ERR: cannot activate $CONDA_ENV"; exit 1; }
echo "[$(date -Is)] active python: $(which python)"
python -c "import sys; print('python', sys.version)"

# Verify torch installed.
if ! python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1; then
    echo "[$(date -Is)] torch import failed -> retry install"
    pip install --no-cache-dir torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
        --index-url https://download.pytorch.org/whl/cu121 || exit 1
fi

# 3. Install habitat-lab and habitat-baselines (editable, source tree).
HABLAB="${HABLAB:-$REPO/../habitat-lab}"
if ! python -c "import habitat; print('habitat', habitat.__version__)" 2>/dev/null; then
    echo "[$(date -Is)] installing habitat-lab from $HABLAB ..."
    pip install --no-cache-dir -e "$HABLAB/habitat-lab" || { echo "ERR: habitat-lab install"; exit 1; }
else
    echo "[$(date -Is)] habitat already importable, skipping habitat-lab install"
fi

if ! python -c "import habitat_baselines" 2>/dev/null; then
    echo "[$(date -Is)] installing habitat-baselines ..."
    pip install --no-cache-dir -e "$HABLAB/habitat-baselines" || { echo "ERR: habitat-baselines install"; exit 1; }
else
    echo "[$(date -Is)] habitat_baselines already importable"
fi

# 4. salesforce-lavis (for BLIP-2 ITM). Heavy deps; do NOT auto-download weights yet.
if ! python -c "import lavis" 2>/dev/null; then
    echo "[$(date -Is)] installing salesforce-lavis==1.0.2 ..."
    pip install --no-cache-dir salesforce-lavis==1.0.2 || { echo "ERR: salesforce-lavis"; exit 1; }
else
    echo "[$(date -Is)] lavis already importable"
fi

# Re-pin numpy/numba per README (lavis tends to upgrade numpy)
pip install --no-cache-dir "numpy==1.23.5" "numba==0.60.0" --force-reinstall --no-deps || true

# 5. Install ApexNav itself (editable). pyproject pulls MobileSAM + GroundingDINO from github.
APEX=$REPO
cd "$APEX"
if ! python -c "import apexnav" 2>/dev/null && ! python -c "import ApexNav" 2>/dev/null; then
    echo "[$(date -Is)] pip install -e . in $APEX ..."
    pip install --no-cache-dir -e . || { echo "ERR: pip install -e ApexNav (will retry without MobileSAM/GroundingDINO sources)"; }
fi

# Re-pin numpy/numba again after ApexNav install
pip install --no-cache-dir "numpy==1.23.5" "numba==0.60.0" --force-reinstall --no-deps || true

# 6. Build catkin workspace (ROS Noetic is already on the system)
echo "[$(date -Is)] catkin_make in $APEX ..."
source /opt/ros/noetic/setup.bash
cd "$APEX"
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 > "$APEX"/catkin_make.log 2>&1
CATKIN_RC=$?
echo "[$(date -Is)] catkin_make exit=$CATKIN_RC (full log: $APEX/catkin_make.log)"

# 7. Smoke test: imports + data paths
echo "[$(date -Is)] running smoke test..."
cd "$APEX"
python - <<'PY' > "$APEX"/smoke_test.log 2>&1
import sys, os, importlib, traceback
results = {}
mods = ["torch","torchvision","habitat","habitat_baselines","habitat_sim",
        "numpy","numba","lavis","cv2","groundingdino","mobile_sam",
        "ultralytics","transformers","timm","open3d","rospy"]
for m in mods:
    try:
        x = importlib.import_module(m)
        v = getattr(x, "__version__", "?")
        results[m] = ("OK", v)
    except Exception as e:
        results[m] = ("FAIL", repr(e)[:200])

print("=== module imports ===")
for k,(s,v) in results.items():
    print(f"{s:4s}  {k:20s} {v}")

print("\n=== data symlinks ===")
data = "$REPO/data"
for p in ["scene_datasets/hm3d/val","scene_datasets/mp3d",
         "datasets/objectnav/hm3d/v2/val","datasets/objectnav/mp3d/v1/val",
         "groundingdino_swint_ogc.pth","mobile_sam.pt","yolov7-e6e.pt"]:
    full = os.path.join(data,p)
    print(f"{'OK ' if os.path.exists(full) else 'MISS'}  {full}")

print("\n=== torch CUDA ===")
try:
    import torch
    print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available(),
          "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
except Exception as e:
    print("torch err", e)

print("\n=== habitat-sim quick check ===")
try:
    import habitat_sim
    print("habitat_sim", habitat_sim.__version__)
except Exception as e:
    print("habitat_sim err", e)

print("\nDONE")
PY
echo "[$(date -Is)] smoke test log: $APEX/smoke_test.log"
tail -60 "$APEX"/smoke_test.log

# 8. Disk + done marker
echo
echo "[$(date -Is)] final disk usage:"
df -h "$HOME"
echo "[$(date -Is)] install_pipeline.sh DONE"
touch "$REPO/install.done"
