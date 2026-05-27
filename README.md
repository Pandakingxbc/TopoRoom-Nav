<div align="center">

# TopoRoom-Nav
### Room-Aware Bayesian Value Map for Zero-Shot Object Goal Navigation

[![License](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Base](https://img.shields.io/badge/built%20on-ApexNav-orange)](https://github.com/Robotics-STAR-Lab/ApexNav)
[![Habitat](https://img.shields.io/badge/sim-Habitat--Sim%200.3.1-green)](https://github.com/facebookresearch/habitat-sim)
[![ROS](https://img.shields.io/badge/middleware-ROS%20Noetic-yellow)]()

<em>A structured-prior extension of <a href="https://github.com/Robotics-STAR-Lab/ApexNav">ApexNav</a> (RA-L 2025) for the CAC 2026 submission.</em>

</div>

---

## 1. What this is

**TopoRoom-Nav** sits on top of ApexNav's existing target-centric semantic value map and adds an *online, room-level structured prior*. Concretely, for every frontier `f` it produces

```
log Score(f) = log V_apex(f) + w_room · log RoomPrior(f) − λ · d(f)
```

where `V_apex` is ApexNav's adaptive fusion of BLIP-2 ITM and detection confidence, and

```
RoomPrior(r, t) = Σ_c  P(t | c) · P(c | O_r)
```

is the total-probability decomposition over latent room types `c`. `P(t | c)` is an offline DeepSeek-generated co-occurrence table (Phase 1); `P(c | O_r)` is the per-room type distribution returned by DeepSeek conditioned on the multi-class objects observed inside that room (Phase 3–4).

The result is a one-formula global score that subsumes ApexNav's exploit/explore mode-switch with a soft Bayesian re-weighting tied to actual room semantics.

> Status: **early-research prototype, CAC 2026 submission in progress.** The 5-episode HM3D-v2 smoke test (`mean SR 100% / SPL 72.71%`) demonstrates the full pipeline runs end-to-end; `w_room` and the rest of `§7` ablations are not yet swept.

## 2. Pipeline overview

```
        Habitat-Sim                ApexNav (C++)                  TopoRoom-Nav additions
  ┌──────────────────┐    ┌────────────────────────────┐    ┌─────────────────────────────┐
  │  RGB-D + odom    │──▶ │  /grid_map/{free,occ,...}  │──▶ │  watershed room seg         │
  │  object_category │    │  /grid_map/value_map (Apex)│    │  /room_seg/{grid, cloud,    │
  │                  │    │                            │    │     centroids, markers}     │
  └──────────────────┘    │                            │    │                             │
                          │  exploration_manager       │    │  GroundingDINO 40-class     │
                          │  ┌──────────────────────┐  │    │  multi-class detection →    │
                          │  │ getSortedSemantic    │  │    │  per-room object bag        │
                          │  │   Frontiers          │  │    │                             │
                          │  │   V *= RP^w_room  ◀─┼──┼────│  DeepSeek room classify     │
                          │  └──────────────────────┘  │    │  → P(c | O_r)               │
                          │                            │    │                             │
                          │                            │    │  cooccur_table_hm3d.json    │
                          │                            │    │  → P(t | c)                 │
                          │                            │    │                             │
                          │                            │ ◀──│  RoomPrior(r,t) projected   │
                          └────────────────────────────┘    │  /room_seg/room_prior_grid  │
                                                            └─────────────────────────────┘
```

## 3. What is new versus ApexNav

| Module | ApexNav | TopoRoom-Nav |
|---|---|---|
| BLIP-2 ITM semantic value | ✓ kept | ✓ kept |
| Detection-confidence value | ✓ kept | ✓ kept |
| Adaptive α fusion | ✓ kept | ✓ kept |
| Watershed room segmentation | — | **new** (RATE-Nav-style, online) |
| Multi-class household detection | target only | **40-class household vocab** |
| Per-room object bag | — | **new** |
| LLM room classifier `P(c | O_r)` | — | **new** (DeepSeek) |
| Offline cooccur table `P(t | c)` | — | **new** (DeepSeek, 6×8 / 21×8) |
| RoomPrior projected to grid | — | **new** (`/room_seg/room_prior_grid`) |
| Frontier scoring | exploit/explore mode-switch | **unified log-linear**: V_apex · RP^w_room |

`hybridExplorePolicy` is unchanged structurally; the change is a one-line multiplier inside `getSortedSemanticFrontiers`, gated by ROS params `toporoom/{use_room_prior, w_room, rp_eps}`. When the prior grid hasn't arrived (or the frontier is in unclassified territory) the multiplier collapses to 1 and ApexNav baseline behaviour is preserved.

## 4. Quick start

```bash
# 1.  Conda env (Python 3.9 + habitat-sim 0.3.1, mirrors ApexNav's recipe)
conda env create -f toporoom_nav_environment.yaml -y
conda activate toporoom_nav

# 2.  PyTorch (CUDA 12.1 wheel)
pip install --no-cache-dir torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
    --index-url https://download.pytorch.org/whl/cu121

# 3.  Habitat-lab v0.3.1 (sibling clone)
git clone --depth 1 --branch v0.3.1 https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
pip install -e ../habitat-lab/habitat-lab
pip install -e ../habitat-lab/habitat-baselines

# 4.  Lavis + remaining deps + this package
pip install "spacy==3.7.5" "thinc==8.2.5"      # sidestep yanked thinc 8.3.12 trap
pip install salesforce-lavis==1.0.2
pip install -e .

# 5.  External detector source trees expected by ApexNav servers
git clone https://github.com/IDEA-Research/GroundingDINO.git
git clone https://github.com/WongKinYiu/yolov7.git

# 6.  catkin workspace
source /opt/ros/noetic/setup.bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

For datasets and detector weights see the original [ApexNav DATASETS section](https://github.com/Robotics-STAR-Lab/ApexNav#-datasets-download).

### Run an episode (one-shot)

```bash
export DEEPSEEK_API_KEY=sk-...    # for LLM room classification + cooccur regeneration
bash scripts/e2e_run.sh           # roscore + 4 VLM servers + RViz + room_seg + habitat eval
```

`scripts/e2e_run.sh` accepts `NUM_EPISODES=5 START_EPI=0` for batched test runs and writes `e2e_logs/episode_summary.txt`.

### Regenerate the co-occurrence table

```bash
python tools/p1_gen_cooccur_table.py        # hits DeepSeek; writes llm/answers/cooccur_table_{hm3d,mp3d}.json
```

### Validate watershed offline (no ROS)

```bash
python tools/p0_room_seg_validation.py      # 4-panel PNGs in tools/p0_outputs/
```

## 5. Repository layout (new bits in bold)

```
TopoRoom-Nav/
├── habitat_evaluation.py             # ApexNav evaluator + publishes /topo_room/target_name
├── toporoom_nav_environment.yaml     # conda env (renamed from apexnav_environment.yaml)
├── pyproject.toml                    # editable pkg (renamed project)
├── llm/
│   ├── answers/cooccur_table_hm3d.json     ★ Phase 1
│   ├── answers/cooccur_table_mp3d.json     ★ Phase 1
│   └── client/deepseek_answer.py           # reads DEEPSEEK_API_KEY from env
├── room_seg_node/                          ★ Phase 2/3/4 (new)
│   └── room_seg_node.py                    # watershed + multi-class + LLM classify + RoomPrior
├── tools/                                  ★ offline utilities (new)
│   ├── room_seg_lib.py                     # shared watershed core
│   ├── p0_room_seg_validation.py           # navmesh smoke test
│   ├── p1_gen_cooccur_table.py             # DeepSeek cooccur builder
│   ├── p0_outputs/                         # 4-panel validation PNGs
│   └── p1_outputs/                         # LaTeX cooccur tables
├── scripts/                                ★ end-to-end runners (new)
│   ├── e2e_run.sh                          # ROS + VLMs + RViz + room_seg + habitat eval
│   └── install_pipeline.sh                 # one-shot env build (PyTorch, habitat, lavis, apexnav)
├── src/planner/
│   ├── plan_env/                           # ApexNav grid/value/object maps (unchanged)
│   └── exploration_manager/
│       ├── include/.../exploration_manager.h  ★ +room-prior subscriber, params
│       ├── src/exploration_manager.cpp        ★ value *= RoomPrior^w_room
│       ├── launch/{rviz,exploration,...}.launch  (rviz.launch name preserved)
│       └── config/TopoRoom-Nav{,_Traj}.rviz  ★ renamed, RoomSeg group added
└── vlm/, basic_utils/, ...                 # ApexNav pieces, untouched
```

## 6. License and credits

This work is released under **GPL-3.0**, inherited from ApexNav. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the full attribution chain.

```bibtex
@misc{toporoomnav2026,
  title  = {TopoRoom-Nav: Room-Aware Bayesian Value Map for Zero-Shot Object Goal Navigation},
  author = {Pandakingxbc},
  year   = {2026},
  note   = {Built on ApexNav (Zhang et al., RA-L 2025). CAC 2026 submission in progress.}
}

@ARTICLE{zhang2025apexnav,
  author  = {Zhang, Mingjie and Du, Yuheng and Wu, Chengkai and Zhou, Jinni and Qi, Zhenchao and Ma, Jun and Zhou, Boyu},
  journal = {IEEE Robotics and Automation Letters},
  title   = {ApexNAV: An Adaptive Exploration Strategy for Zero-Shot Object Navigation With Target-Centric Semantic Fusion},
  year    = {2025},
  doi     = {10.1109/LRA.2025.3606388}
}
```

We also gratefully reuse:

- [VLFM](https://github.com/bdaiinstitute/vlfm) — vision-language frontier maps
- [FUEL](https://github.com/HKUST-Aerial-Robotics/FUEL) — TSP frontier exploration
- [RATE-Nav](https://arxiv.org/abs/2506.02354) — watershed room segmentation inspiration
- [Habitat-Sim / Habitat-Lab](https://github.com/facebookresearch/habitat-sim) — simulator
- [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [BLIP-2 / LAVIS](https://github.com/salesforce/LAVIS), [YOLOv7](https://github.com/WongKinYiu/yolov7) — perception backbones
- [DeepSeek-V3](https://api.deepseek.com) — LLM provider for room classification and cooccur generation
