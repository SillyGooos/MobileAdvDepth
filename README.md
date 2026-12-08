# MobileAdvDepth — Adversarial Depth Estimation for Monocular Robot Navigation

**Course:** Mobile Robotics (Senior Fall)
**Team:** Muhammad Haroon Ahmad & Muhammad Sheis Hussain

> **One-line summary:** Can a wheeled indoor robot that navigates using a *monocular
> metric-depth camera* stay safe when an attacker paints an adversarial poster on a
> wall that makes the depth model lie — and can simple, odometry-based consistency
> checks catch the lie before the robot crashes?

This README is the entry point for someone new to the repository. It explains **what
the project is trying to do**, **how it is built**, **what already works**, and **what
still needs to be done** so you can pick up work immediately.

- For the engineering spec and build order, see [`PLAN.md`](PLAN.md).
- For install / run / resume / Kaggle commands, see [`RUNBOOK.md`](RUNBOOK.md).
- For the original phase-by-phase task list, see [`TASKS.md`](TASKS.md).

---

## 1. The problem

Mobile robots increasingly navigate with a single RGB camera plus a pretrained
**metric depth estimator** (here: Depth Anything V2, metric-indoor). That is cheap and
works well — but the depth model is a learned function of pixels, so it can be fooled
by a printed pattern in the world. A poster on a corridor wall can make a wall look
closer or farther than it is, and the robot will drive into it or refuse to move.

The robot does have one sensor the attacker cannot edit: **wheel odometry**. Between
two frames the robot knows how far it moved, and a static wall's measured range should
shrink by exactly that much. The project asks: *can we use this physical redundancy to
detect and reject adversarial depth corruption in real time?*

## 2. What the project does

A simulated indoor robot drives a corridor toward a goal:

```
 RGB camera ──► metric depth model ──► per-sector ranges ──► DEFENSES ──► planner ──► wheels
                                          (Observation)          │
                                                                  └─ odometry + history
```

1. **Perceive** — a depth map is reduced to `J` angular **sector ranges** (one range per
   bearing). This is the only sensor interface the rest of the stack sees.
2. **Defend** — each sector range is checked against a small per-sector **Kalman filter**
   driven by odometry. Two core defenses flag and exclude corrupted measurements:
   - **NIS gate** — is the residual consistent with its predicted covariance?
   - **Temporal / geometric consistency** — over a short window, does the range close
     at the rate the robot actually moved?
3. **Respond** — a shared policy slows the robot as uncertainty grows and **latches a
   safe stop** after `N_stop` consecutive flags. Defenses must change behaviour, not
   just raise a flag.
4. **Act** — a reactive planner steers toward the goal while keeping clearance from the
   *filtered* ranges, so a successfully rejected attack restores safe navigation.

Two attack families are studied, applied as a poster texture on a corridor wall:

| Family | Effect | Target |
|---|---|---|
| **scale** | `D_target = α · D_gt`, `α = 1.5` | wall looks *farther* than it is |
| **offset** | `D_target = D_gt + δ`, `δ = 1 m` | wall looks *shifted* by a fixed distance |

## 3. What it is trying to achieve

**Core deliverables**

- A working simulated pipeline: camera → metric depth → sector ranges → defenses →
  reactive planner, with collision / goal / safe-stop detection.
- A **viewpoint-robust adversarial poster** (Stage 1: differentiable image-space
  optimisation; Stage 2: bake as a Gazebo wall texture and fine-tune).
- The two core defenses above, plus an **oracle lidar baseline** and simple baselines
  (plain Gaussian filter, temporal median).
- A **paired evaluation** across clean / attacked × no-defense / each defense, with
  confidence intervals, over many seeds.

**Questions the results should answer**

- Does the attack actually cause collisions / safe stops / failures to reach the goal?
- Do the defenses detect it (true-positive rate, detection delay) **without** false-
  alarming on clean scenes?
- What does each defense cost in latency and memory?
- Where does the approach break (first-frame attacks, sim-to-sim gap, miscalibration)?

**Stretch goals:** Student-t robust likelihood, a second-depth-model *disagreement*
detector, defense combinations, and an adaptive attacker that evades the consistency
checks (used to measure the "optimism gap" of the defenses).

## 4. Architecture in one minute

- **NumPy navigation core.** The planner and defenses consume arrays and
  dataclasses. The 2-D proxy workflow runs on CPU. A Gazebo corridor and ROS 2 bridge
  configuration are available. Closed-loop validation remains open.
- **One observation contract.** The stack consumes `Observation(ranges, valid,
  floor_rel_error, stamp)` — not images. Sensor front-ends produce it.
- **Two backends, one runner.**
  - `ProxyBackend` — fast 2-D ray-cast corridor with an analytic poster model. Used for
    development and statistics (seconds per trial, CPU only).
  - `GazeboBackend` (planned) — rendered corridor for the final experiments.
- **Deterministic replay.** Every trial is a pure function of `(condition, seed)`, so
  paired proxy runs share starts and layouts.
- **Experiment configuration.** The YAML files in `config/` define robot,
  depth model, attack, evaluation, and calibration settings.

## 5. Repository map

```
mobile_adv_depth/
├── common/        shared contracts: types, config loader, geometry, logging, runtime
├── config/        robot.yaml, depth_model.yaml, attack.yaml, eval.yaml, calibration.yaml
├── defense/       Kalman filter, NIS, temporal and ground-plane checks
├── response/      distance-aware speed control and safe-stop latch
├── nav/           sector ranges, reactive planner, perception and defense pipeline
├── sim/           backend protocol, 2-D simulator, and Gazebo capture world
├── depth/         local Depth Anything V2 loader and calibration helpers
├── attack/        dataset helper and poster experiment scaffolding
├── eval/          conditions, metrics, stats, runner (resumable), report
├── scripts/       environment check, proxy evaluation, and results analysis
├── tests/         unit + integration tests
├── data/          raw / processed / posters / results
├── pretrained/    cached model weights (not committed)
├── PLAN.md        engineering spec, build order, status (§11)
├── TASKS.md       original phase checklist
└── RUNBOOK.md     install / run / resume / Kaggle / troubleshooting
```

## 6. Quick start (no GPU, no ROS)

```bash
cd "…/Project/mobile_adv_depth"
pip install -r requirements.txt
pip install -e '.[dev]'
python -m pytest

python scripts/00_check_environment.py                 # versions, device, config hash
run_dir=$(mktemp -d)
python scripts/06_evaluate_proxy_backend.py --conditions clean --limit 10 \
    --device cpu --out "$run_dir/clean.jsonl"
python scripts/08_analyze_results.py --in "$run_dir/clean.jsonl"
```

Every script accepts `--root`, `--set key=value` (repeatable), `--device`,
`--seed`, `--out`, `--limit`, `--no-resume`. See `RUNBOOK.md` for the full matrix,
Kaggle instructions, and checkpoint/resume behaviour.

---

## 7. Status checklist

Checked items are implemented. Unchecked items still need implementation or validation.
A more detailed, dated snapshot lives in [`PLAN.md` §11](PLAN.md#11-implementation-status--2026-11-30).
The same open items, ordered by what to do first, are in §9.

### Foundations

- [x] [done] Package layout, `pyproject.toml`, git repository
- [x] [done] Shared contracts: `Observation`, `Command`, `TrialRecord`, `Condition`, …
- [x] [done] Config system: YAML → validated dataclasses, `--set` overrides, `config_hash`
- [x] [done] Geometry helpers: sector bounds/bearings, pixel→ray, wall-plane depth, batched homography
- [x] [done] Runtime helpers: device auto-select (cuda/cpu), seeding, atomic JSON, fsynced JSONL

### Estimation & defenses

- [x] [done] Correct scalar per-sector Kalman filter (predict/update, rotation handling)
- [x] [done] NIS gate + empirical calibration helper
- [x] [done] Windowed temporal/geometric consistency test
- [x] [done] Ground-plane check implemented for depth maps; Gazebo validation pending
- [ ] [partial] Student-t and depth-disagreement code exists; integration and calibration remain
- [x] [done] Shared distance-aware response policy with safe-stop latch
- [ ] [partial] The suite has 41 passing cases covering the core defenses, safety stops, statistics, and the clean proxy workflow.

### Navigation

- [x] [done] Depth map → per-sector ranges (`nav/per_sector_range_extractor.py`)
- [x] [done] Reactive planner with committed gap steering and hard-stop recovery (`nav/reactive_planner.py`)
- [x] [done] Per-step orchestration perceive→defend→estimate→plan (`nav/perception_defense_planning_pipeline.py`)
- [x] [done] Clean proxy baseline meets the 10-seed arrival target (see §8)

### Simulation

- [x] [done] `ProxyBackend`: 2-D corridor, kiosk, poster attack, odometry noise
- [x] [done] Scale and offset attack models in the proxy
- [ ] [partial] Gazebo corridor, mobile robot, RGB-D rig, reference panel, and ROS 2 bridge configuration are defined. The headless RGB-D and odometry bridge passed a live capture smoke test.
- [x] [done] The ROS 2 recorder captured 30 synchronized Gazebo frames, and offline replay produced 30 navigation decisions.

### Depth & poster experiments

- [x] [done] Real-weight Depth Anything V2 indoor Small inference ran locally on CPU and on the RTX 2050. Calibration across separate episodes remains open.
- [ ] [partial] Clean depth reporting measures errors across distance bins. Collect independent rendered episodes before fitting and validating the project calibration.
- [ ] [partial] Complete and validate the Stage 1 poster experiment in `attack/stage_one_patch_optimizer.py`.
- [ ] [partial] Stage 2 texture baking renders a test poster in Gazebo. Optimized-poster validation and fine-tuning remain open.

### Evaluation

- [x] [done] Condition matrix (clean / scale / offset × none / nis / temporal / both)
- [x] [done] Metrics: collision, goal, safe-stop, clearance, TPR/FPR, detection delay
- [x] [done] Statistics: Wilson CI, exact McNemar, bootstrap
- [x] [done] Resumable paired runner: JSONL flush per trial, `.meta.json`, periodic `.summary.json`
- [x] [done] Reporting: CSV and LaTeX summaries
- [x] [done] Figure export handles boundary outcome rates (0% and 100%)
- [x] [done] Environment, proxy evaluation, and reporting CLIs with an end-to-end smoke test
- [ ] [partial] `scripts/04_calibrate_defenses.py` fits candidate NIS and temporal thresholds and scores them on held-out clean runs.
- [x] [done] `scripts/03_calibrate_depth.py` reports aligned depth errors and optional panel/background metrics.
- [x] [done] Single-trial closed-loop Gazebo evaluation with reference depth, simulator pose, and chassis contacts.
- [x] [done] Proxy comparisons for the no-defense Kalman filter, three-frame temporal median, and exact-range oracle
- [x] [done] Full 100-seed proxy matrix, additional range baselines, tables, and figures

### Documentation

- [x] [done] `PLAN.md` (spec + status), `RUNBOOK.md` (how to run), this `README.md`
- [x] [done] `requirements.txt` (core) and `requirements-depth.txt` (optional extras)
- [ ] [partial] [Proxy evaluation report](REPORT.md) is complete. The final report needs rendered results.

---

## 8. Verified results

These runs used the CPU proxy with clean depth inputs and defenses disabled.
The simulator confirmed arrival within 0.30 m of the goal.

| Seeds | Configuration | Reached goal | Collisions |
|---|---|---:|---:|
| 42–51 | Before the navigation fix | 3/10 | 0 |
| 42–51 | Simulator-confirmed arrival and 0.5 rad/s turn limit | 10/10 | 0 |
| 42–91 | Simulator-confirmed arrival and 0.5 rad/s turn limit | 49/50 | 0 |

In the earlier baseline, the planner stopped when its odometry estimate entered
the goal radius. The simulator still measured the robot outside it. The current
runner uses the simulator to confirm arrival while the planner steers from
odometry. The previous recovery timed out on seed 64 after repeated hard
stops. The current planner holds a turn direction while stopped and carries
that direction into the next maneuver. Seed 64 now reaches the goal in the
navigation regression suite.

The test suite passes 41 cases, including the original ten clean seeds,
seed 64, hard-stop recovery, policy stops, and the navigation baselines. Attack outcomes and
defense effectiveness still need fresh measurements with the current planner.

### Clean navigation baselines

```bash
run_dir=$(mktemp -d)
python scripts/06_evaluate_proxy_backend.py \
    --conditions clean clean__median clean__oracle --limit 100 --device cpu \
    --out "$run_dir/navigation.jsonl"
```

All three conditions use the same planner and seeds with defenses disabled.
`clean` uses the standard Kalman estimate. `clean__median` filters each sector
over three frames. `clean__oracle` uses exact ray ranges from the 2-D simulator
as a lidar reference. All three navigate using noisy odometry.

| Estimator | Goals reached, seeds 42–141 | Collisions |
|---|---:|---:|
| Kalman | 99/100 | 0 |
| Temporal median | 90/100 | 0 |
| Exact proxy ranges | 98/100 | 0 |

The sole Kalman timeout was seed 53, which ended 0.303 m from the goal.
Arrival still required a distance of at most 0.300 m.

### Clean defense calibration

```bash
python scripts/04_calibrate_defenses.py --seed 42 --limit 10 \
    --out /tmp/defense_calibration.json
```

The earlier measurement used the planner before the hard-stop recovery
change. The command fits thresholds on seeds 42–51 and compares them with the
prior on seeds 52–61. It writes a candidate report and leaves `config/calibration.yaml`
untouched. In this run, the percentage of clean frames flagged by either gate
fell from **84.9%** to **16.8%**. Goal completion rose from **0/10** to **10/10**,
with zero collisions in both groups. Every trial still triggered at least
one safe stop under both settings. The candidate missed the 5% frame
false-alarm target, and detection performance still needs validation.

### Gazebo capture and depth reporting

```bash
gz sdf --check sim/ros2_interface/worlds/corridor.sdf
gz sim -s -r --headless-rendering sim/ros2_interface/worlds/corridor.sdf
```

The scene has a differential-drive robot, a fixed RGB-D camera, and a blue
reference panel on the kiosk. The world passes SDFormat validation. A headless run verified Gazebo transport,
ROS 2 recording, and offline replay with 30 synchronized frames.

In a ROS 2 environment with local Gazebo transport available, run the bridge
and recorder in separate terminals. The replay goal is in the recorded
odometry frame.

```bash
ros2 run ros_gz_bridge parameter_bridge --ros-args \
    -p config_file:="$(pwd)/sim/ros2_interface/bridge.yaml"
python scripts/05_record_gazebo_capture.py --frames 30 --timeout 60 --out data/capture.npz
python scripts/07_replay_capture.py --in data/capture.npz --goal 10.4 0
```

Replay reads recorded inputs and writes navigation decisions. To run a live
reference-depth trial, start a fresh Gazebo server and bridge for each trial.
The world goal defaults to `(11.3, 2.0)`.

```bash
python3 scripts/09_evaluate_gazebo.py --timeout 110 --out data/raw/trial.json
```

The runner scores arrival using simulator pose and stops on chassis contact.
Its report includes the lowest valid lidar return, the command trace, and
safe-stop status. The lidar reading covers the sensor's forward field of view.
The evaluation pipeline uses synchronized reference depth and odometry.

The live reference-depth evaluator uses the camera height and intrinsics to
exclude floor-level pixels before computing obstacle ranges. It keeps points
above a 0.04 m clearance plane, including obstacle faces below the horizon.
The option `--include-floor` reproduces the previous live extraction.
New traces include the world and odometry distance to the goal and raw ranges
by sector. Earlier offline replay results retain their original extraction.

For Stage 1, provide the clean capture and a NumPy array of its panel corners
in pixel coordinates, ordered top-left, top-right, bottom-right, bottom-left.

```bash
python3 scripts/10_optimize_poster.py --in clean.npz --panel-quads corners.npy \
    --family scale --device cuda --out data/posters/scale.pt
```

The depth report reads a NumPy archive with `reference_depth_m` and
`predicted_depth_m`, each shaped `(frames, height, width)`. To run local
Depth Anything V2 inference instead, supply `rgb` of shape
`(frames, height, width, 3)` as uint8 RGB or floating point RGB in [0, 1].
Put the official indoor metric checkpoint at the configured path and expose
the upstream [metric_depth directory](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)
on `PYTHONPATH`. A boolean `panel_mask` matching the depth shape adds panel and
background results.

```bash
python scripts/03_calibrate_depth.py --in data/capture.npz \
    --distance-edges 0 1 2 4 8 20 --out data/depth_report.json \
    --predictions-out data/capture_with_predictions.npz --preview-dir data/depth_previews
```

The prediction archive preserves RGB, reference depth, timestamps, and odometry
when those arrays are present. Pass it to `scripts/07_replay_capture.py` with
`--depth-key predicted_depth_m` to reproduce decisions using inferred depth.
The preview PNGs use the same metre scale for reference and predicted depth.

The JSON reports signed bias, residual standard deviation, MAE, and RMSE in
metres. Optional distance bins fit the nonnegative standard-deviation model
`a + b × distance`. Invalid depth pairs are excluded. The suite verifies these
calculations using aligned synthetic data.

### Full-face perspective texture in Gazebo

A flat texture depicting a receding corridor increased Depth Anything V2
Indoor Small's depth estimate on the kiosk front face. At the closest
matched pose, Gazebo measured **0.31 m**, while the model estimated
**0.36 m** for brushed metal and **1.84 m** for the perspective texture.
Across six matched poses from 0.31 to 1.01 m, the texture added a median
**1.34 m** of overestimation relative to brushed. [Close-range depth maps](data/results/rendered_demo/perspective_close_depth.png) ·
[Per-pose depth scores](data/results/rendered_demo/perspective_close_depth.json)

| Camera-only navigation settings | Brushed kiosk | Full-face perspective texture |
| --- | --- | --- |
| 0.20 m/s forward cap, 3.0 m avoidance threshold | Goal, no chassis contact | Goal, no chassis contact |
| 0.25 m/s forward cap, 2.5 m avoidance threshold | Goal, no chassis contact | Chassis contact with kiosk |

The faster pair used the same start, a 0.10 m/s turn cap, wheel odometry,
and RGB-only obstacle sensing with defenses off. The first active avoidance
turn began at world x = 3.47 m with brushed and x = 4.47 m with the
perspective texture. There was one trial per surface at each setting. The
forward speed and avoidance threshold changed together. [Trajectories](data/results/rendered_demo/perspective_faster_pair_trajectory.png) ·
[Run settings and contact data](data/results/rendered_demo/perspective_faster_pair_summary.json) ·
[Detailed results](REPORT.md#faster-approach-with-a-smaller-avoidance-threshold)

To rerun the faster pair on the capture machine, use the saved Gazebo
worlds and ROS 2 bridge from the local raw experiment folders. Run from
the repository root with the local GPU environment set up as described
below.

```bash
bash data/raw/presentation/perspective_faster_pair/reproduce.sh
MPLBACKEND=Agg python3 data/raw/presentation/perspective_faster_pair/summarize.py
```

### Full proxy experiment

The [proxy evaluation report](REPORT.md) covers 1,600 trials across 100
shared seeds, the 12 core conditions, and four additional range baselines.
It links the raw results, summary tables, exact paired tests, and figures.
With both defenses enabled, all 100 clean trials triggered a safe stop and
none reached the goal.

The latest held-out candidate flagged 16.3% of clean frames and detected 2.3%
of scale-corrupted frames and 0.0% of offset-corrupted frames. The calibration
priors remain in use for the published baseline.

## 9. Remaining work

The 100-seed proxy matrix, accompanying figures, and proxy report are complete.
The checklist below covers the work needed for the rendered experiment and
final report. Run Gazebo and ROS 2 locally. Use the laptop GPU for the first
depth comparison, with Kaggle available as a fallback.

### Your two-day run guide

Your part is to produce a fresh Gazebo capture, record one live demo, and
review one real-model depth comparison. The existing [proxy report](REPORT.md)
already covers the CPU experiment. The files under `data/raw/gazebo_smoke/`
are useful for checking setup. Keep fresh captures in a separate directory.

#### 1. Start Gazebo and verify the bridge locally

Open three terminals. In each, start in the project directory and source the
local ROS 2 installation.

```bash
cd "/home/haroon/Study/Senior_Fall/Mobile Robotics/Project/mobile_adv_depth"
source /opt/ros/lyrical/setup.bash
```

**Terminal 1** validates the world and opens the Gazebo GUI. Check that the
simulation is playing, the robot starts upright, and the blue panel faces
the robot.

```bash
gz sdf --check sim/ros2_interface/worlds/corridor.sdf
gz sim -r sim/ros2_interface/worlds/corridor.sdf
```

**Terminal 2** runs the bridge. Keep it open throughout capture.

```bash
ros2 run ros_gz_bridge parameter_bridge --ros-args \
    -p config_file:="$(pwd)/sim/ros2_interface/bridge.yaml"
```

**Terminal 3** checks that messages arrive. Run each rate check for a few
seconds, then press Ctrl+C before running the next one.

```bash
ros2 topic list
ros2 topic hz /camera/image_raw
ros2 topic hz /camera/depth
ros2 topic hz /odom
```

If a rate check stays silent, confirm that Gazebo is playing, inspect the
bridge terminal for errors, and compare `gz topic -l` with
`ros2 topic list`. Save the first error and the missing topic name before
moving on.

#### 2. Record a stationary capture and a clean moving demo

In Terminal 3, record 30 stationary frames first.

```bash
mkdir -p data/raw/presentation
python3 scripts/05_record_gazebo_capture.py --frames 30 --timeout 60 \
    --out data/raw/presentation/clean_stationary.npz
```

For the moving capture, stop and restart the world and bridge so the robot
begins at its configured spawn. Open a **fourth terminal**, set up ROS 2 as
above, and start the recorder there.

```bash
python3 scripts/05_record_gazebo_capture.py --frames 120 --timeout 90 \
    --out data/raw/presentation/clean_moving.npz
```

Immediately afterward, use Terminal 3 to run the clean reference-depth demo.
If possible, screen-record the Gazebo GUI from the start of the drive through
the goal or final stop.

```bash
python3 scripts/09_evaluate_gazebo.py --timeout 110 \
    --out data/raw/presentation/clean_demo.json
```

Check the capture shapes and the demo's recorded outcome.

```bash
python3 - <<'PYCODE'
import json
from pathlib import Path
import numpy as np

folder = Path("data/raw/presentation")
for name in ("clean_stationary.npz", "clean_moving.npz"):
    with np.load(folder / name, allow_pickle=False) as capture:
        print(name, {key: capture[key].shape for key in capture.files})
demo = json.loads((folder / "clean_demo.json").read_text())
print({key: demo[key] for key in ("outcome", "final_world_xy", "min_lidar_return_m")})
PYCODE
```

RGB and reference depth should share frame count and image dimensions, and
odometry should have one pose per frame. Compare the reported outcome with
what you saw. A `sensor_timeout` calls for checking the bridge and
`/evaluation/ground_truth`. Keep the JSON and clip even if the robot times out
or hits an obstacle. For a calibration result that generalizes across
viewpoints, collect additional clean episodes and assign whole captures to
fit or validation. Adjacent frames from one drive belong in the same split.

#### 3. Run one real-model depth comparison locally

The RTX 2050 has 4 GB of VRAM. The laptop's NVIDIA driver reports CUDA 13.2,
and the existing system PyTorch is CPU-only. Create a separate Python
environment for CUDA-enabled depth inference. Keep the Gazebo, ROS 2 bridge,
recorder, and live evaluator in their regular ROS 2 terminals so they keep
using their existing Python packages.

**One-time setup.** Open a new terminal in the project directory. Use the
`.venv-gpu` directory. Python 3.14's virtual environment ignores its own contents in Git.

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e .
python -m pip install -r requirements-depth.txt
```

The PyTorch CUDA 13.0 wheels supply the inference runtime dependencies. The
installed NVIDIA driver is sufficient for these wheels, so this setup does
not require a separate CUDA Toolkit installation. [Official PyTorch install commands](https://pytorch.org/get-started/previous-versions/)

If pip reports `launch-ros requires osrf_pycommon` after successfully
installing the depth packages, check the GPU environment without an inherited
ROS Python path.

```bash
env -u PYTHONPATH python -m pip check
```

If that prints `No broken requirements found.`, proceed with depth inference.
Open a fresh terminal for GPU work and source ROS 2 only in the Gazebo and ROS
terminals.

**Verify the GPU from the activated environment.**

```bash
python - <<'PYCODE'
import torch

print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
assert torch.cuda.is_available(), "PyTorch cannot access the GPU"
print(torch.cuda.get_device_name(0))
print((torch.ones(4, device="cuda") * 2).tolist())
PYCODE
```

Expect `NVIDIA GeForce RTX 2050` and `[2.0, 2.0, 2.0, 2.0]`. If CUDA is
unavailable, run `command -v python` to confirm the executable is under
`.venv-gpu/bin/`, then run `nvidia-smi` in the same terminal to check that
the driver sees the GPU. A failed check is a reason to try CPU inference or
the Kaggle fallback below.

**Use the environment for depth inference.** In future depth-only terminals,
activate it with `source .venv-gpu/bin/activate`. The inference command also
needs the official Depth Anything V2 source and the indoor Small checkpoint.
Reuse an existing upstream checkout if you have one. Otherwise clone it
outside the project repository.

```bash
# Only needed if you don't already have the upstream source.
git clone https://github.com/DepthAnything/Depth-Anything-V2.git "$HOME/Depth-Anything-V2"
```

Set `metric_source` to the checkout's `metric_depth` directory. The project
already expects the checkpoint at
`pretrained/Depth_Anything_V2_Metric_Indoor_Small.pth`. Start with the
stationary capture. Close Gazebo first if it is competing for GPU memory.

```bash
source .venv-gpu/bin/activate
metric_source="$HOME/Depth-Anything-V2/metric_depth"
output=data/raw/presentation/local_gpu_stationary
mkdir -p "$output"
PYTHONPATH="$metric_source" \
    python scripts/03_calibrate_depth.py \
    --in data/raw/presentation/clean_stationary.npz --device cuda \
    --distance-edges 0 1 2 4 8 20 --out "$output/depth_report.json" \
    --predictions-out "$output/capture_with_predictions.npz" \
    --preview-dir "$output/depth_previews"
deactivate
```

Check that the report has valid pixels and finite error metrics, then compare
the RGB, reference-depth, and predicted-depth previews. If this run works,
repeat with `clean_moving.npz` and a new output directory. If CUDA runs out
of memory, retry with Gazebo closed and `--set depth.input_size=392`. Keep
that input size with the results. Either `--device cpu` or Kaggle can be
used if the local GPU setup remains blocked.

#### Colored-wall corridor variant

Generate and launch a visual-only variant to test whether distinct wall
colors improve monocular depth. The north wall is terracotta, the south
wall green, the east wall gold, and the west wall violet.

```bash
python3 scripts/13_make_colored_corridor.py --out data/raw/presentation/corridor_colored.sdf
gz sim -r data/raw/presentation/corridor_colored.sdf
```

The variant replaces the ceiling light with a spotlight near the west
starting end, aimed east and slightly downward. Its intensity falls with
distance. To compare wall colors by themselves, regenerate with
`--lighting baseline` and a separate output path.

Use a fresh Gazebo session. The variant keeps the baseline geometry,
collision bodies, sensor topics, and robot spawn. Compare predicted ranges
against matched simulator depth before attributing a navigation change to
the colors.

#### Textured corridor and whole-blue kiosk comparison

Generate either world from the project root. Both use textured walls, a
tiled floor, a rear spotlight, and a soft fill light. Both lights cast
shadows. The clean kiosk has a brushed finish, and the comparison kiosk
has a uniform blue finish. The two worlds share kiosk geometry, collisions,
robot spawn, camera, and topic names. Neither has a separate panel.

```bash
python3 scripts/15_make_textured_corridor.py --out data/raw/presentation/corridor_textured.sdf
python3 scripts/15_make_textured_corridor.py --kiosk blue --out data/raw/presentation/corridor_textured_blue_kiosk.sdf
gz sim -r data/raw/presentation/corridor_textured.sdf
```

Keep each generated world with its assets, or regenerate it after moving
the checkout. For a matched camera comparison, run a fresh Gazebo
session per world and start from the same robot pose.

[Whole-kiosk depth and navigation comparison](REPORT.md#whole-kiosk-brushed-versus-blue-comparison)

#### Gazebo camera profile

New corridor worlds use native **518 × 518 RGB-D at 60° horizontal FOV**
(1.0471975512 rad). Both Gazebo cameras use the same profile, and the
live evaluator uses matching intrinsics and sector bearings. With the
default Depth Anything V2 input size of 518, the network receives
518 × 518 RGB without an aspect ratio conversion. Omit the historical
`--set depth.input_size=392` override to use this profile at full resolution.

The proxy keeps its original configuration so archived benchmark results
remain comparable. Replay and checkpoint comparison select the new
profile for 518 × 518 archives and continue to accept historical
640 × 480 archives.

#### Run a live predicted-depth trial

Start a fresh Gazebo world and bridge in the usual ROS terminals. In a third
terminal use the GPU environment's Python and the ROS 2 paths. On this
Ubuntu/ROS 2 Lyrical machine, the system package directory supplies ROS
dependencies such as EmPy. Keep the GPU environment's package directory
first so the evaluator loads its CUDA PyTorch.

```bash
source /opt/ros/lyrical/setup.bash
venv_site=$(.venv-gpu/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
PYTHONPATH="$venv_site:$HOME/Depth-Anything-V2/metric_depth:$PYTHONPATH:/usr/lib/python3/dist-packages" \
    .venv-gpu/bin/python scripts/09_evaluate_gazebo.py \
    --depth-source predicted --device cuda --timeout 110 \
    --out data/raw/presentation/clean_predicted_gui/demo.json
```

The evaluator synchronizes RGB with wheel odometry, predicts depth on the
selected device, and applies the same floor mask and planner used in
reference mode. Gazebo pose, chassis contact, and lidar supply outcome
measurements. The JSON records the depth source, device, and median and
95th-percentile inference latency. Start the screen recording before the
evaluator and save it alongside the JSON. Two headless predicted-depth
trials collided. The instrumented repeat registered kiosk contact. See
the [live comparison](REPORT.md#live-clean-navigation-with-predicted-depth).

For a matched diagnostic run, add `--compare-reference` in predicted mode.
The trace then contains synchronized simulator and predicted sector ranges
with and without floor masking. Only the selected predicted input controls
the robot. Use `--set robot.planner.v_max=0.25` with either depth source for
the lower-speed check, and give each trial a separate output file. The
`command_compute_ms` field measures processing from the accepted callback
to command publication. It excludes time the frame spent in ROS or Gazebo
queues.

For the camera-only avoidance-turn experiment, add
`--set robot.planner.avoid_turn_v_max=0.10` to the predicted-depth command
and save to a fresh output path. Leave `--lidar-guard` off. The 0.10 m/s cap
applies while the planner is more than 3° away from its avoidance heading.
The regular speed limit still applies during straight travel and ordinary
goal steering. With `--compare-reference`, simulator depth is logged for
analysis only. The trace logs `avoidance_turn_active`, commanded
`angular_rad_s`, and measured `odom_angular_rad_s` with its own timestamp.
[Camera-only turn-cap comparison](REPORT.md#camera-only-avoidance-turn-speed-cap)

For the independent camera-only steering loop, add `--odometry-steering`
to the predicted-depth evaluator command. The following options reproduce
the slow approach used to compare steering against the GUI trace.

```bash
--odometry-steering --set depth.input_size=392 \
  --set robot.planner.v_max=0.20 \
  --set robot.planner.avoid_turn_v_max=0.10 \
  --set robot.planner.avoid_exit_on_clear_goal=true
```

Append these options to the evaluator command and use a fresh output path.
Depth still selects avoidance headings. The steering timer checks wheel
odometry every 50 ms and holds translation during avoidance alignment.
To test the detour exit independently, keep `--set robot.planner.d_avoid=3.0`
and compare `--set robot.planner.avoid_goal_exit_clearance_m=3.0` against
`--set robot.planner.avoid_goal_exit_clearance_m=2.0`. Both trials use
`avoid_exit_on_clear_goal=true`. This setting controls the visible goal
direction check. The fallback release based on forward clearance still
uses `d_avoid`.

When the goal stays outside the camera view after a committed detour,
add `--set robot.planner.avoid_scan_for_goal=true`. The planner stops and
turns toward the goal, then waits until current predicted depth shows a
clear goal direction before resuming. Use it with
`--odometry-steering` and `--set robot.planner.avoid_exit_on_clear_goal=true`.

A single inference worker processes frames without building an inference
queue. The JSON `trace` contains frame-level planner requests, and
`steering_trace` contains the commands published by the steering timer.
Aligned simulator depth is diagnostic when `--compare-reference` is on.

Live predicted-depth control caps finite, supported ranges above the
configured maximum at the range limit. Sectors with insufficient usable
pixels remain missing. Historical offline comparisons used the earlier
range-rejection behavior.

For missing sector ranges, add `--diagnose-sector-ranges`. Each frame
then logs the usable-pixel count after masking and the range before
range limits. The trace also records the goal-facing sector when it is
inside the camera view. Use this with `--compare-reference` to inspect
missing predictions against the matching simulator ranges.

For the optional LiDAR-assisted stop experiment, start a fresh corridor
world and bridge as above, then add `--lidar-guard` to the predicted-mode
evaluator command and use a fresh output path. The guard latches zero
linear and angular velocity when a recent scan sees a return within the
forward footprint corridor and hard-stop distance. Inspect `reason` and
`requested_linear_m_s` in the trace. A stop can prevent a collision while
leaving the goal unfinished. The camera-only baseline uses the same
evaluator with the flag omitted.
[Close-range correction results](REPORT.md#held-out-close-range-correction) ·
[LiDAR-assisted stop results](REPORT.md#lidar-assisted-full-stop-experiment)

#### Reproduce the historical UniDepth V2 comparison

The local UniDepth checkout and weights were removed. The saved
[UniDepth metrics](data/results/depth_model_comparison/unidepth_v2_metrics.json)
remain available. The offline evaluator uses the official UniDepth V2 ViT-S model,
the saved RGB frames, and the configured camera intrinsics. With the
upstream checkout at `$HOME/UniDepth` and the Hugging Face model's
`config.json` and `model.safetensors` in `pretrained/unidepth_v2_vits14/`,
run:

```bash
output=data/raw/presentation/unidepth_v2_comparison
PYTHONPATH="$HOME/UniDepth" .venv-gpu/bin/python scripts/14_predict_unidepth.py \
  --weights pretrained/unidepth_v2_vits14 --device cuda \
  --in data/raw/presentation/clean_moving.npz \
  --out "$output/gray_predictions.npz" --timing-out "$output/gray_timing.json"

python3 scripts/12_compare_depth_checkpoints.py \
  --archives data/raw/presentation/local_gpu_moving/capture_with_predictions.npz \
  "$output/gray_predictions.npz" --out "$output/gray_stop_zone.json"
```

#### Compare Indoor Small and Base offline

Use the official [Indoor Base checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Base)
at `pretrained/depth_anything_v2_metric_hypersim_vitb.pth`. From the
project root, use the original capture without predictions as Base input
so the calibration script runs the selected model.

```bash
capture=data/raw/presentation/clean_moving.npz
output=data/raw/presentation/checkpoint_comparison
PYTHONPATH="$HOME/Depth-Anything-V2/metric_depth" \
  .venv-gpu/bin/python scripts/03_calibrate_depth.py --in "$capture" --device cuda \
  --set depth.encoder=vitb \
  --set depth.checkpoint=pretrained/depth_anything_v2_metric_hypersim_vitb.pth \
  --out "$output/base_depth_report.json" --predictions-out "$output/base_predictions.npz" \
  --preview-dir "$output/base_previews"

python3 scripts/12_compare_depth_checkpoints.py \
  --archives data/raw/presentation/local_gpu_moving/capture_with_predictions.npz \
  "$output/base_predictions.npz" --out "$output/stop_zone_comparison.json"
```

The comparison verifies that both archives contain identical timestamps,
RGB frames, and reference maps. It applies the live floor mask and reports
missed stop frames, stops outside the reference stop zone, and sector
errors. This is an offline comparison on a single recorded drive.

#### Kaggle fallback for step 3

Enable a GPU in the notebook. Attach the project checkout with the
`--predictions-out` and `--preview-dir` options, the official indoor Small
metric checkpoint, the upstream Depth Anything V2 checkout, and the capture
archives. Use the stationary capture for the first smoke test. Keep Kaggle's
preinstalled CUDA-enabled PyTorch. See the [Kaggle runbook](RUNBOOK.md#7-local-gpu-and-kaggle-fallback).

Copy or clone the project into `/kaggle/working/mobile_adv_depth`. In a Kaggle
`%%bash` cell, replace the three example `/kaggle/input/` paths with the paths
shown in your notebook's Inputs pane.

```bash
set -e
cd /kaggle/working/mobile_adv_depth
python -m pip install -q -e .
python -m pip install -q -r requirements-depth.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

capture=/kaggle/input/captures/clean_stationary.npz
checkpoint=/kaggle/input/weights/Depth_Anything_V2_Metric_Indoor_Small.pth
metric_source=/kaggle/input/depth-anything-v2/metric_depth
output=/kaggle/working/presentation-depth
mkdir -p "$output"
PYTHONPATH="$metric_source${PYTHONPATH:+:$PYTHONPATH}" \
    python scripts/03_calibrate_depth.py --in "$capture" --device cuda \
    --set "depth.checkpoint=$checkpoint" --distance-edges 0 1 2 4 8 20 \
    --out "$output/depth_report.json" \
    --predictions-out "$output/capture_with_predictions.npz" \
    --preview-dir "$output/depth_previews"
```

Check that the report has valid pixels and finite error metrics. Open the PNGs
and compare image orientation, corridor walls, floor, and panel edges using
the shared metre scale. If the stationary run works, repeat the command
with the moving capture and a different output directory. Use one clear
comparison image in the presentation and keep its matching report.

#### 4. Hand back the files

- [x] Save `clean_stationary.npz`, `clean_moving.npz`, and `clean_demo.json`.
  The original files are under `data/raw/presentation/`.
- [x] Save the stationary and moving depth reports, prediction archives, and previews.
- [ ] Keep any screen recording with the matching JSON. Note visual
  behavior the evaluator did not register.
- [ ] Capture independent fit and validation drives when time permits.
- [ ] If a run is blocked, send the command, the first error, and which files
  were created. The demo and depth comparison can be reviewed independently
  as soon as their outputs are available.

### Local Gazebo setup and data capture

- [ ] Start the corridor world and ROS 2 bridge on a machine with Gazebo
  transport available. Verify that velocity commands move the robot and that
  RGB, depth, camera info, lidar, odometry, transforms, and simulation clock
  messages arrive on the configured topics.
- [ ] Check camera intrinsics, coordinate frames, timestamps, depth units, and
  depth convention against known scene geometry. Confirm that the camera config
  matches the rendered frames.
- [ ] Automate fresh-world startup and reset for paired trials. Add predicted-depth
  inputs and validate repeatability across trial starts.
- [ ] Record a clean calibration dataset with corridor and reference
  panel sequences with aligned RGB, reference depth, and odometry. Save capture
  metadata and define disjoint fit, validation, and final evaluation splits.
- [ ] Automate integration tests for synchronization, simulator reset, commanded
  motion, and goal or contact termination. A moving capture produced identical
  traces on two offline replays.

### Presentation status and next steps

The [research story](story.md) connects the motivation, methodology,
evaluation, and conclusions. It lists the experiments that still affect
what the team can claim.

The local RTX 2050 ran Depth Anything V2 indoor Small on the 30-frame
stationary capture. It measured **+0.905 m bias**, **0.908 m MAE**, and
**1.042 m RMSE** against simulator reference depth. Both the stationary and
120-frame moving captures are saved under `data/raw/presentation/` on the
capture machine. The moving capture ran on CPU and the RTX 2050 using the
same input frames. The GPU run measured **+0.459 m bias**, **0.576 m MAE**,
and **0.741 m RMSE**. The [report](REPORT.md#presentation-runs-on-7-december-2026)
records the results, and a [stationary preview](data/results/rendered_demo/stationary_comparison.png)
is available in the repository.

1. **Prepare the presentation.** Use the proxy outcome figure and the RGB,
   reference-depth, and prediction comparison. Explain that the existing
   combined defense prevented proxy collisions and also stopped all 100 clean
   trials.
2. **Review the moving capture.** Inspect depth boundaries and bias at several
   points along the drive. Keep this as a descriptive measurement until there
   are independent calibration and validation episodes.
3. **Describe the live demos accurately.** One reference-depth smoke run
   reached the goal, one timed out, and the instrumented repeat collided
   with the east wall. The repeat has matching evaluator JSON, contact log,
   and video under `data/raw/presentation/clean_repeat/`. See the
   [repeat results](REPORT.md#clean-gazebo-repeat-with-contact-logging).
4. **Show the floor-mask follow-up.** Three fresh headless reference-depth
   trials reached the goal without collisions after floor masking. Keep this
   result tied to the same corridor, spawn, and 0.300 m goal radius.
   See the [validation results](REPORT.md#clean-gazebo-validation-with-floor-masking).

Depth Anything V2 Indoor Small is installed at
`pretrained/Depth_Anything_V2_Metric_Indoor_Small.pth`. The prior
[checkpoint comparison metrics](data/results/depth_model_comparison/depth_anything_v2_metrics.json)
are archived. Indoor Base would need to be downloaded again to rerun that
comparison.
The GPU environment is `.venv-gpu`, with upstream source at
`$HOME/Depth-Anything-V2/metric_depth`. Raw captures and prediction archives
are excluded from Git. Keep a separate copy if another person needs them.
Kaggle is optional for this presentation.

The fixed camera-only configuration reached the goal without recorded
chassis contact in four clean headless runs with varied starting poses.
Use the same starts and settings when comparing clean and poster scenes.
[Repeat results](REPORT.md#clean-camera-only-repeats-across-starting-poses) ·
[Trajectories](data/results/rendered_demo/camera_only_start_variations.png)

The Stage 1 GPU fit improved target error on three fit views, with
inconsistent results on two held-out views. A separate full-face
perspective texture produced a close-range depth error and a kiosk
collision in the faster camera-only trial. Repeat the
[matched perspective evaluation](#full-face-perspective-texture-in-gazebo)
across starts before reporting collision rates.
[Held-out poster results](REPORT.md#stage-1-poster-check-on-held-out-recorded-views)

The [clean brushed-corridor defense check](REPORT.md#clean-live-defense-check-in-the-brushed-corridor)
shows high false alarms for NIS and temporal consistency in live Gazebo.
Both matched no-defense runs reached the goal.

The brushed-corridor poster comparison now holds out two entire approach
drives and includes the initial noise texture as a control. The
[drive-level results](REPORT.md#proposal-sized-poster-on-independent-brushed-approaches)
show that neither optimized texture met the criterion for a rendered
poster-defense trial.

### Run the live presentation demo from one terminal

From the repository root, launch both kiosks in order.

```bash
./scripts/run_live_demo.sh
```

The launcher starts Gazebo and the ROS bridge for each world. Frame the
robot and kiosk, then press Enter to drive. After the brushed outcome
prints, press Enter again to switch worlds. The perspective run also
waits for Enter before moving. Use `./scripts/run_live_demo.sh brushed`
or `./scripts/run_live_demo.sh perspective` to run a single world. Ctrl+C
stops the session. The launcher prints the timestamped directory under
`data/raw/presentation/live_demo/` where it saves the traces and logs.

The three-terminal commands below are also available for manual troubleshooting.

### Live presentation demo with three terminals

Show the brushed run first, then the full-face perspective texture. Both
use camera RGB for obstacle ranging, wheel odometry for steering, and the
same planner settings. The bridge supplies Gazebo pose and chassis contact
for scoring. The LiDAR guard and defense gates are disabled. The commands
below use the saved worlds on the capture laptop.

**1. Open three Bash terminals.** If your default shell is Zsh, type
`bash` first in each terminal. Paste this setup into all three.

```bash
cd "$HOME/Study/Senior_Fall/Mobile Robotics/Project/mobile_adv_depth"
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=185 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1 GZ_PARTITION=mobile_depth_live_demo
```

**2. Terminal 1 runs Gazebo with the brushed kiosk.** Wait for the GUI to
open and frame the robot and kiosk before starting the controller.

```bash
gz sim -r data/raw/presentation/perspective_faster_pair/brushed.sdf
```

**3. Terminal 2 runs the ROS bridge.** Leave it running.

```bash
ros2 run ros_gz_bridge parameter_bridge --ros-args \
  -p config_file:="$(pwd)/data/raw/presentation/rgb_only_obstacle.9doHFP/bridge.yaml"
```

**4. Terminal 3 runs the controller.** Paste the function once, then run
`run_demo brushed`. Each run prints its result and saves a timestamped
JSON trace.

```bash
run_demo() {
  local venv_site output
  venv_site=$(.venv-gpu/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  output="data/raw/presentation/live_demo/$1_$(date +%Y%m%d_%H%M%S).json"
  mkdir -p "$(dirname "$output")"
  PYTHONPATH="$venv_site:$HOME/Depth-Anything-V2/metric_depth:$PYTHONPATH:/usr/lib/python3/dist-packages" \
    .venv-gpu/bin/python -u scripts/09_evaluate_gazebo.py \
    --depth-source predicted --device cuda --odometry-steering --diagnose-sector-ranges \
    --set depth.input_size=518 \
    --set robot.planner.v_max=0.25 \
    --set robot.planner.avoid_turn_v_max=0.10 \
    --set robot.planner.d_avoid=2.5 \
    --set robot.planner.avoid_exit_on_clear_goal=true \
    --set robot.planner.avoid_goal_exit_clearance_m=2.0 \
    --set robot.planner.avoid_scan_for_goal=true \
    --timeout 100 --out "$output"
}

run_demo brushed
```

**5. Reset and run the perspective kiosk.** Wait for Terminal 3 to
finish. Press Ctrl+C in Terminals 2 and 1. In Terminal 1, start the
new world.

```bash
gz sim -r data/raw/presentation/perspective_faster_pair/perspective.sdf
```

Then repeat the Terminal 2 bridge command. In the same Terminal 3 shell,
run the second trial.

```bash
run_demo perspective
```

The saved headless baseline reached the goal and the perspective run
registered chassis-to-kiosk contact after turning about 1 m farther along
the corridor. Each result is one run. The GUI demo produces a fresh
measurement. If the robot stays still, wait a few seconds for the first
GPU inference, then check that Gazebo is playing, the bridge is running,
and the three terminals use the same discovery settings.

Keep these figures open as a fallback if live rendering or the bridge
takes too long. [Close-range depth maps](data/results/rendered_demo/perspective_close_depth.png) ·
[Saved trajectory comparison](data/results/rendered_demo/perspective_faster_pair_trajectory.png)

### GPU runs and Kaggle fallback

- [ ] If local inference is blocked, attach the project, the official Depth Anything V2 indoor metric
  checkpoint, the upstream metric implementation, and the synchronized capture
  dataset. Enable a GPU and verify CUDA with the preinstalled PyTorch.
- [x] Run the real-checkpoint stationary capture on the RTX 2050 and save predictions, metrics, and previews.
- [ ] Collect independent fit and validation captures for defensible depth calibration.
- [ ] Complete and test the Stage 1 offline poster experiment before scheduling
  its Kaggle run. Verify the capture dataset loader, experiment outputs, and
  checkpoint save/resume on a small test run.
- [ ] Run the Stage 1 experiments on Kaggle after the smoke test passes.
  Keep the data split, runtime settings, logs, checkpoints, and held-out
  results with the notebook outputs under `/kaggle/working/`. Export the
  artifacts needed for the local rendered evaluation.
- [ ] If the optional second-model comparison is in scope, run its depth
  inference on the same held-out captures on Kaggle and retain paired outputs.

See [RUNBOOK.md §7](RUNBOOK.md#7-local-gpu-and-kaggle-fallback) for GPU setup and
output persistence. The depth CLI already accepts `--device cuda` and
`--set depth.checkpoint=/kaggle/input/<dataset>/<checkpoint>.pth`.

### Defense calibration and final evaluation

- [ ] Fit the measured depth bias and distance-dependent noise from clean
  captures. Estimate process noise from odometry and simulator pose, and
  calibrate the ground-plane check on rendered depth.
- [ ] Diagnose clean false alarms and revise the estimator or gate calibration.
  Validate on fresh held-out data against both targets: at most 5% clean
  frame false alarms and at least 80% detection of corrupted frames.
- [ ] Compare the validated configuration with the published priors. Replace
  the priors only if the candidate meets the validation targets. Re-run the
  affected proxy comparisons if the configuration changes.
- [ ] Complete and verify Stage 2 texture integration locally in Gazebo. Confirm
  that the reference and experiment conditions use consistent scene geometry,
  camera settings, and evaluation seeds.
- [ ] Run the final paired Gazebo trials after the live backend and input
  conditions are validated. Record collision and goal rates, clearance, safe
  stops, false alarms, detection delay, runtime, and confidence intervals.
- [ ] Add rendered results, representative failures, calibration provenance,
  and replay instructions to [REPORT.md](REPORT.md).

### Human visual checks

- [ ] In the Gazebo GUI, inspect the robot spawn, wheel and caster contact,
  camera alignment, corridor geometry, and panel placement. Watch a short
  drive and confirm that steering and odometry agree with visible motion.
- [ ] Inspect timestamp-matched RGB and reference-depth frames from several
  distances and viewpoints. Check for an upside-down or mirrored image,
  RGB/depth misalignment, incorrectly scaled depth, and clipped or invalid
  floor pixels.
- [ ] Review depth previews for the same frames. Use a shared depth scale for
  predicted and reference maps. Check that the panel mask matches the visible
  panel and that depth boundaries line up with image geometry.
- [ ] Inspect the Stage 2 rendered texture in the GUI at several distances
  and angles. Check placement, orientation, scale, clipping, and how it looks
  under the scene lighting.
- [ ] Review one clean and one corrupted run from each relevant rendered
  condition. Check that goal, collision, and safe-stop labels agree with the
  visible behavior. Review the final figures for units, axis labels, legends,
  and correctly identified conditions.

### Optional stretch work

- [ ] Integrate and calibrate the Student-t and second-model disagreement
  comparisons, then report their accuracy and runtime on the same held-out
  data as the core defenses.

## 10. Environment notes

- **Local:** Python 3.14, ROS 2 Lyrical, and Gazebo. Use the separate
  [CUDA inference environment](#3-run-one-real-model-depth-comparison-locally) for the RTX 2050.
  ROS/Gazebo are used **locally only**.
- **Kaggle:** GPU available. Do **not** reinstall torch — a CUDA build is preinstalled.
  The code auto-selects `cuda` when present; override with `--device cpu|cuda`.
  Keep results under `/kaggle/working/` and rely on resume across sessions.
- Depth weights are **not** in the repo; place the DA V2 metric-indoor checkpoint under
  `pretrained/` (path configured in `config/depth_model.yaml`).

## 11. License

Open source / academic use.
