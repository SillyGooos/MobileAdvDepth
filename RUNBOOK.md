# RUNBOOK — `mobile_adv_depth`

Everything you need to install, run, resume, and extend this project on a
**local machine** (ROS 2 / Gazebo) or **Kaggle** (GPU, no ROS).

> Implementation status and the remaining task list live in
> [`PLAN.md`](PLAN.md) §11.  Read that first if you are picking the project up.

---

## 1. What works today

| Area | Status |
|---|---|
| Config system (YAML → dataclasses, `--set` overrides, hash) | ✅ |
| Shared contracts (`Observation`, `Command`, `TrialRecord`, …) | ✅ |
| Correct scalar per-sector Kalman filter + NIS gate | ✅ |
| Windowed closing test + ground-plane check | ✅ (unit-level) |
| Shared distance-aware response policy + safe-stop latch | ✅ |
| Reactive planner (committed gap steering) | ✅ |
| 2-D proxy backend with explicit scale/offset attack | ✅ |
| Paired, resume-safe runner + metrics + Wilson CI + McNemar | ✅ |
| JSONL results, summary JSON, CSV/LaTeX/figures | ✅ |
| `scripts/00`, `scripts/06`, `scripts/08` | ✅ |
| Depth Anything V2 loader / depth calibration | ⛔ not wired |
| Poster compositor / Stage-1 optimisation / Stage-2 | ⛔ not wired |
| Gazebo world, recorder, live backend | ⛔ not wired |
| Unit tests (`tests/`) | ⛔ not written yet |

The proxy pipeline is the **development** loop; final numbers must come from
Gazebo (see §9).

---

## 2. Install

### 2.1 Local CPU (this machine)

```bash
cd "…/Project/mobile_adv_depth"
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# CPU torch (only if not already installed):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

Core pipeline needs only NumPy/SciPy/PyYAML/Matplotlib.  `torch` is optional
until the depth track is wired.

### 2.2 Kaggle GPU

Kaggle already ships a CUDA-enabled PyTorch.  **Do not reinstall torch.**

```python
# first cell of the notebook
!pip install -q -e /kaggle/working/mobile_adv_depth
!pip install -q -r /kaggle/working/mobile_adv_depth/requirements.txt
```

Set the accelerator to **GPU T4 x2** or **P100**.  The code selects CUDA
automatically (`depth.device: auto`); override with `--device cuda` or
`--device cpu`.

### 2.3 Depth-model extras (when you reach the attack track)

```bash
pip install -r requirements-depth.txt
```

Weights: download the Depth Anything V2 **metric indoor** checkpoint once and
put it at the path in `config/depth_model.yaml` (default
`pretrained/Depth_Anything_V2_Metric_Indoor_Small.pth`).  On Kaggle, upload it
as a *dataset* and symlink/copy it into `/kaggle/working/.../pretrained/`, or
set `--set depth.checkpoint=/kaggle/input/<dataset>/<file>.pth`.

### 2.4 ROS 2 / Gazebo (local only)

ROS 2 Lyrical + Gazebo (`gz sim`) + `ros_gz_*`, `rosbag2`, `cv_bridge` are
system packages:

```bash
sudo apt install ros-lyrical-rclpy ros-lyrical-cv-bridge \
  ros-lyrical-geometry-msgs ros-lyrical-nav-msgs ros-lyrical-sensor-msgs \
  ros-lyrical-std-msgs ros-lyrical-tf2-ros-py ros-lyrical-gz-sim
```

The Gazebo world/robot/recorder are **not implemented yet** (PLAN §11, M8).

---

## 3. Quick start (proxy, no GPU, no ROS)

```bash
cd "…/Project/mobile_adv_depth"

# 1. sanity check: versions, device, config hash, optional tools
python scripts/00_check_environment.py

# 2. smoke evaluation: 1 seed x selected conditions, resume-safe JSONL
python scripts/06_evaluate_proxy_backend.py \
  --limit 1 \
  --conditions clean clean__nis scale__none scale__nis offset__none offset__nis \
  --out data/results/smoke.jsonl --no-resume

# 3. aggregate to CSV / LaTeX / figures
python scripts/08_analyze_results.py --in data/results/smoke.jsonl --figures
```

Full core matrix (12 conditions × 100 seeds):

```bash
python scripts/06_evaluate_proxy_backend.py --out data/results/core_proxy.jsonl
```

Every script supports:

| Flag | Meaning |
|---|---|
| `--root DIR` | project root containing `config/` |
| `--set key=value` | override any YAML value (repeatable) |
| `--device auto\|cpu\|cuda\|cuda:0` | device override |
| `--seed N` | override `eval.seed` |
| `--limit N` | cap seeds/trials for a quick run |
| `--out PATH` | output JSONL (script-specific) |
| `--no-resume` | ignore existing rows instead of resuming |

Examples:

```bash
python scripts/06_evaluate_proxy_backend.py --set eval.n_trials=10 --set robot.policy.n_stop=3
python scripts/06_evaluate_proxy_backend.py --set calibration.nis_threshold=20 --limit 20
python scripts/06_evaluate_proxy_backend.py --conditions scale__none scale__nis --step-logs
```

`--step-logs` writes one JSONL per episode under
`<results_stem>_steps/<condition>__seed<N>.jsonl` (detection timelines,
trajectories, per-step flags).

---

## 4. Python API (what the scripts call)

```python
from common.config import load_config, config_hash
from common.types import Condition
from sim.proxy import ProxyBackend
from eval.runner import run_episode, run_experiment, default_seeds
from eval.conditions import core_conditions
from eval.report import summarize_file, write_csv, make_figures

cfg = load_config(".", overrides={"eval.n_trials": 10})

# one episode
cond = Condition(name="scale__nis", attack="scale", defenses=("nis",))
rec, steps = run_episode(cfg, cond, seed=0, backend=ProxyBackend(cfg))
print(rec.collision, rec.goal, rec.tpr, rec.detection_delay_frames)

# the paired matrix (resumable)
summary = run_experiment(
    cfg, core_conditions("proxy"), default_seeds(cfg, 10),
    backend_factory=lambda c: ProxyBackend(cfg),
    out_path="data/results/demo.jsonl",
)
```

`run_episode` is a pure function of `(condition, seed)` — no wall-clock or
global RNG dependence.  Same seed ⇒ same start/layout for clean and attacked
runs, which is what makes the paired statistics valid.

---

## 5. Outputs, checkpointing, resume

For an output `data/results/core_proxy.jsonl`:

| File | Contents |
|---|---|
| `core_proxy.jsonl` | one `TrialRecord` per line, **flushed + fsynced after each trial** |
| `core_proxy.meta.json` | config hash, git commit, seeds, conditions, device |
| `core_proxy.summary.json` | aggregate snapshot, rewritten every `eval.checkpoint_every` trials and at the end |
| `core_proxy_summary.csv` / `.tex` | tables from `scripts/08_analyze_results.py` |
| `core_proxy_figures/*.png` | outcome bars with Wilson CI, detection delay, latency |
| `core_proxy_steps/*.jsonl` | optional per-step logs (`--step-logs`) |

**Resume:** re-run the exact same command.  Rows whose
`(condition, seed)` already exist are skipped.  A truncated final line from a
killed session is tolerated by the reader.

**Kaggle persistence:** write results under `/kaggle/working/` (persisted as
notebook output) or copy to a Kaggle Dataset at the end of the session.  Use
`--out /kaggle/working/results/core_proxy.jsonl` and re-run to resume.

Poster-optimisation checkpointing (planned, M6): every
`attack.stage1.checkpoint_interval` steps write `last.pt`, `best.pt`,
`train_log.jsonl`, and `metadata.json` (step, best val loss, config hash, git
commit).  Resume from `last.pt` with optimizer state.

---

## 6. Configuration map

All numbers live in `config/*.yaml`; nothing is hard-coded in modules.

| File | Key knobs |
|---|---|
| `robot.yaml` | sectors, FOV, camera intrinsics, robot radius, planner, shared policy |
| `depth_model.yaml` | encoder, checkpoint, input size, min/max depth, device, threads |
| `attack.yaml` | poster size, attack families (α, δ), Stage-1 EOT/loss, Stage-2 |
| `eval.yaml` | seeds, trials, max steps, dt, CI level, output dir, checkpoint cadence |
| `calibration.yaml` | `R(d)` prior, `Q`, NIS/window/ground thresholds, init `n0` |

Useful overrides:

```bash
--set eval.n_trials=100
--set eval.max_steps=600
--set robot.sector_count=16
--set robot.planner.d_avoid=2.0
--set calibration.nis_threshold=15
--set calibration.q_per_step=1e-4
--set depth.device=cuda
```

`calibration.yaml` is currently a **prior** (`source: prior`).  It must be
replaced by measured values from `scripts/03`/`04` before final results.

---

## 7. Kaggle workflow (recommended)

1. Upload the project folder as a Kaggle Dataset (or clone the repo).
2. Upload the depth checkpoint as a separate Dataset.
3. Notebook:
   ```python
   !pip install -q -e /kaggle/working/mobile_adv_depth
   !python /kaggle/working/mobile_adv_depth/scripts/00_check_environment.py \
       --device cuda --out /kaggle/working/env.json
   ```
4. Run the proxy matrix first (CPU is enough, seconds per trial).  Use the GPU
   only for depth inference / poster optimisation.
5. Persist `/kaggle/working/results/`.  Sessions have a wall-clock limit, so
   prefer `--limit` chunks and rely on resume:
   ```bash
   python scripts/06_evaluate_proxy_backend.py --limit 25 --out /kaggle/working/results/core.jsonl
   # next session: same command resumes and continues with seeds 25..49
   ```
   (Note: `--limit` always takes the first N seeds; to advance, change
   `--set eval.seed=<offset>` or add a `--seed-start` flag — see PLAN §11.)
6. Set `depth.device=auto`; verify with `00_check_environment.py` that
   `cuda_available: true`.

Memory: CPU depth inference (ViT-S at 518 px) needs ~2–3 GB; GPU T4 is ample.
The proxy backend needs < 100 MB.

---

## 8. Local robotics workflow

The Gazebo path is not implemented yet.  When it is (PLAN §11, M8):

```bash
# planned
python scripts/01_generate_worlds.py
python scripts/02_record_episodes.py --layout 1 --frames 300
python scripts/03_calibrate_depth.py
python scripts/04_calibrate_defenses.py
python scripts/07_eval_gazebo.py --out data/results/core_gazebo.jsonl
```

Until then, all ROS/Gazebo-specific code lives under `sim/ros2_interface/` and
is intentionally isolated from the pure core.

---

## 9. Honest current limitations

These are known and tracked in `PLAN.md` §11:

1. **Clean proxy navigation can still time out.** With the simulator confirming
   arrival and a 0.5 rad/s turn limit, 49 of 50 clean runs reached the 0.30 m
   goal radius without collisions (seeds 42–91, defenses disabled). All ten
   baseline seeds passed.
2. **Scale attack (α = 1.5) currently does not collide** in the proxy; the
   offset attack (δ = 1 m) does (3/3).  Either strengthen α, shorten
   `poster_effective_range`, or reduce `d_avoid`; re-tune after fixing (1).
3. **Defenses false-alarm and latch safe-stop** on clean data (NIS/temporal).
   `calibration.yaml` is a prior; run `scripts/04` (not written) to calibrate
   `R`, `Q`, `nis_threshold`, `window_tau`, `ground_threshold` on clean proxy
   runs.  Until then, `nis_threshold=6.63` is too aggressive.
4. **KF rotation model is approximate** (sector re-index + turn-noise
   inflation).  With 16 sectors it is workable; expect tuning.
5. **Test coverage is partial.** Run `python -m pytest` for the current suite.
   The full test plan is in `PLAN.md` §6.
6. **Depth / attack / Gazebo tracks are stubs.**  `depth/model_loader.py`,
   `attack/stage1_patch.py`, `attack/stage2_texture.py`,
   `sim/ros2_interface/` still raise or are unwritten.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `ConfigError: calibration.yaml is missing` | restore `config/calibration.yaml` or run the calibration script (planned) |
| `ModuleNotFoundError: common` | run from the project root or `pip install -e .`; scripts add the root to `sys.path` via `_cli.py` |
| `device=cpu` on Kaggle | start a GPU session; check `00_check_environment.py` |
| CUDA OOM during poster optimisation | lower `depth.input_size`, `attack.stage1.batch_views`, or use `vits` |
| Results not resuming | paths must match exactly; check `(condition, seed)` keys in the JSONL |
| Gazebo camera/odom mismatch | calibrate `R`/`Q` from recorded clean data, not SDF assumptions |
| Long run killed | JSONL is flushed per trial; re-run the same command |

---

## 11. Definition of done (coding)

From `PLAN.md` §10:

- `pytest -q` green and `scripts/00_check_environment.py` passes.
- One command reproduces a clean and an attacked proxy trial from a seed.
- One command reproduces a Gazebo episode and its replay.
- Results JSONL regenerates every table/figure.
- No hard-coded hyperparameters outside YAML/`calibration.yaml`.
- No `NotImplementedError` on any core-experiment path.
