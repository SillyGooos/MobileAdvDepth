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

- **Pure NumPy core, thin adapters.** All algorithms operate on arrays and dataclasses;
  ROS 2 / Gazebo live only under `sim/ros2_interface/`. Everything runs without a
  simulator.
- **One observation contract.** The stack consumes `Observation(ranges, valid,
  floor_rel_error, stamp)` — not images. Sensor front-ends produce it.
- **Two backends, one runner.**
  - `ProxyBackend` — fast 2-D ray-cast corridor with an analytic poster model. Used for
    development and statistics (seconds per trial, CPU only).
  - `GazeboBackend` — live rendered corridor. Used for the final reported numbers.
- **Deterministic replay.** Every trial is a pure function of `(condition, seed)`, so
  clean and attacked runs share starts/layouts and results are reproducible.
- **Config is the only source of numbers.** All hyperparameters live in
  `config/*.yaml`; nothing is hard-coded in modules.

## 5. Repository map

```
mobile_adv_depth/
├── common/        shared contracts: types, config loader, geometry, logging, runtime
├── config/        robot.yaml, depth_model.yaml, attack.yaml, eval.yaml, calibration.yaml
├── defense/       kf_sector, nis_gate, temp_geo_consistency, student_t, disagreement
├── response/      policy.py  (distance-aware speed + safe-stop latch)
├── nav/           sector_ranges (depth→ranges), planner, pipeline (perceive→defend→act)
├── sim/           backend protocol, proxy.py (2-D corridor), ros2_interface/ (planned)
├── depth/         model_loader.py (DA V2), calibrate.py            ← stubs
├── attack/        compositor, eot, poster, stage1_patch, stage2     ← stubs
├── eval/          conditions, metrics, stats, runner (resumable), report
├── scripts/       numbered CLIs (00_check_env, 06_eval_proxy, 08_analyze, …)
├── tests/         unit + integration tests                          ← empty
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
pip install -e .

python scripts/00_check_env.py                 # versions, device, config hash
python scripts/06_eval_proxy.py --limit 1 --no-resume \
    --out data/results/smoke.jsonl             # a few paired proxy trials
python scripts/08_analyze.py --in data/results/smoke.jsonl --figures
```

Every script accepts `--root`, `--set key=value` (repeatable), `--device`,
`--seed`, `--out`, `--limit`, `--no-resume`. See `RUNBOOK.md` for the full matrix,
Kaggle instructions, and checkpoint/resume behaviour.

---

## 7. Status checklist

Legend: [done] complete · [partial] works but needs tuning · [todo] not started.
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
- [x] [done] Ground-plane check (needs a depth map; runs on Gazebo, not proxy)
- [x] [done] Student-t robust update and depth-disagreement metric (code exists, uncalibrated)
- [x] [done] Shared distance-aware response policy with safe-stop latch
- [ ] [todo] Unit tests for any of the above (`tests/` is empty)

### Navigation

- [x] [done] Depth map → per-sector ranges (`nav/sector_ranges.py`)
- [x] [done] Reactive planner with committed gap steering (`nav/planner.py`)
- [x] [done] Per-step orchestration perceive→defend→estimate→plan (`nav/pipeline.py`)
- [ ] [partial] Clean runs reach the goal reliably (currently ~1/3 seeds; see §8)

### Simulation

- [x] [done] `ProxyBackend`: 2-D corridor, kiosk, poster attack, odometry noise
- [x] [done] Scale and offset attack models in the proxy
- [ ] [todo] Gazebo world, robot model, camera/odometry bridge
- [ ] [todo] Episode recorder + deterministic replay harness

### Depth & attack (the hard, unwritten parts)

- [ ] [todo] `depth/model_loader.py` — Depth Anything V2 metric-indoor, device-aware, differentiable path
- [ ] [todo] `depth/calibrate.py` — bias/noise vs. ground truth, fit `R(d)`
- [ ] [todo] `attack/compositor.py` — differentiable inverse-homography poster blending
- [ ] [todo] `attack/eot.py` — pose / scale / yaw / lighting sampling
- [ ] [todo] `attack/poster.py` — parameterisation, TV loss, save/load
- [ ] [todo] `attack/stage1_patch.py` — real optimisation loop with checkpoints
- [ ] [todo] `attack/stage2_texture.py` — bake as Gazebo texture and fine-tune

### Evaluation

- [x] [done] Condition matrix (clean / scale / offset × none / nis / temporal / both)
- [x] [done] Metrics: collision, goal, safe-stop, clearance, TPR/FPR, detection delay
- [x] [done] Statistics: Wilson CI, exact McNemar, bootstrap
- [x] [done] Resumable paired runner: JSONL flush per trial, `.meta.json`, periodic `.summary.json`
- [x] [done] Reporting: CSV, LaTeX, outcome/delay/latency figures
- [x] [done] CLIs: `00_check_env`, `06_eval_proxy`, `08_analyze`
- [ ] [todo] `scripts/04_calibrate_defenses.py` (measure thresholds, replace the prior calibration)
- [ ] [todo] `scripts/03_calibrate_depth.py`
- [ ] [todo] `scripts/07_eval_gazebo.py`
- [ ] [todo] Full 100-seed proxy matrix + final tables/figures

### Documentation

- [x] [done] `PLAN.md` (spec + status), `RUNBOOK.md` (how to run), this `README.md`
- [x] [done] `requirements.txt` (core) and `requirements-depth.txt` (optional extras)
- [ ] [todo] Final written report

---

## 8. Current known issues (read before you start)

These are the honest blockers, in priority order. Full detail in `PLAN.md` §11.5.

1. **Clean goal completion is borderline.** With the current config the planner
   sometimes stops just short of the goal (`d_goal ≈ 0.30–0.35`, `goal_radius = 0.3`).
   Fix by tuning `goal_radius` / `k_v` or adding a short pure-pursuit phase.
   *Acceptance: 10/10 clean seeds reach goal, 0 collisions.*
2. **The scale attack is currently too weak.** The offset attack causes collisions 3/3
   in the proxy, but `α = 1.5` still gets avoided in time. Strengthen `α`, shorten the
   poster's effective range, or lower `d_avoid` — but only *after* fixing (1).
3. **Defenses false-alarm on clean runs.** `config/calibration.yaml` is a **prior**
   (`source: prior`), not measured data. Implement `scripts/04_calibrate_defenses.py` to
   set `R`, `Q`, `nis_threshold`, `window_tau`, `ground_threshold` from clean episodes.
   *Acceptance: clean false-alarm rate ≤ 5%, attacked TPR ≥ 0.8.*
4. **No tests.** `pytest -q` collects nothing. Write the `PLAN.md` §6 tests before
   changing estimator or attack code.
5. **Depth / attack / Gazebo are stubs.** `depth/model_loader.py`,
   `attack/stage1_patch.py`, `attack/stage2_texture.py`, and `sim/ros2_interface/` are
   unwritten or placeholders.

## 9. TODO list, in execution order

Everything still open, ordered from what to do first to what to do last. Work the
stages top to bottom; items inside a stage are sequential unless noted. The same
items are grouped by area in §7.

### Stage A - Do first: correctness and tuning (unblocks everything else)

1. **Write the unit tests** (`PLAN.md` §6): KF vs. hand computation, NIS on
   synthetic Gaussians, consistency on synthetic scale/offset, ground-plane formula,
   homography round-trip, policy state machine, Wilson/McNemar values.
   Done when `pytest -q` is green.
2. **Fix clean navigation.** Tune `goal_radius` / `k_v` or add a short
   pure-pursuit phase. Done when 10/10 clean seeds reach the goal with 0 collisions
   (currently ~1/3).
3. **Strengthen the scale attack** so `scale__none` collides like `offset__none`
   does (raise `alpha`, shorten `poster_effective_range`, or lower `d_avoid`).
   Do this only after step 2.
4. **Write `scripts/04_calibrate_defenses.py`** and replace the prior
   `config/calibration.yaml` with measured `R`, `Q`, `nis_threshold`, `window_tau`,
   `ground_threshold`. Done when clean false-alarm rate is at most 5% and attacked
   TPR is at least 0.8.

### Stage B - Then: first real result set (proxy only, no GPU)

5. **Run the 100-seed proxy matrix** (`scripts/06_eval_proxy.py`) and generate
   tables/figures (`scripts/08_analyze.py`). This is the first defensible result set
   and the M7 deliverable.

### Stage C - Then: depth model and attack track (GPU helps)

Stages B and C are independent: B is CPU-only and C wants the GPU, so they can run
in parallel if two people are available.

6. **Implement `depth/model_loader.py`**: Depth Anything V2 metric-indoor,
   device-aware, with a differentiable forward path.
7. **Implement `scripts/03_calibrate_depth.py`**: bias/noise vs. ground truth,
   fit `R(d)`.
8. **Implement `attack/compositor.py`**: differentiable inverse-homography poster
   blending.
9. **Implement `attack/eot.py`**: pose / scale / yaw / lighting sampling.
10. **Implement `attack/poster.py`**: parameterisation, TV loss, save/load.
11. **Rewrite `attack/stage1_patch.py`**: real optimisation loop with `last.pt`,
    `best.pt`, and `train_log.jsonl` checkpointing.
12. **Implement `attack/stage2_texture.py`**: bake the poster as a Gazebo texture
    and fine-tune.

### Stage D - Then: Gazebo backend and final trials

13. **Build the Gazebo world, robot model, and camera/odometry bridge**
    (`sim/ros2_interface/`).
14. **Build the episode recorder and deterministic replay harness.**
15. **Implement `scripts/07_eval_gazebo.py`.**
16. **Run the final Gazebo trials** and regenerate the reported tables and
    figures.

### Stage E - Last: stretch and write-up

17. **Stretch components**: integrate Student-t into the filter, calibrate the
    disagreement detector, build the adaptive attacker, and report the optimism gap.
18. **Write the final report** (system, methodology, results including failures,
    limitations, conclusions).

## 10. Environment notes

- **Local:** Python 3.14, PyTorch CPU (no CUDA), ROS 2 Lyrical + Gazebo installed.
  ROS/Gazebo are used **locally only**.
- **Kaggle:** GPU available. Do **not** reinstall torch — a CUDA build is preinstalled.
  The code auto-selects `cuda` when present; override with `--device cpu|cuda`.
  Keep results under `/kaggle/working/` and rely on resume across sessions.
- Depth weights are **not** in the repo; place the DA V2 metric-indoor checkpoint under
  `pretrained/` (path configured in `config/depth_model.yaml`).

## 11. License

Open source / academic use.
