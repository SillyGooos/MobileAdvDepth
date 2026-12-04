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
  dataclasses. The 2-D proxy workflow runs on CPU. ROS 2 and Gazebo integration
  is planned.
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
├── sim/           backend protocol and 2-D corridor simulator
├── depth/         Depth Anything V2 loader stub and calibration helpers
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
- [ ] [partial] The suite has 32 passing cases covering the core defenses, safety stops, statistics, and the clean proxy workflow.

### Navigation

- [x] [done] Depth map → per-sector ranges (`nav/per_sector_range_extractor.py`)
- [x] [done] Reactive planner with committed gap steering and hard-stop recovery (`nav/reactive_planner.py`)
- [x] [done] Per-step orchestration perceive→defend→estimate→plan (`nav/perception_defense_planning_pipeline.py`)
- [x] [done] Clean proxy baseline meets the 10-seed arrival target (see §8)

### Simulation

- [x] [done] `ProxyBackend`: 2-D corridor, kiosk, poster attack, odometry noise
- [x] [done] Scale and offset attack models in the proxy
- [ ] [todo] Gazebo world, robot model, camera/odometry bridge
- [ ] [todo] Episode recorder + deterministic replay harness

### Depth & poster experiments

- [ ] [todo] Wire up metric-indoor Depth Anything V2 in `depth/depth_anything_v2_loader.py`.
- [ ] [partial] Extend the helpers in `depth/depth_model_calibrator.py` to fit bias and distance-dependent noise against ground truth.
- [ ] [partial] Complete and validate the Stage 1 poster experiment in `attack/stage_one_patch_optimizer.py`.
- [ ] [todo] Implement Stage 2 texture integration in `attack/stage_two_texture_baker.py`.

### Evaluation

- [x] [done] Condition matrix (clean / scale / offset × none / nis / temporal / both)
- [x] [done] Metrics: collision, goal, safe-stop, clearance, TPR/FPR, detection delay
- [x] [done] Statistics: Wilson CI, exact McNemar, bootstrap
- [x] [done] Resumable paired runner: JSONL flush per trial, `.meta.json`, periodic `.summary.json`
- [x] [done] Reporting: CSV and LaTeX summaries
- [ ] [partial] Figure export rejects a negative error-bar value on the clean run
- [x] [done] Environment, proxy evaluation, and reporting CLIs with an end-to-end smoke test
- [ ] [partial] `scripts/04_calibrate_defenses.py` fits candidate NIS and temporal thresholds and scores them on held-out clean runs.
- [ ] [todo] `scripts/03_calibrate_depth.py`
- [ ] [todo] `scripts/07_eval_gazebo.py`
- [x] [done] Proxy comparisons for the no-defense Kalman filter, three-frame temporal median, and exact-range oracle
- [ ] [todo] Full 100-seed proxy matrix + final tables/figures

### Documentation

- [x] [done] `PLAN.md` (spec + status), `RUNBOOK.md` (how to run), this `README.md`
- [x] [done] `requirements.txt` (core) and `requirements-depth.txt` (optional extras)
- [ ] [todo] Final written report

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

The test suite passes 32 cases, including the original ten clean seeds,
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

## 9. Remaining work

1. **Broaden proxy validation.** Add ground-plane geometry, homography, and
   deterministic replay coverage. See [the test plan](PLAN.md#6-test-plan).
2. **Measure the remaining proxy conditions.** Run the scale and offset
   conditions with defenses disabled, including the Kalman, temporal-median,
   and oracle comparisons.
3. **Calibrate and validate the defenses.** Use the calibration CLI to compare
   candidate thresholds and improve range and process noise estimates before
   replacing the priors in `config/calibration.yaml`. Evaluate on held-out seeds. The
   project targets a clean false-alarm rate of at most 5% and an attacked
   true-positive rate of at least 80%. Ground-plane calibration needs rendered
   depth frames.
4. **Run the full proxy experiment.** Fix figure export and test it with 0%
   and 100% outcome rates. Run the 12 core conditions over 100 shared evaluation
   seeds and publish paired comparisons, confidence intervals, collision and
   goal rates, safe stops, detection delay, and runtime.
5. **Build the rendered experiment.** Wire up metric-indoor Depth Anything V2,
   build the ROS 2/Gazebo corridor and robot bridge, record synchronized RGB,
   depth ground truth, and odometry, and fit the depth model's range bias and
   noise. Complete the poster experiment and its Gazebo texture integration,
   then run the rendered trials.
6. **Write the final report.** Present the proxy and Gazebo results, include
   failure cases and limitations, and document how to reproduce the tables and
   figures. Student-t and second-model disagreement experiments are stretch work.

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
