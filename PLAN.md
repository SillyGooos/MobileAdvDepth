# Coding Plan — `mobile_adv_depth`

For the December 7 status and presentation priorities, see [README.md](README.md#presentation-status-and-next-steps) and [REPORT.md](REPORT.md#presentation-runs-on-7-december-2026). The milestone notes below preserve the original planning snapshot.

Engineering plan for turning the current scaffold into a runnable, testable pipeline.
Companion to `TASKS.md` (what) — this file is **how**, file by file, in build order.

---

## 0. Verified environment constraints

| Item | Value | Consequence |
|---|---|---|
| Python | 3.14.4 | Check Depth Anything V2 repo compatibility early |
| PyTorch | 2.15.0+cpu, CUDA **False** | No GPU; poster optimization must be small/fast |
| torchvision | **missing** | `attack_dataset.py` imports it → install or remove the dependency |
| ROS 2 | Lyrical, `ros_gz_*`, `rosbag2`, `cv_bridge` installed | Gazebo path is viable |
| Gazebo | `gz sim` 10.5.0 | Use SDF 1.11, `ros_gz_sim` launch |
| Other | cv2, PIL, scipy, yaml, trimesh, pytest 9, pydantic 2 | pydantic available but not required |
| Weights / net | none local; network reachable | Download DA V2 metric-indoor once, cache under `pretrained/` |
| Git | **not a repo** | `git init` + commit before edits |

---

## 1. Architecture decisions (make these first)

1. **Pure core, thin adapters.** All algorithms operate on NumPy arrays and dataclasses.
   ROS/Gazebo live only in `sim/ros2_interface/`. This lets every defense and the whole
   evaluation run without a simulator.
2. **One observation contract.** The defense/nav stack consumes an `Observation`
   (`ranges[J]`, `valid[J]`, `floor_rel_error`, `stamp`), not images. Sensor front-ends
   (real depth model, proxy sim) produce it.
3. **Two backends, one runner.** `ProxyBackend` (fast 2-D closed loop, analytic ranges) for
   development and statistics; `GazeboBackend` (live, rendered) for final numbers.
4. **Deterministic replay.** Every trial is a function of `(condition, seed)`; no global RNG,
   no wall-clock dependence. Results record config hash + seed.
5. **Config is the only source of numbers.** No hyperparameters in code; YAML → validated
   dataclasses → passed explicitly.

Why the proxy first: on CPU, Depth Anything V2 inference is the bottleneck. A 2-D ray-cast
corridor gives you the full defense/eval loop in seconds, so you can debug NIS calibration,
policy latching, and statistics before paying the Gazebo/depth cost. Final claims still come
from the Gazebo backend.

---

## 2. Target file layout

Existing directories are kept; new ones are marked `+`.

```
mobile_adv_depth/
├── pyproject.toml              + packaging, pytest config
├── common/                     + shared contracts
│   ├── types.py                + dataclasses (Observation, Command, TrialRecord, …)
│   ├── config.py               + YAML → dataclasses, validation, path resolution
│   ├── geometry.py             + sectors, bearings, homography, wall-plane depth
│   └── logging.py              + run logger, config hash, timing context
├── config/
│   ├── robot.yaml              (extend: camera intrinsics, sector table, policy)
│   ├── depth_model.yaml        (extend: encoder, checkpoint, input size)
│   ├── attack.yaml             (extend: EOT ranges, loss weights, seeds)
│   ├── eval.yaml               (extend: conditions, n_trials, output dir)
│   └── calibration.yaml        + generated: R(d), Q, thresholds, NIS stats
├── depth/
│   ├── model_loader.py         rewrite: DA V2 metric + differentiable tensor path
│   └── calibrate.py            rewrite: bias/noise vs GT, fit R(d)
├── attack/
│   ├── dataset.py              rename/rewrite attack_dataset.py (drop torchvision)
│   ├── compositor.py           + differentiable poster homography + mask
│   ├── eot.py                  + pose/photometric sampling
│   ├── poster.py               + parameterization, TV, save/load
│   ├── stage1_patch.py         rewrite: real optimization loop
│   └── stage2_texture.py       implement: Gazebo frames + baked-texture check
├── defense/
│   ├── kf_sector.py            rewrite: correct scalar KF
│   ├── nis_gate.py             keep + calibration helper
│   ├── temp_geo_consistency.py fix windowed test + ground plane
│   ├── student_t.py            keep, integrate IRLS update
│   └── disagreement.py         fix metric + calibrate
├── response/
│   └── policy.py               move from defense/policy.py; real state machine
├── nav/                        + navigation layer
│   ├── sector_ranges.py        + depth map → sector ranges
│   ├── planner.py              + reactive controller
│   └── pipeline.py             + per-step orchestration (perceive→defend→act)
├── sim/
│   ├── backend.py              + Backend/Observation protocol
│   ├── proxy.py                + 2-D corridor + poster model
│   ├── gazebo_world/           worlds, robot model, poster material template
│   └── ros2_interface/         launch, bridge config, recorder, live runner
├── eval/
│   ├── metrics.py              complete
│   ├── stats.py                verify/fix
│   ├── conditions.py           + condition matrix
│   ├── runner.py               + paired trial loop, JSONL output
│   └── report.py               + aggregation, CIs, figures
├── tests/                      unit + integration tests
└── scripts/                    numbered CLI entry points
```

Remove the empty `response/` only in the sense of populating it; delete `data/processed`
subdirs only if unused. Keep `data/{raw,processed,posters}`.

---

## 3. Data contracts (`common/types.py`)

Write these first; every module imports them. Sketch:

```python
@dataclass(frozen=True)
class Intrinsics:
    fx: float; fy: float; cx: float; cy: float; width: int; height: int

@dataclass(frozen=True)
class Pose:
    x: float; y: float; theta: float          # planar robot pose (m, m, rad)
    z: float = 0.0

@dataclass
class Observation:
    ranges: np.ndarray        # (J,) float32, ray range in metres, NaN if invalid
    valid: np.ndarray         # (J,) bool
    floor_rel_error: float    # ground-plane median relative error; NaN if n/a
    stamp: float = 0.0

@dataclass
class DefenseOutput:
    flags: np.ndarray         # (J,) bool
    exclude: np.ndarray       # (J,) bool — observation excluded from update
    scores: dict[str, np.ndarray]   # NIS, consistency e²/σ², etc.

@dataclass
class Command:
    v: float; w: float
    stop: bool = False
    reason: str = ""

@dataclass
class StepInfo:
    pose: Pose
    collision: bool
    goal: bool
    min_clearance: float
    attacked: bool            # ground truth for TPR/delay
    attack_visible: bool

@dataclass
class TrialRecord:
    condition: str; seed: int; backend: str
    collision: bool; safe_stop: bool; goal: bool
    min_clearance: float; steps: int
    tpr: float; fpr: float; detection_delay_frames: int | None
    latency_ms: dict[str, float]; config_hash: str
```

Rules: `use_float32` for arrays, SI units everywhere, bearings in radians, depth = **range
along the ray** (convert the model's optical-axis `z` with `r = z / cos φ`), `NaN` = invalid,
never `0` as a sentinel.

---

## 4. Module specifications

### 4.1 `common/config.py`

```python
@dataclass(frozen=True) class RobotConfig: ...
@dataclass(frozen=True) class DepthConfig: ...
@dataclass(frozen=True) class AttackConfig: ...
@dataclass(frozen=True) class EvalConfig: ...
@dataclass(frozen=True) class Calibration: ...   # R(d), Q, thresholds

def load_config(root: Path, overrides: dict | None = None) -> ProjectConfig
def config_hash(cfg) -> str   # stable hash for result provenance
```

- Merge YAMLs, resolve paths relative to repo root, validate ranges (`0 < alpha`, `tau > 0`).
- `calibration.yaml` is written by scripts and read by defenses; missing → raise with a
  "run `scripts/03_calibrate_depth.py`" message.
- Keep `run` overrides (`--set eval.n_trials=10`) for fast dev loops.

### 4.2 `common/geometry.py`

- `sector_bounds(J, hfov, width, overlap=0.0) -> list[(u0,u1)]`
- `sector_bearings(...) -> np.ndarray` using `φ_j = atan2(u_j - cx, fx)`
- `pixel_to_ray(u, v, K) -> unit ray`
- `wall_plane_depth(pose, K, wall_x) -> np.ndarray[H,W]` — analytic depth of a plane,
  used to build the attack wall mask without semantic labels
- `homography_from_corners(src: (B,4,2), dst: (B,4,2)) -> (B,3,3)` — batched DLT
  (8×8 solve), no OpenCV so it stays differentiable
- `project_points(H, pts)` / `invert_homography(H)`

Unit-test the homography round trip and the wall-plane formula before using them in the attack.

### 4.3 `depth/model_loader.py`

Two paths, one class:

```python
class DepthModel:
    def __init__(self, cfg: DepthConfig, device="cpu"): ...
    def infer(self, rgb_u8: np.ndarray) -> np.ndarray            # (H,W) metres, no grad
    def forward_tensor(self, rgb: torch.Tensor) -> torch.Tensor   # (B,1,H,W), grad ON
```

- Load DA V2 **metric indoor** (`encoder: vits|vitb|vitl`, `max_depth=20`), weights from a
  pinned local checkpoint. Verify the official `infer_image` preprocessing/postprocessing
  and reproduce it in tensor form; **do not** keep the current `no_grad` in `forward`.
- Sanity gate: render/record a frame with a wall at a measured distance; predicted mean
  within ±15% before any experiment. Log bias/noise.
- CPU settings: `torch.set_num_threads(N)`, `inference_mode` for eval, optional
  `torch.jit`/`compile` only if measured faster.
- If the DA V2 repo fails on Python 3.14/torch 2.15, fall back to the HF
  `transformers` implementation (needs `transformers` + `timm`) or a `torch.hub` snapshot.
  Decide this in M1, not later.

`attack/attack_dataset.py` currently imports `torchvision` and `Image` without imports — replace
it with `attack/dataset.py` using PIL/cv2 + NumPy and the recorder format.

### 4.4 Attack: `attack/compositor.py` (highest-risk module)

Goal: place the poster on a wall plane, in a recorded frame, differentiably w.r.t. poster pixels.

```python
def render_poster(frame: Tensor[B,3,H,W],
                  poster: Tensor[B,3,Ph,Pw],
                  H_img_from_poster: Tensor[B,3,3],
                  feather_px: float = 1.0) -> tuple[Tensor, Tensor]:
    """Returns (composited frame, soft mask [B,1,H,W])."""
```

Algorithm:
1. Compute the image-space bounding box of the projected poster quad (pad by 2 px).
2. Build a pixel grid over that box; flatten to homogeneous `(x,y,1)`.
3. `src = H^{-1} @ pix`; normalize by the third coordinate → poster coords in `[0,1]`.
4. `grid = 2*src - 1`; `warped = grid_sample(poster, grid, align_corners=True,
   padding_mode="border")`.
5. `alpha = smoothstep` on the distance to the poster border (feather) × inside-mask.
6. `out = frame*(1-alpha) + warped*alpha`.

Gradient requirements:
- No `torch.no_grad()` anywhere on this path.
- `grid_sample` propagates gradients to `poster`; the homography may be a constant.
- Keep `poster` parameterized unconstrained and clamp: `p = theta.clamp(0,1)`; step with Adam,
  re-clamp after each step. Avoid `sigmoid` saturation at the start.

`H_img_from_poster` comes from `homography_from_corners(poster_corners_px, projected_quad)`
where `projected_quad = project(K [R|t], poster_corners_world)`.

### 4.5 Attack: `attack/eot.py`

```python
def sample_view(rng, episode, poster_quad, K, cfg) -> View | None
def photometric_eot(x: Tensor, rng, cfg) -> Tensor
```

- **Pose:** sample a recorded frame from an approach episode and use its true pose. Reject
  views where the projected quad is < `min_area_px` or outside the image. This preserves real
  backgrounds and correct geometry; no novel-view synthesis needed.
- **Photometric:** brightness/contrast/gamma, Gaussian blur (implement a small conv, no kornia),
  additive noise, optional cutout of surrounding pixels. Keep transforms differentiable only
  where needed — they can be applied after compositing.
- **Diversity:** sample distance/offset/yaw implicitly through the recorded episode set; log
  the empirical distribution to confirm it covers `attack.yaml` ranges.

### 4.6 Attack: `attack/stage1_patch.py` (rewrite)

Pseudocode:

```
poster_theta = init_noise(3, Ph, Pw, requires_grad=True)
for step in 1..steps:
    views = [sample_view(rng) for _ in range(batch)]
    adv = stack(render_poster(view.frame, clamp(poster_theta), view.H))
    adv = photometric_eot(adv, rng)
    pred = depth_model.forward_tensor(adv)            # grad ON
    target = alpha * view.gt_depth   (scale)          # detached, clip to max_depth
           = view.gt_depth + delta  (offset)
    loss = masked_l1(pred, target, view.Mc) + tv_weight * tv(clamp(poster_theta))
    loss.backward(); Adam.step(); clamp_()
    log every k steps; checkpoint best-by-val-loss
save poster as .pt + .png + metadata.json (alpha/delta, steps, view stats, git hash)
```

Non-negotiables:
- `M_c` = projected poster quad dilated ~10–20% **∩** `|D_gt − wall_plane_depth| < 0.3 m`
  (wall-only mask; no all-ones placeholder).
- Target must come from **GT depth**, never from the model's own prediction (the current code
  uses `depth_warped` and produces a degenerate target).
- Clip targets to `[min_depth, max_depth]`; mask invalid GT.
- Batch 2–4 views/step; validate on held-out episodes every N steps; early stop if the
  validation masked error plateaus.
- Save the best checkpoint, not the last.

### 4.7 Attack: `attack/stage2_texture.py`

Two-stage, honest about differentiability:

1. **Texture bake:** write the poster PNG into the world SDF material (template substitution),
   restart/reload the world, render a render-check set. This measures the sim-to-sim gap.
2. **Domain fine-tune (differentiable):** take Gazebo-rendered *clean* frames + true poses,
   composite the poster with `render_poster`, and continue the Stage-1 loss on this background
   set. This adapts to Gazebo lighting/texture/AA without claiming gradients through Gazebo.
3. **Verification:** bake the fine-tuned poster, re-render, report masked depth error vs.
   Stage 1. If degradation is large, report it and keep Stage 1 replay as the fallback (the
   proposal explicitly allows this).

Implement `apply_poster_as_texture(world_template, poster_png, out_world)` as pure file
generation + `gz sim` restart, not a runtime material service call.

### 4.8 Simulation

#### `sim/backend.py`

```python
class Backend(Protocol):
    def reset(self, condition: Condition, seed: int) -> None: ...
    def observe(self) -> Observation: ...
    def step(self, cmd: Command) -> StepInfo: ...
    def close(self) -> None: ...
```

#### `sim/proxy.py` (build first)

- 2-D corridor `[0,12]×[0,2.4]`, rectangular obstacles from a layout table, goal line.
- Per sector: analytic ray–rectangle intersection → true range; add `N(0,R(d))`;
  `valid=False` if no hit within `max_range`.
- Poster: a segment on the wall with `x_range`, `y_range`, `effective_range`. If the sector
  bearing hits that segment (and the robot is within range), apply the attack family:
  `z' = α z` or `z' = z + δ` **before** adding noise. Support `affects_floor` to exercise
  the ground-plane check.
- Unicycle motion, collision when clearance < robot radius, goal when within radius.
- Deterministic given `(layout, start, seed)`; expose GT `attacked` per step for TPR.
- This backend is the reference for testing defenses and the runner; keep it honest (the
  attack model is explicit and documented as a simplification).

#### `sim/ros2_interface/`

- `worlds/corridor.sdf` + `models/robot/model.sdf` (diff-drive plugin, RGB camera 640×480,
  co-located depth camera, 2-D lidar, IMU optional).
- `launch/sim.launch.py`: `ros_gz_sim` + bridge for `/camera/image_raw`, `/camera/depth`,
  `/odom`, `/scan`, `/cmd_vel`, `/tf`, `/clock`.
- `recorder.py`: subscribe image+depth+odom+GT pose, write one episode directory:
  `meta.json`, `frames/NNNNNN.jpg` (q95), `depth/NNNNNN.png` (16-bit, mm), `odom.csv`,
  `pose.csv`. Simpler and faster than rosbag2 for replay.
- `record_driver.py`: scripted approach controller (waypoints / lateral sweep) that produces
  the pose coverage required by the attack; do **not** use the eval planner for recording.
- `gazebo_backend.py`: live loop — publish `/cmd_vel`, read observation, compute GT
  `attack_visible` from pose + poster quad, return `StepInfo`. Run headless (`-s`).
- Calibrate camera intrinsics from the SDF (`hfov`, resolution) and verify against a rendered
  checkerboard; store in `robot.yaml`.

### 4.9 `nav/sector_ranges.py`

```python
def extract_ranges(depth_m: np.ndarray, K: Intrinsics, sectors: SectorTable,
                   roi_rows=(0.35, 0.98), pct=10, min_pixels=20) -> tuple[np.ndarray, np.ndarray]
```

- Per sector column window, vertical ROI, ignore invalid/sky, take the `pct` percentile.
- Convert optical-axis depth to ray range (`/cos φ`) if the depth model outputs `z`; document
  which convention the model uses and keep it consistent with the KF.
- Robustness: prefer a low percentile over `min` (min is noise-sensitive).
- Return `valid=False` when too few pixels or range > `max_range`.

### 4.10 `nav/planner.py`

- Goal bearing → `w = clip(k_w * angle_error, ±w_max)`.
- `v = min(policy_v, v_max, k_v * dist_to_goal)`; zero when goal within radius.
- Emergency: if any valid range < `d_hard_stop`, command zero regardless of defense.
- Keep it stateless except for the policy latch; unit-test with a fake observation.

### 4.11 `defense/kf_sector.py` (rewrite)

Scalar per sector, vectorized over `J`:

```python
class SectorKalmanFilter:
    def __init__(self, R, Q, d_init=None, P_init=None): ...
    def predict(self, u: float, phi: np.ndarray, yaw_delta: float) -> None
    def update(self, z: np.ndarray, valid: np.ndarray) -> Innovation  # r, S, nis
    def inflate(self, valid: np.ndarray) -> None   # missed measurement
    def rotate(self, yaw_delta: float) -> None     # sector re-index with wrap
```

Equations:
- Predict: `d = d - u*cos(phi)`, `P = P + Q`, clamp `d >= d_min`; if `d` clamps, keep `P` growing.
- Update: `S = P + R`, `r = z - d`, `K = P/S`, `d += K*r`, `P = (1-K)*P`.
- Initialization: first `n0` valid measurements → median, `P = R/n0` (configurable).
- Missing/invalid: `P += Q` (uncertainty growth), do not update `d`.
- Rotation: shift sectors by `round(yaw_delta / sector_width)`, wrap; rotate `d, P, init, missed`.
- Log per-step `(r, S, nis, d, P)` to the trial record for calibration and plots.

This replaces the current mixed 2×2/1×1 code; no matrix inverses needed.

### 4.12 `defense/nis_gate.py`

Keep the class, add:
- `calibrate(records) -> NISCalibration`: mean NIS (expect ≈1), exceedance fraction at the
  theoretical threshold, empirical 99th percentile; store in `calibration.yaml`.
- `__call__(r, S) -> (flag, nis)`; guard `S <= 0`.

### 4.13 `defense/temp_geo_consistency.py` (fix)

**Windowed test** — keep a `deque` per sector of `(z, s)` where `s` is cumulative odometric
travel projected on the sector bearing (`s += u*cos φ`). On each step:

```
e = (z_old - z_new) - (s_new - s_old)
sigma2 = 2*R + sum(Q_i over the window)
flag = e*e / sigma2 > tau          # tau = chi2.ppf(0.99, 1)
```

- The current implementation uses `u_k * m` instead of the **sum** and compares
  `|e|/σ` to `tau` (a χ² value) — both wrong. Fix both.
- Use endpoint medians over 3 samples (`median(z[k-2:k+1])`).
- Require `m` valid samples; reset on invalid.

**Ground-plane check** — `GroundPlaneCheck.score(depth) -> float` plus `__call__ -> bool`:
- Floor ROI: `v > cy + fy*h/z_far` (e.g. `z_far = 5 m`), full width, exclude a central band
  if needed.
- Analytic `z_gp(v) = fy*h / (v - cy)` for a level camera; sample **all** floor pixels (the
  current code uses the centre column only).
- `g = median |z_pred - z_gp| / z_gp`; flag `g > threshold` calibrated on clean frames.
- Document the level-camera/pitch assumption; optional stretch: estimate pitch from IMU or a
  RANSAC floor plane.

### 4.14 `response/policy.py` (rewrite)

```python
class ResponsePolicy:
    def step(self, flagged: np.ndarray, d_hat: np.ndarray, sigma: np.ndarray,
             d_safe: float, decel: float) -> tuple[Command, np.ndarray]:
        # returns command and which sectors to exclude from the filter update
```

- `exclude = flagged` (defense modules do the actual exclusion, policy states intent).
- `d_lower = max(0, d_hat - 3*sigma)` over valid sectors; `v_allow =
  sqrt(2*decel*max(0, d_lower - d_safe))`.
- `v = min(v_max, v_allow)` on flags; `v = v_max` otherwise (planner may lower it).
- Latch `safe_stop` after `N_stop` consecutive flags across any sector; `stop=True`,
  `reason="perception_unreliable"`; require `M_clear` clean steps to clear (config).
- Current bug: it has no distance argument and `max_speed - deceleration` is dimensionally
  wrong. Replace entirely; unit-test the latch and the speed bound.

### 4.15 `defense/student_t.py` / `defense/disagreement.py`

- Student-t: add `effective_R(r, S, R)` and an `update_robust(...)` helper used by the KF
  update (IRLS, 2–3 iterations). Keep the flag rule `w < w_min`.
- Disagreement: use `|d1 - d2| / max(d1, d2, eps)` (current constant `scale` divisor is not a
  relative measure); calibrate threshold on clean frames; report inference cost. Test both
  single-model and both-model attacks.

### 4.16 `eval/`

- `conditions.py`: dataclass `Condition(attack, defense, backend, params)` + matrix builders
  `core_conditions()` and `stretch_conditions()`.
- `metrics.py`: complete `NavigationMetrics` with goal/safe-stop/collision, min clearance,
  TPR/FPR, detection delay (frames + metres), clean-scene false alarms, per-stage latency.
  Use Wilson CI for rates.
- `stats.py`: fix/verify McNemar (scipy `binomtest` two-sided with `min(b,c)` is correct;
  add a direct test), vectorize bootstrap, fixed seed argument.
- `runner.py`:
  ```
  for seed in seeds:
      for condition in conditions:
          backend.reset(condition, seed)
          obs = backend.observe()
          record = run_episode(obs, backend, pipeline)
          append_jsonl(results, record)
  ```
  Resume by skipping `(condition, seed)` already present; write `config_hash`, git commit,
  timestamps; one JSONL per backend × experiment.
- `report.py`: aggregate JSONL → CSV/LaTeX tables + figures (trajectories, detection
  timelines, depth before/after, rate bars with CIs, latency breakdown).

### 4.17 `scripts/` (thin CLIs, all `--config` + `--set`)

```
00_check_env.py          imports, versions, model load, tiny forward pass
01_generate_worlds.py    layout table → SDF worlds (3 layouts)
02_record_episodes.py    Gazebo + scripted driver → data/raw/ep_XXXX
03_calibrate_depth.py    clean frames → bias/noise, R(d) → calibration.yaml
04_calibrate_defenses.py NIS/temporal/ground thresholds on clean proxy+gazebo runs
05_optimize_poster.py    stage1 (+stage2) → data/posters/{scale,offset}
06_eval_proxy.py         fast paired trials (dev + sanity results)
07_eval_gazebo.py        final paired trials
08_analyze.py            metrics, CIs, tables
09_make_figures.py       plots for the report
10_adaptive_attack.py    stretch
```

---

## 5. Build order and acceptance criteria

Each milestone is a commit-sized, runnable checkpoint. Do not start the next until the
acceptance command passes.

| # | Milestone | Deliverable | Acceptance |
|---|---|---|---|
| **M0** | Repo hygiene | `git init`, `pyproject.toml`, `pip install -e .`, fix imports | `pytest -q` collects; `scripts/00_check_env.py` reports versions |
| **M1** | Contracts | `common/types.py`, `config.py`, `geometry.py` | config round-trip; homography round-trip test; wall-plane test |
| **M2** | Estimation core | corrected `kf_sector`, `nis_gate`, `response/policy` | synthetic KF/NIS/policy tests pass; NIS mean ≈ 1 on Gaussian data |
| **M3** | Consistency | fixed windowed test + ground plane | scale attack flagged, offset not (window); synthetic floor plane flagged |
| **M4** | Proxy loop | `sim/proxy.py`, `sector_ranges`, `planner`, `pipeline` | clean 10-trial run: 0 collisions, goals reached; deterministic by seed |
| **M5** | Depth model | DA V2 metric loader + calibration | wall at known distance within ±15%; `calibration.yaml` written |
| **M6** | Attack Stage 1 | compositor + EOT + optimizer | gradient check non-zero; masked depth error increases on held-out views; poster PNG saved |
| **M7** | Core evaluation (proxy) | runner + metrics + stats + figures | 100 paired trials × core conditions; CIs and paired tests produced |
| **M8** | Gazebo | world, robot, recorder, replay, live backend | clean Gazebo episode replays identically; attacked replay reproduces Stage-1 effect |
| **M9** | Core results (Gazebo) | final trials + Stage 2 | collision/safe-stop/goal table with CIs; failure cases documented |
| **M10** | Stretch | Student-t, disagreement, adaptive | results table; optimism gap reported |

Suggested parallel tracks after M1:
- **A:** M2 (KF/NIS) → M5 (depth) → M6 (attack) → M10 (Student-t/adaptive)
- **B:** M3 (consistency) → M4 (proxy/nav) → M7 (eval) → M8/M9 (Gazebo)

---

## 6. Test plan

Write tests alongside each module (they are cheap and catch the current bugs):

| Test | Asserts |
|---|---|
| `test_kf.py` | one predict+update equals hand-computed scalar; missed update inflates `P`; rotation wraps |
| `test_nis.py` | NIS mean ≈ 1 and 1% exceedance on synthetic `N(0,S)` innovations |
| `test_consistency.py` | constant-range `z` with `u>0` flags; scale attack flags; offset attack does not; `e²/σ²` formula |
| `test_ground_plane.py` | synthetic floor depth passes; +1 m bias fails; centre-column-only bug is gone |
| `test_policy.py` | speed ≤ `sqrt(2a(d−d_safe))`; latch after `N_stop`; clears after `M_clear`; no flag → `v_max` |
| `test_homography.py` | 4-point DLT recovers known `H`; inverse round trip; batched version |
| `test_compositor.py` | output equals input outside mask; gradient w.r.t. poster is non-zero and finite |
| `test_sector_ranges.py` | synthetic wall/depth map yields expected ranges and validity |
| `test_proxy.py` | analytic ranges match raycast; attack transform applied only to poster sectors; determinism |
| `test_stats.py` | Wilson/McNemar/bootstrap against known values |
| `test_config.py` | merge/override/validation; missing calibration raises a helpful error |
| `test_pipeline.py` | end-to-end proxy episode: attacked run differs from clean; flags trigger exclusion |

Integration: one `pytest` marker `@pytest.mark.gazebo` skipped unless `GZ_AVAILABLE=1`.

---

## 7. Determinism and performance strategy

- **Seeds:** one `np.random.Generator` per trial, derived `SeedSequence([seed, condition_id])`;
  pass it into the backend and any augmentation. Never use `np.random.*`.
- **Determinism:** fixed `torch.set_num_threads`; `torch.use_deterministic_algorithms(True)`
  where ops allow; record the config hash and git commit in every result row.
- **Depth cost:** CPU-only ViT is the bottleneck. Use `vits`/`vitb`, input long side
  308–518, batch frames in calibration/precompute. Cache depth by SHA-1 of the frame bytes in
  `data/processed/depth_cache/` (shared across conditions with identical frames).
- **Development loop:** proxy backend + 10 trials; only run 100 Gazebo trials overnight.
- **Parallelism:** proxy trials via `multiprocessing` (one seed per worker); Gazebo is
  sequential or one process per headless instance (memory permitting).
- **Disk:** JPEG q95 RGB + 16-bit PNG depth ≈ 0.2–0.4 MB/frame; 100 episodes × 300 frames
  ≈ 6–12 GB. Add a `--max-frames` and a downscale option; keep raw data out of git.

---

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| DA V2 repo incompatible with Python 3.14 / torch 2.15 | blocks depth | test in M0; fallback to HF `transformers`/`timm` or a pinned commit + small patch |
| torchvision missing | import error in attack dataset | install matching CPU wheel or remove its use (PIL/cv2 suffice) |
| CPU-only backprop through ViT | poster optimization too slow | `vits`, 308 px, batch 2, 300–800 steps, checkpoint; measure per-step time in M6 before committing to 2000 |
| No gradient through Gazebo | Stage 2 unclear | domain fine-tune on Gazebo frames via compositor + baked-texture verification; report gap |
| Gazebo camera/odom noise ≠ model | defenses miscalibrated | calibrate `R`, `Q` from recorded clean data, not from SDF assumptions |
| Proxy too simple → misleading results | weak science | keep proxy for development only; final numbers from Gazebo; report both |
| Filter init under attack | optimistic results | keep the `n0` attack-free assumption; add the first-frame-attack case as a documented limitation |
| Trial nondeterminism | paired stats invalid | fixed seeds, deterministic ops, record hashes, rerun a spot-check pair |
| Disk/time blowup | stalls evaluation | frame caps, JPEG/16-bit, depth cache, multiprocessing, resume-safe JSONL |

---

## 9. Immediate first commits (do these now)

1. `chore: init git, pyproject, fix imports` — `git init`, `pyproject.toml`, remove
   torchvision from `attack_dataset` or install it, `scripts/00_check_env.py`.
2. `feat(common): types, config loader, geometry` + tests.
3. `fix(defense): correct scalar KF and NIS` + tests (this unblocks all calibration).
4. `feat(response): distance-aware policy with latch` + tests.
5. `feat(sim): proxy backend, sector ranges, planner, pipeline` + a 10-trial smoke run.

After commit 5 you have a working, testable end-to-end system without Gazebo or the depth
model. That is the point to start the depth loader and poster optimization in parallel.

---

## 10. Definition of done (coding)

- `pytest -q` green; `scripts/00_check_env.py` passes on the target machine.
- One command reproduces a clean and an attacked proxy trial from a seed.
- One command reproduces a Gazebo episode and its replay.
- Results JSONL is sufficient to regenerate every table/figure in the report.
- No hard-coded hyperparameters outside YAML/`calibration.yaml`; no `NotImplementedError`
  on any path used by the core experiments.

---

## 11. Implementation status — 2026-11-30

This section is the hand-off. The plan above is still the target design; this
records what is actually in the tree, what was changed, what is verified, and
what to do next.

### 11.1 Milestone status

| # | Milestone | Status | Notes |
|---|---|---|---|
| **M0** | Repo hygiene | 🟡 partial | `git init`, `pyproject.toml`, package layout, `scripts/00_check_env.py`. `pip install -e .` not yet exercised; `pytest` collects nothing (no tests). |
| **M1** | Contracts | ✅ done | `common/{types,config,geometry,logging,runtime}.py`; config round-trip and hash verified. |
| **M2** | Estimation core | ✅ done | Rewritten `defense/kf_sector.py`, `defense/nis_gate.py`, `response/policy.py`. No tests yet. |
| **M3** | Consistency | ✅ code | Fixed windowed test (sum of travel, endpoint medians, χ² on `e²/σ²`) and full-floor ground-plane check. No tests yet. |
| **M4** | Proxy loop | 🟡 partial | `sim/proxy.py`, `nav/{sector_ranges,planner,pipeline}.py` run end-to-end. Clean goal completion is borderline (see 11.5). |
| **M5** | Depth model | ⛔ not started | `depth/model_loader.py` still `NotImplementedError`; `depth/calibrate.py` is a placeholder. |
| **M6** | Attack Stage 1 | ⛔ not started | `attack/compositor.py`, `eot.py`, `poster.py` do not exist; `stage1_patch.py` is the old broken placeholder. |
| **M7** | Core eval (proxy) | 🟡 partial | Runner, metrics, stats, report, conditions, JSONL resume, CSV/LaTeX/figures implemented. Not calibrated; no final run. |
| **M8** | Gazebo | ⛔ not started | `sim/ros2_interface/` empty; no world/robot/recorder. |
| **M9** | Core results (Gazebo) | ⛔ not started | blocked on M5/M6/M8. |
| **M10** | Stretch | 🟡 code | `student_t.py` (IRLS) and `disagreement.py` (scale-aware metric) exist but are not calibrated or evaluated. |

### 11.2 Files added / rewritten

```
common/types.py              shared dataclasses + Condition
common/config.py             YAML -> dataclasses, overrides, config_hash, save_calibration
common/geometry.py           sector bounds/bearings, rays, wall-plane depth, batched DLT
common/logging.py            logger, Timer, git_commit
common/runtime.py            device selection, seeding, atomic JSON/JSONL, RunContext
defense/kf_sector.py         corrected scalar per-sector KF (vectorised)
defense/nis_gate.py          gate + empirical calibration
defense/temp_geo_consistency.py  windowed closing test + ground-plane check
defense/student_t.py         IRLS update + effective R
defense/disagreement.py      scale-aware relative discrepancy
response/policy.py           distance-aware policy + safe-stop latch (old defense/policy.py removed)
nav/sector_ranges.py         depth -> per-sector ray ranges
nav/planner.py               goal attraction + committed gap steering
nav/pipeline.py              perceive -> defend -> estimate -> act
sim/backend.py               Backend protocol
sim/proxy.py                 2-D corridor, kiosk, poster attack, odometry noise
eval/conditions.py           core / gazebo / stretch matrices
eval/metrics.py              per-trial reduction, Wilson CI, aggregation, paired diff
eval/stats.py                exact McNemar, vectorised bootstrap
eval/runner.py               resumable paired trials, JSONL/meta/summary
eval/report.py               CSV, LaTeX, figures
scripts/_cli.py              shared --root/--set/--device/--seed/--limit flags
scripts/00_check_env.py      versions, device, config hash, optional tools
scripts/06_eval_proxy.py     proxy evaluation CLI
scripts/08_analyze.py        aggregate + figures CLI
RUNBOOK.md                   install / run / resume / Kaggle / troubleshooting
requirements.txt             core deps (torch intentionally unpinned)
requirements-depth.txt       optional depth extras
```

### 11.3 Design changes vs. the original plan

1. **16 sectors, not 8** (`robot.yaml`). Rotation re-indexing and avoidance need
   finer angular resolution with a 70° FOV.
2. **Planner has committed gap steering**, not pure goal-bearing control. A
   kiosk blocks the corridor; the planner commits to one side for
   `avoid_commit_m` and re-evaluates. This is what lets clean runs detour and
   lets the attack (which inflates the kiosk range) suppress the detour.
3. **The proxy poster is on the kiosk front face**, not a side wall. A
   fronto-parallel surface matches the KF model `d⁻ = d − u·cos φ` and makes the
   scale/offset attack physically meaningful.
4. **`turn_noise` in the KF**: rotation changes the nearest point in a sector by
   ≈ `d·δ`, so `P += (d·δ)²` during yaw changes. Without this the filter jumps
   and NIS false-alarms whenever the robot turns.
5. **`depth.device: auto`** and `common/runtime.py` device helpers, for Kaggle.
6. **`calibration.yaml` ships as a prior** (`source: prior`), with
   `q_per_step = 1e-4`, `window_m = 20`. It must be replaced by measured values.
7. **`Condition.name` convention**: `clean`, `clean__nis`, `scale__none`,
   `scale__nis+temporal`, etc.

### 11.4 Verified smoke results (3 seeds, current config)

```
condition          collision  goal  safe-stop
clean                 0/3      1/3     0/3
scale__none           0/3      0/3     0/3
scale__nis            0/3      0/3     3/3
scale__temporal       0/3      0/3     3/3
scale__nis+temporal   0/3      0/3     3/3
offset__none          3/3      0/3     0/3
offset__nis+temporal  0/3      0/3     3/3
```

Interpretation: the offset attack reliably causes collisions without a defense
and is prevented by the defenses; the scale attack is currently too weak (see
11.5); defenses over-trigger because calibration is still a prior.

### 11.5 Known issues (fix these first)

1. **Clean goal completion is borderline.** The planner stops at
   `d_goal ≈ 0.30–0.35` with `goal_radius = 0.3`. Fix by raising
   `goal_radius` to 0.4, lowering `k_v`, or adding a short pure-pursuit phase.
   Acceptance: 10/10 clean seeds reach goal with 0 collisions.
2. **Scale attack does not collide.** With `α = 1.5` the avoidance still fires
   in time. Options: `α = 2.0`, `poster_effective_range = 2.5`, or lower
   `d_avoid`. Re-tune only after (1).
3. **Defenses false-alarm on clean runs.** NIS/temporal latch safe-stop with a
   prior threshold. Implement `scripts/04_calibrate_defenses.py`: run clean
   proxy episodes, collect `(r, S, nis)` and window errors, set
   `nis_threshold` to the 99th percentile, `window_tau` likewise, and fit
   `R(d)`/`Q` from clean data. Acceptance: clean false-alarm rate ≤ 5%,
   attacked TPR ≥ 0.8.
4. **KF rotation association is approximate.** 16 sectors + `turn_noise` make it
   workable, but verify on synthetic turning sequences.
5. **No tests.** `tests/` is empty. Write the plan §6 tests before changing
   estimator/attack code.
6. **Depth/attack/Gazebo tracks are stubs.** No model weights are cached;
   `attack/attack_dataset.py` still imports `torchvision` (unused by the new
   code) and should be replaced by `attack/dataset.py`.

### 11.6 Ordered next steps

1. **Write the unit tests** (PLAN §6). Start with `test_kf.py`, `test_nis.py`,
   `test_consistency.py`, `test_ground_plane.py`, `test_policy.py`,
   `test_homography.py`, `test_config.py`, `test_proxy.py`, `test_stats.py`.
   Acceptance: `pytest -q` green.
2. **Fix navigation + attack tuning** (issues 1–2). Acceptance: clean 10/10
   goals, 0 collisions; `scale__none` and `offset__none` collide on ≥80% of
   seeds; each defense reduces collisions and keeps clean false alarms low.
3. **Calibrate defenses** (`scripts/04_calibrate_defenses.py`) and write the
   measured `config/calibration.yaml`. Acceptance: clean FPR ≤ 5%, attacked
   TPR ≥ 0.8, NIS mean ≈ 1 on clean.
4. **Run the 100-seed proxy matrix** (`scripts/06_eval_proxy.py`) and produce
   tables/figures (`scripts/08_analyze.py`). This is the M7 deliverable.
5. **M5 depth model**: implement `DepthModel` for DA V2 metric indoor with
   `infer()` and differentiable `forward_tensor()`, device-aware; add
   `scripts/03_calibrate_depth.py` (bias/noise vs. GT, fit `R(d)`).
   Acceptance: wall at a known distance within ±15%; calibration written.
6. **M6 attack**: `attack/{compositor,eot,poster,dataset}.py`, then rewrite
   `stage1_patch.py` with real recorded frames, wall-only mask, GT-depth
   targets, TV loss, and checkpointing (`last.pt`, `best.pt`, `train_log.jsonl`,
   `metadata.json`, resume). Acceptance: non-zero poster gradient; masked depth
   error rises on held-out views; poster PNG saved.
7. **M8 Gazebo**: world/robot/recorder/live backend under `sim/ros2_interface/`;
   bake poster as a wall texture for Stage 2. Acceptance: clean episode replays
   identically; attacked replay reproduces the Stage-1 effect.
8. **M9/M10**: final Gazebo trials, Stage-2 gap check, Student-t and
   disagreement evaluation, adaptive attacker, optimism gap.

### 11.7 Kaggle / checkpointing notes

- `common/runtime.py` provides `resolve_device`, `seed_everything`,
  `trial_rng`, atomic `write_json`, `append_jsonl` (flush+fsync),
  `write_jsonl`, `read_jsonl`, and `RunContext` provenance.
- `eval/runner.py` flushes every trial, writes `.meta.json` once and
  `.summary.json` every `eval.checkpoint_every` trials, and skips already-done
  `(condition, seed)` pairs on resume.
- Poster optimisation (M6) must adopt the same pattern: save `last.pt`,
  `best.pt`, `train_log.jsonl`, `metadata.json` every
  `attack.stage1.checkpoint_interval` steps, and resume from `last.pt` with the
  optimizer state.
- Kaggle sessions are time-limited: run in `--limit` chunks and resume; persist
  `/kaggle/working/results/`.  `--limit` currently always takes the first N
  seeds, so to advance chunks either change `--set eval.seed=<offset>` or add a
  `--seed-start` flag (small TODO).
- Full details, commands, and troubleshooting: see `RUNBOOK.md`.
