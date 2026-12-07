# Task List — Adversarial Depth Estimation for Mobile Robot Navigation

For the December 7 status and presentation priorities, see [README.md](README.md#presentation-status-and-next-steps) and [REPORT.md](REPORT.md#presentation-runs-on-7-december-2026). The milestone notes below preserve the original planning snapshot.

Derived from `Mobile_Robotics_Project_Proposal.pdf` and an audit of the current
`mobile_adv_depth/` skeleton (Nov 30).

**Legend**
- **P0** = blocks everything else · **P1** = core deliverable · **P2** = stretch
- **Owner:** A = depth / attack / estimation, B = sim / navigation / consistency / eval, AB = joint
- Status reflects the original November 30 audit.

---

## Phase 0 — Fix the skeleton before building on it (P0)

The repository is a scaffold: configs, interfaces, and docstrings exist, but almost nothing
runs end-to-end. Fix these first so later work has a working base.

- [ ] **P0 · A** Wire `depth/model_loader.py`: download/load Depth Anything V2 **metric indoor**
      weights, correct preprocessing (resize/normalize), metric output post-processing, CPU
      inference. Currently `_load_model()` raises `NotImplementedError`.
- [ ] **P0 · A** Rewrite `attack/stage1_patch.py::composite_patch`: it currently warps the
      *frame* by an identity grid and ignores the patch. Needs a differentiable inverse
      homography sampling the **poster** into the wall quad, plus a soft mask/alpha blend and
      correct border handling.
- [ ] **P0 · A** Rewrite `attack/stage1_patch.py::optimize_patch`: it is a placeholder with
      undefined `M1`, random dummy frames, identity homography, and — critically — depth is
      computed under `torch.no_grad()`, so **no gradient ever reaches the poster**. Replace with
      real recorded frames, EOT sampling, differentiable depth forward pass, masked L1 against
      `alpha * D_gt` / `D_gt + delta`, and TV loss.
- [ ] **P0 · A** Rewrite `defense/kf_sector.py`: it is internally inconsistent (2×2 `P` but
      `H = [[1]]`, `_predict` subtracts `wk` twice, `update` references undefined `dk_prev`,
      `_P` never initialized, `Sk = P @ P.T + R` is wrong). Implement the scalar per-sector KF
      exactly as Eq. (1): predict `d⁻ = d − u·cos φ`, `P⁻ = P + Q`; update with `S = P⁻ + R`,
      `K = P⁻/S`, `d = d⁻ + K·r`, `P = (1−K)P⁻`.
- [ ] **P0 · A** Fix `attack/attack_dataset.py`: missing `numpy as np` and `PIL.Image`
      imports; `load_frame` is not used consistently with `torchvision` import.
- [ ] **P0 · AB** Add a config loader (`config/` YAMLs are currently read by nothing) and remove
      hard-coded hyperparameters from modules.
- [ ] **P1 · B** Populate the empty `sim/`, `scripts/`, `tests/`, `response/` directories or
      remove them from the intended structure. Nothing references them yet.

---

## Phase 1 — Freeze interfaces and the estimation model (P0, joint, do before parallel work)

- [ ] **P0 · AB** Write one interface spec (a short `docs/interfaces.md`): frame/odom message
      rate, camera intrinsics + extrinsics, sector layout, coordinate conventions, depth units,
      range extraction output, flag type, response command type, trial record schema.
- [ ] **P0 · AB** Fix the shared state-estimation model in writing: scalar per-sector `d_k`,
      `Q_k` from odometry noise, `R` calibration procedure, filter initialization from the first
      `n0` attack-free measurements, sector re-assignment on heading change.
- [ ] **P0 · AB** Fix the common response policy and its parameters (`N_stop`, speed rule using
      `d̂ − 3σ` and max deceleration) **before** main experiments. These must be identical across
      all defenses.
- [ ] **P0 · AB** Freeze evaluation protocol: 100 paired trials, shared seeds, randomized start
      pose / lateral offset / obstacle layout / poster placement, list of conditions.

---

## Phase 2 — Simulation and data capture (B)

- [ ] **P0 · B** Build the Gazebo corridor world: straight corridor, at least 3 obstacle
      layouts, textured walls/floor, lighting; save under `sim/gazebo_world/`.
- [ ] **P0 · B** Build the robot model: differential-drive base, monocular RGB camera at known
      height `h`, wheel odometry with configurable noise/drift, and an **oracle 2D lidar**
      (evaluation/baseline only, never fed to the defense/nav stack).
- [ ] **P0 · B** ROS 2 Lyrical launch + bridge: publish `/camera/image_raw`, `/odom`, `/tf`,
      `/scan`; expose ground-truth pose and depth via a separate eval-only topic/file.
- [ ] **P0 · B** Recorder node/tool: save synchronized `(rgb, odom, gt_pose, gt_depth)` episodes
      to `data/raw/` in a documented format (e.g. MCAP + per-frame arrays).
- [ ] **P1 · B** Replay harness: load a recorded episode and feed frames+odom to the pipeline
      deterministically (needed for Stage-1 attacked-frame evaluation).
- [ ] **P1 · B** Calibration capture set: clean runs covering target distances/angles for depth
      bias/noise and `R` estimation.

---

## Phase 3 — Depth perception and calibration (A)

- [ ] **P0 · A** Integrate primary metric model (Depth Anything V2 metric indoor); document input
      size, normalization, output representation, min/max clipping.
- [ ] **P1 · A** Integrate second metric model (ZoeDepth or similar) for the stretch
      disagreement detector; measure its inference cost.
- [ ] **P1 · A** `depth/calibrate.py`: per-range bias and noise against simulator GT on a
      held-out clean set; fit `R(d)` if range-dependent; replace the hard-coded
      `estimate_odom_noise` placeholder with a fit to the simulator odometry noise model.
- [ ] **P1 · A** Record model choice, latency, memory, and depth-output representation for the
      report.

---

## Phase 4 — Perception → navigation pipeline (B)

- [ ] **P0 · B** Sector-range extraction: split depth map into `J` angular sectors, ROI per
      sector, robust lower-percentile range, invalid/NaN handling.
- [ ] **P0 · B** Reactive local planner: drive toward goal, keep safety distance, obey the
      common response policy's speed command, stop on persistent flags.
- [ ] **P1 · B** Collision / goal / safe-stop detection from simulator ground truth; minimum
      obstacle clearance per trial.
- [ ] **P1 · B** Define and implement the three baselines on the same interface:
      no-defense Gaussian filter, temporal median over ranges, oracle lidar ranges.

---

## Phase 5 — Defenses (core) (A + B)

- [ ] **P0 · A** NIS gate on the corrected KF: `NIS = r²/S`, χ² threshold (6.63 for 1 dof at
      99%); verify clean-run calibration (mean NIS ≈ 1, exceedance ≈ α); add empirical
      threshold fallback and report miscalibration.
- [ ] **P0 · A** Filter integration: flagged observation excluded, range propagated by odometry,
      covariance inflated (`P += Q` per skipped step).
- [ ] **P1 · B** Windowed closing test per Eq. (5): support **sum of odometric displacements over
      the window** (current code takes a single `u_k` and multiplies by `m`), endpoint medians,
      correct `σ_e² = 2R + ΣQ_i`, χ² threshold.
- [ ] **P1 · B** Ground-plane check: use a proper floor ROI/mask and the full analytic model
      (currently samples only the centre column); calibrate threshold on clean frames; confirm
      whether the poster influences floor pixels (this determines H2).
- [ ] **P1 · AB** Response-policy integration test: a flag must actually alter the command,
      exclude the update, inflate uncertainty, and trigger a safe stop after `N_stop`.

---

## Phase 6 — Adversarial poster attack (A)

- [ ] **P0 · A** Stage 1 dataset: sample approach trajectories/poses matching the threat model
      (start region, not exact trajectory).
- [ ] **P0 · A** Stage 1 optimizer: EOT over pose, scale, yaw, lighting; differentiable
      homography compositing; masked L1 only on the wall region `M_c`; TV regularization; both
      target families (`scale α=1.5`, `offset δ=1 m`); save poster to `data/posters/`.
- [ ] **P1 · A** Attack effectiveness report: masked depth error, error vs. distance and viewing
      angle, change in stop/collision distance.
- [ ] **P1 · A** Stage 2: apply poster as a Gazebo wall texture (currently
      `NotImplementedError`); fine-tune on Gazebo-rendered views over a wide pose set.
- [ ] **P1 · A** Sim-to-sim gap check; if Stage 2 is weak, keep Stage 1 replay results as the
      documented fallback and state the limitation.
- [ ] **P2 · A** Adaptive attacker: add `λ_c · L_cons` penalizing temporal-consistency
      violations over rendered sequences.

---

## Phase 7 — Evaluation harness and statistics (B)

- [ ] **P0 · B** Repeated-trial harness: 100 paired trials per condition, fixed shared seeds,
      randomized start/lateral offset/layout/poster placement, resume-safe result storage.
- [ ] **P0 · B** Conditions: clean (no poster, no defense + each defense for false alarms),
      attack no-defense (both families), attack + each core defense, attack + baselines.
- [ ] **P1 · B** Metrics: collision rate, safe-stop rate, goal completion, min clearance, depth
      error (masked/full), TPR/FPR/detection delay, clean-scene false-alarm rate, latency
      (added + total) and memory.
- [ ] **P1 · B** Statistics: Wilson 95% CI for rates; bootstrap CI for continuous metrics;
      paired differences with McNemar / paired bootstrap. Complete `eval/metrics.py`
      (detection delay, clean-scene FPR are missing) and verify `eval/stats.py` against SciPy.
- [ ] **P1 · B** Plots: depth predictions, detection timelines, trajectories, collision/safe-stop
      bars with CIs, cost breakdown.

---

## Phase 8 — Stretch components (P2, only after core results exist)

- [ ] **P2 · A** Student-t robust likelihood (`defense/student_t.py` exists; integrate into the
      filter, choose ν and `w_min`, report H3).
- [ ] **P2 · B** Depth-model disagreement detector (`defense/disagreement.py` exists): decide the
      scale-aware metric (current constant `scale` divisor is questionable), calibrate threshold,
      test single-model vs. both-model attacks, report extra inference cost.
- [ ] **P2 · AB** Defense combinations and the adaptive attacker; report the optimism gap.

---

## Phase 9 — Verification, documentation, report (P1, continuous)

- [ ] **P1 · AB** Unit tests in `tests/`: KF prediction/update vs. hand computation, NIS on
      synthetic Gaussian data, windowed test on synthetic scale/offset signals, ground-plane
      formula, homography round-trip, policy state machine, Wilson/McNemar values.
- [ ] **P1 · AB** Smoke test: one full clean trial and one attacked trial end-to-end in CI-like
      script under `scripts/`.
- [ ] **P1 · AB** `requirements.txt` hygiene (pin `torch` to an actually installable CPU build;
      confirm ROS packages), README quick-start, reproduction commands.
- [ ] **P1 · AB** Final report: system, methodology, results incl. defense failures, limitations
      (first-frame attacks, sim-to-sim gap, miscalibration), conclusions.

---

## Suggested execution order (critical path)

1. Phase 0 KF/loader fixes + Phase 1 interface freeze
2. Phase 2 Gazebo world/robot + recorder  →  Phase 3 depth calibration
3. Phase 4 sector ranges + planner + baselines
4. Phase 5 KF/NIS + temporal/geometric defenses + response policy
5. Phase 6 Stage 1 attack  →  Phase 7 harness and core results
6. Stage 2, then Phase 8 stretch, Phase 9 report

**Definition of core done:** a working simulated robot with camera + metric depth + odometry,
a scale and an offset poster, NIS and temporal/geometric defenses with one shared response
policy, baselines and an oracle, and 100 paired trials per condition with confidence intervals.
