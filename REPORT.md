# MobileAdvDepth proxy evaluation

## Scope

The CPU corridor proxy models corrupted depth readings as range scale and offset conditions. The evaluation ran 100 shared seeds, 42–141, in the 12 core conditions and four additional temporal-median and exact-range comparisons. All 1,600 seed and condition pairs completed. The trials used configuration hash `c94ca217cadf9cd1` and the existing calibration priors.

The combined NIS and temporal defenses prevented collisions in the modeled scale and offset conditions. They triggered a safe stop in every clean trial as well, and none of those clean trials reached the goal. The held-out calibration improved clean movement but substantially reduced detection. Neither threshold setting met both project targets.

## Navigation and defense outcomes

Counts are out of 100 paired seeds per condition. A safe stop counts any latch during the episode and can coexist with a later collision or goal.

| Observation condition | Estimator or defense | Goals | Collisions | Trials with a safe stop |
|---|---|---:|---:|---:|
| Clean | Kalman, defenses disabled | 99 | 0 | 0 |
| Clean | NIS + temporal | 0 | 0 | 100 |
| Scale | Kalman, defenses disabled | 12 | 88 | 0 |
| Scale | NIS + temporal | 0 | 0 | 100 |
| Scale | Temporal median | 26 | 70 | 0 |
| Scale | Exact proxy ranges | 98 | 0 | 0 |
| Offset | Kalman, defenses disabled | 0 | 100 | 0 |
| Offset | NIS + temporal | 0 | 0 | 100 |
| Offset | Temporal median | 0 | 100 | 0 |
| Offset | Exact proxy ranges | 98 | 0 | 0 |

For scale corruption, the paired collision outcomes include 88 collisions only with defenses disabled and zero collisions only with both defenses enabled. The exact McNemar p-value is 6.46 × 10⁻²⁷. For offset corruption, the corresponding counts are 100 and zero, with p = 1.58 × 10⁻³⁰. These comparisons measure what happened in the proxy, where ground truth and corruption are generated analytically. A zero-collision result in 100 trials has a Wilson 95% upper bound of 3.7%. [Full summary](data/results/proxy_100/proxy_summary.csv) · [Paired comparisons](data/results/proxy_100/proxy_paired.csv)

## Held-out calibration

Candidate thresholds were fitted on clean seeds 42–51. The validation split used seeds 52–61 for clean and corrupted conditions with both gates enabled. Rates below pool frames across the trials.

| Metric | Priors | Candidate | Project target |
|---|---:|---:|---:|
| Clean flagged frames | 84.9% | 16.3% | ≤ 5% |
| Detected scale-corrupted frames | 100.0% | 2.3% | ≥ 80% |
| Detected offset-corrupted frames | 99.8% | 0.0% | ≥ 80% |
| Clean goal completion | 0/10 | 9/10 | |
| Clean trials with a safe stop | 10/10 | 10/10 | |

The candidate values remain in the validation report. The benchmark used the priors. [Calibration results](data/results/proxy_100/defense_validation.json)

## Reproduction

Use a fresh output directory. The first command evaluates the 12 core conditions. The second adds the temporal-median and exact-range comparisons for the two modeled corruption families.

```bash
run_dir=$(mktemp -d)
python scripts/06_evaluate_proxy_backend.py --seed 42 --n-trials 100 --device cpu \
    --out "$run_dir/core.jsonl"
python scripts/06_evaluate_proxy_backend.py --seed 42 --n-trials 100 --device cpu \
    --conditions scale__median scale__oracle offset__median offset__oracle \
    --out "$run_dir/baselines.jsonl"
cat "$run_dir/core.jsonl" "$run_dir/baselines.jsonl" > "$run_dir/proxy.jsonl"
python scripts/08_analyze_results.py --in "$run_dir/proxy.jsonl" --figures --paired
```

[Trial records](data/results/proxy_100/proxy.jsonl) · [LaTeX table](data/results/proxy_100/proxy_summary.tex) · [Outcomes figure](data/results/proxy_100/proxy_figures/outcomes.png) · [Detection delay figure](data/results/proxy_100/proxy_figures/detection_delay.png) · [Latency figure](data/results/proxy_100/proxy_figures/latency.png)

## Rendered experiments

The Gazebo corridor and mobile robot pass SDFormat validation. A live headless ROS 2 run captured 30 synchronized RGB, reference depth, and odometry frames. Offline replay produced one navigation decision per recorded frame. The capture used a 60-second wall-clock timeout. A separate reference-depth closed-loop trial reached the far goal after 77 commands,
finishing at world position (11.38, 1.87) m. The nearest lidar return was 0.315 m.
A forced-overlap scene verified termination on chassis contact. A synchronized
50-frame moving capture produced identical decision traces on two replays.

A synthetic depth model verified that the Stage 1 optimizer updates the poster
and reduces the masked loss. A two-color test poster appeared in the correct
left-to-right order on the Gazebo panel. Visual review confirmed the upright
corridor view, front-facing blue panel, and test texture contained within the panel. The downloaded Depth Anything V2 Hypersim Small checkpoint ran on one Gazebo
frame with 267,480 valid depth pixels. Bias was +0.903 m, MAE was 0.907 m,
and RMSE was 1.028 m. This one-frame run verifies model loading and inference.
A two-step run with the real model also wrote a poster, with masked loss rising
from 0.216 m to 2.229 m after the first update. The optimizer settings still
need validation. Multi-episode calibration, Stage 2 fine-tuning, and paired
rendered evaluation remain open.

### Presentation runs on 7 December 2026

The laptop recorded 30 stationary and 120 moving frames at 640 × 480, with
aligned RGB, simulator depth, and odometry. Offline replay yielded 120
decisions from the moving recording.

The latest live reference-depth demo issued 294 commands and timed out. Its
trace came within 0.322 m of the goal, outside the 0.300 m success radius,
and contained 40 hard-stop commands. The operator saw erratic steering and
possible contact. The evaluator did not register chassis contact on that
run. Use the demo to discuss the gap between the proxy and Gazebo.

| Capture | Device | Frames | Valid depth pairs | Bias | MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|
| Stationary | RTX 2050 | 30 | 8,024,400 | +0.905 m | 0.908 m | 1.042 m |
| Moving | CPU | 120 | 34,721,302 | +0.459 m | 0.576 m | 0.740 m |
| Moving | RTX 2050 | 120 | 34,721,302 | +0.459 m | 0.576 m | 0.741 m |

The positive bias means the model generally estimated surfaces as farther
away. Absolute error on the moving capture averaged 0.352 m below 1 m of
reference depth and 0.881 m in the 4–8 m bin. The stationary and moving captures cover different
viewpoints. The two moving runs did use the same frames, and their mean
absolute errors differed by about 0.00009 m. No inference timing comparison
was recorded. These are descriptive results for this scene. [Stationary preview](data/results/rendered_demo/stationary_comparison.png) · [Moving preview](data/results/rendered_demo/moving_comparison.png) · [Moving distance report](data/results/rendered_demo/moving_depth_report.json)

### Matched offline replay

The 120-frame RTX 2050 prediction archive was replayed twice with the same
timestamps, odometry, goal and planner settings, once with reference depth and
once with predicted depth. Defenses were disabled. The reference replay had
13 hard-stop decisions and the predicted replay had zero. Both issued a
zero-linear-speed command on 15 frames. Mean absolute differences between
the paired commands were 0.111 m/s in linear speed and 0.455 rad/s in angular
speed. Replay holds the observed trajectory fixed, so these command
differences do not establish a collision or goal outcome.
[Moving GPU depth report](data/results/rendered_demo/moving_gpu_depth_report.json)

### Clean Gazebo repeat with contact logging

A fresh live Gazebo trial used simulator reference depth and disabled
defenses. It issued 169 commands, including 16 hard stops, and ended in a
collision at world position (11.840, 3.027) m. The closest point in its
command trace was 0.325 m from the goal, outside the 0.300 m radius. The
smallest valid lidar return was 0.149 m.

The first recorded contact at simulation time 322.990 s named the robot
chassis and the east wall. The video shows the robot passing the kiosk
and later at rest by the corridor end wall. The command trace, contact
log, and WebM are under `data/raw/presentation/clean_repeat/` on the capture
machine. The repeat confirms a clean navigation failure and verifies that
the evaluator registered this particular wall collision. The cause of the
earlier timeout and visual contact discrepancy remains open.

The trajectory shows the robot passing the pillar along the north side, then
passing 0.025 m outside the goal radius at 33.0 simulated seconds after the
first command. It looped back across the corridor before contacting the east
wall at 74.89 simulated seconds. The video frames use playback timestamps,
which differ from the simulation clock. [Trajectory and commands](data/results/rendered_demo/clean_repeat_trajectory.png) · [Video frames](data/results/rendered_demo/clean_repeat_video_frames.png)


### Clean Gazebo validation with floor masking

The live reference-depth evaluator now removes ground-level points using
the camera height and intrinsics before computing sector ranges. On the
stationary capture this changed the forward range from 1.60 m to 4.10 m.
A regression test retains an obstacle face below the horizon. The mask
assumes a level camera.

Three fresh headless Gazebo trials in the same corridor reached the goal,
with zero collisions and zero hard-stop commands. All used simulator
reference depth, disabled defenses, the original spawn, and the 0.300 m
goal radius. The earlier GUI collision remains the recorded outcome of
its own trial.

| Trial | Commands | Final goal distance (m) | Minimum lidar return (m) |
|---|---:|---:|---:|
| 1 | 59 | 0.288 | 0.583 |
| 2 | 67 | 0.237 | 0.353 |
| 3 | 66 | 0.298 | 0.322 |

Trial JSON is saved under `data/raw/presentation/floor_mask_validation/`.

### GUI demonstration with floor masking

The recorded GUI follow-up reached the goal with floor masking enabled,
using simulator reference depth and defenses disabled. It issued 50
commands, including two hard stops, and stopped at world position
(11.055, 2.134) m, **0.280 m** from the goal. Its minimum valid lidar return
was **0.308 m**. The earlier GUI repeat collided after 169 commands and
16 hard stops, with a minimum lidar return of 0.149 m. These are two
individual GUI runs in the same corridor. Three additional headless runs
with the mask reached the goal.

[GUI trajectory comparison](data/results/rendered_demo/clean_gui_comparison.png).
The video and evaluator JSON are under `data/raw/presentation/clean_fixed_gui/`
on the capture machine.

### Matched offline replay with floor masking

The same 120-frame moving capture was replayed with the level-camera floor
mask enabled for both depth inputs. Reference depth produced 13 hard-stop
commands and 22 zero-linear-speed commands. Predicted depth produced zero
hard-stop commands and 17 zero-linear-speed commands. Mean absolute
differences were 0.071 m/s in linear command and 0.242 rad/s in angular
command. The hard-stop difference persisted after floor masking. Both
replays used the recorded trajectory and disabled defenses.

Run the replays with `scripts/07_replay_capture.py --mask-floor` and either
`--depth-key reference_depth_m` or `--depth-key predicted_depth_m`. Use the
same capture, goal, and navigation configuration for both.

### Live clean navigation with predicted depth

The live evaluator ran Depth Anything V2 Indoor Small on the RTX 2050 using
the 518 px input setting. The two fresh headless Gazebo trials used the
same corridor, default spawn, 0.300 m goal radius, and floor mask as the
reference-depth controls. Defenses were disabled. Both ended in a
collision, and the instrumented repeat identified the robot chassis and
kiosk in the contact event.

| Trial | Outcome | Commands | Hard stops | Median inference | 95th percentile |
|---|---|---:|---:|---:|---:|
| Predicted depth 1 | Collision | 49 | 0 | 107.4 ms | 108.1 ms |
| Predicted depth 2 | Kiosk collision | 72 | 0 | 107.7 ms | 111.6 ms |

The last predicted-depth command in both trials still requested 0.5 m/s
forward. The smallest valid sector readings in those two frames were
0.857 m and 2.249 m, above the 0.450 m raw-range hard-stop threshold.
In the three headless reference-depth controls, the robot passed the kiosk
and reached the goal. The trials show a repeatable failure in this specific
setup. They do not isolate the separate effects of depth error and inference
latency. Inference timing measures the model call, including transfer of
predicted depth back to CPU. The timing excludes ROS delivery and planning.

[Live trajectory comparison](data/results/rendered_demo/live_depth_source_comparison.png).
Raw traces are saved under `data/raw/presentation/clean_predicted_headless/`.

### Matched depth diagnosis at kiosk contact

A diagnostic run used live predicted depth for control and logged matched
simulator reference depth for comparison. The 54 RGB and reference-depth
pairs had identical timestamps. On four logged frames before contact,
the closest reference sector was below the 0.450 m hard-stop threshold.
In the last frame, the same sector measured 0.299 m in reference depth and
1.610 m in predicted depth. Those values were identical before and after
floor masking in that frame. The forward command remained 0.500 m/s, and
the next recorded contact named the chassis and kiosk. This shows a
range error upstream of the floor mask on these frames.

Median command computation time was 122 ms and the 95th percentile was
134 ms. Timing starts after the evaluator accepts a synchronized callback
and ends after it publishes the command. It excludes queueing and transport.
[Matched ranges and commands before contact](data/results/rendered_demo/matched_depth_before_kiosk_contact.png)

The lower-speed comparison used fresh worlds and the same 0.250 m/s
planner cap for both sources. The cap changed the predicted-depth collision
location, and the robot still failed to reach the goal. On the slow trial's
last matched frame, the nearest reference sector measured 0.203 m while
the prediction for that sector was 0.888 m both before and after the mask.

| Depth source | Speed cap | Outcome | Commands | Hard stops |
|---|---:|---|---:|---:|
| Predicted | 0.50 m/s | Kiosk collision | 54 | 0 |
| Reference | 0.25 m/s | Goal | 383 | 0 |
| Predicted | 0.25 m/s | North-wall collision | 167 | 0 |

One trial per setting cannot establish a collision rate or isolate the
effect of latency. The paired range values establish that close obstacles
were overestimated before masking in these trials. Raw logs are under
`data/raw/presentation/clean_depth_diagnosis/`.

### Held-out close-range correction

We fitted a single additive correction using only the earlier 120-frame
moving RTX 2050 capture. With floor masking enabled, 64 paired sector
observations had reference range below the 0.45 m hard-stop threshold.
The correction subtracts their median prediction error of 0.320 m.
The kiosk and north-wall diagnostic runs were held out as whole runs.

| Held-out run | Median overestimate inside stop zone | Paired-sector MAE, raw → corrected | Stop-zone frames detected, raw → corrected |
|---|---:|---:|---:|
| Kiosk | 1.311 m | 0.889 → 0.630 m | 0/4 → 0/4 |
| North wall | 0.747 m | 0.759 → 0.516 m | 0/10 → 0/10 |

A frame qualifies when any masked reference sector is below 0.45 m. A
predicted stop requires any valid masked predicted sector below that same
threshold. The offline correction reduced average absolute error but missed
all 14 close frames, so the live depth path retains the original predictions.
The held-out runs are separate trajectories in the same corridor.

Reproduce the offline check from the project root.

```bash
capture=data/raw/presentation/local_gpu_moving/capture_with_predictions.npz
diagnosis=data/raw/presentation/clean_depth_diagnosis
python3 scripts/11_check_close_range_calibration.py \
  --fit-capture "$capture" \
  --held-out-traces "$diagnosis/predicted_default.json" "$diagnosis/predicted_slow.json" \
  --out "$diagnosis/held_out_correction.json"
```

### LiDAR-assisted full-stop experiment

The optional `--lidar-guard` checks a recent front scan after the camera
pipeline chooses a command. For a forward command, a scan return within the
robot's 0.20 m half-width and 0.45 m forward distance latches zero linear
and angular velocity for the rest of the trial. Missing or stale scans
also suppress motion while unavailable. Simulator reference depth remains
a diagnostic input in these runs.

| Speed cap | Camera-only outcome | With full-stop guard | Guarded commands | Minimum valid scan return |
|---|---|---|---:|---:|
| 0.50 m/s | Kiosk collision | Stopped near kiosk, timed out without contact | 161 | 0.186 m |
| 0.25 m/s | North-wall collision | Stopped near north wall, timed out without contact | 121 | 0.210 m |

An earlier guard prototype commanded an in-place turn and still registered
kiosk contact. The robot moved about 0.306 m between its first veto and its
last logged pose. With the full stop, the corresponding displacements
were 0.158 m and 0.087 m. These are individual Gazebo trials and the
minimum returns are measured from the scan origin. The guard prevented
contact in both full-stop trials. Neither reached the goal. Raw traces
are in `data/raw/presentation/lidar_guard.jz16Ur/` and
`data/raw/presentation/lidar_guard.qnIjQM/`.

### Camera-only avoidance-turn speed cap

Two fresh Gazebo runs used the same Indoor Small checkpoint, floor mask,
30° avoidance heading, 0.50 m/s normal speed limit, and 0.30 m goal radius.
LiDAR did not steer or veto commands. Matched simulator depth was logged
for diagnosis. The treatment capped forward motion at 0.10 m/s while the
planner was more than 3° from its committed avoidance heading.

| Condition | First turn started at corridor x | Peak commanded speed during avoidance turns | Outcome |
|---|---:|---:|---|
| Uncapped | 3.87 m | 0.50 m/s | Chassis–kiosk contact |
| Capped | 3.96 m | 0.10 m/s | Passed kiosk, then chassis–north-wall contact |

Both runs commanded 0.50 rad/s at the first turn and measured about zero
yaw rate in the corresponding odometry sample. The next matched odometry
sample with a measured turn rate arrived 0.30 simulated seconds later
without the cap and 0.20 simulated seconds later with it. Both measured
about 0.50 rad/s in that sample. This bounds the observation interval,
which includes sampling and synchronization. The exact actuation delay
was not measured. Median callback-to-publication computation times were
130 and 132 ms respectively. Neither run issued a depth hard stop.
These are single trials per condition and both failed to reach the goal.
Raw traces are in `data/raw/presentation/camera_turn_cap.WrHAfN/`.

### Indoor Small versus Base on the same moving capture

The official Indoor Base checkpoint was run at the same 518 input-size
setting on the same 120 RGB frames as the existing Indoor Small CUDA run.
The scorer verified identical timestamps, RGB, and simulator reference depth
before applying the live floor mask and sector extraction.

| Metric | Indoor Small | Indoor Base |
|---|---:|---:|
| Missed frames with reference range below 0.45 m | 13/13 | 13/13 |
| Close reference sectors detected below 0.45 m | 0/64 | 0/64 |
| Predicted stop frames outside the reference stop zone | 0/107 | 0/107 |
| Paired sector MAE | 0.677 m | 0.776 m |
| Per-pixel MAE | 0.576 m | 0.616 m |
| Per-pixel mean bias | +0.459 m | +0.522 m |

Both checkpoints missed every reference stop frame on this drive. Base also
had higher average error. Small remains the default. The evaluation used a
fixed capture, so it measures stop decisions and depth accuracy on those
frames. The live contact runs are outside this capture.

The score JSON, Base archive, and previews are under
`data/raw/presentation/checkpoint_comparison/`. See the
[reproduction commands](README.md#compare-indoor-small-and-base-offline).

### Independent wheel-odometry steering

Two headless Gazebo trials used Depth Anything V2 Indoor Small at input
size 392, a 0.20 m/s forward cap, a 0.10 m/s planner turn cap, and the
clear-goal detour exit. Simulator depth was logged for diagnosis, and
the LiDAR guard was disabled. The independent loop ran inference on one
worker and checked the latest wheel odometry every 50 ms. Gazebo supplied
new odometry samples at 10 Hz. The loop held translation while aligning
to the camera-selected avoidance heading.

| Steering | Median inference | Peak odometry yaw | Outcome |
|---|---:|---:|---|
| Frame-driven | 489 ms | 54.5° | Chassis–kiosk contact |
| Independent odometry | 486 ms | 27.4° | Chassis–kiosk contact |

The independent loop reached the 3° alignment band around the 30° target
and sent zero translation during all 35 alignment commands. It then
resumed forward travel. At the first frame selecting the avoidance
heading, the closest sector measured 0.574 m in the reference and 2.173 m
in predicted depth. On the last matched frame its closest reference sector
measured 0.297 m against 1.929 m predicted, so the 0.45 m emergency stop
did not trigger. The new loop controlled the turn in this trial, but both
trials failed to clear the kiosk. The comparison is one trial per mode.

The frame-driven trace is in `data/raw/presentation/camera_odom_steering.qaBebR/`.
The independent trace is in `data/raw/presentation/camera_odom_steering.ZSUURH/`.
[Reproduction settings](README.md#run-a-live-predicted-depth-trial)

### Camera-only goal scan after the kiosk

The earlier GUI trial with a 3.0 m entry threshold and 1.0 m goal-exit
clearance placed the goal outside the camera view after the kiosk. From
corridor x=5.46 m to x=6.47 m the goal bearing moved from roughly 37° to 46°
right of the robot heading, beyond the 35° camera half field of view. The
run recorded north-wall contact.

A fresh headless run with `avoid_scan_for_goal=true` reached the goal
without recorded contact. It used the 3.0 m entry threshold, 2.0 m goal
exit clearance, 0.20 m/s normal cap, Depth Anything V2 Indoor Small at
392, and independent odometry steering. The planner first requested the
scan at world position (5.34, 2.95) m, facing 27.4° left. It commanded
zero forward speed during the scan and resumed at (5.44, 3.04) m at
a heading of 6.5° right after a fresh RGB frame cleared the goal direction.
The final position was 0.298 m from the goal center, inside the 0.300 m
goal radius. LiDAR did not steer or veto commands.

This is a single successful camera-only run. The raw trace is
`data/raw/presentation/camera_goal_scan.JW0uf0/demo.json`.
[Reproduction settings](README.md#run-a-live-predicted-depth-trial)

### Clean camera-only repeats across starting poses

Four fresh headless runs used the same camera-only configuration as the
successful goal-scan trial. Only the robot's starting pose changed.
Depth Anything V2 Indoor Small ran at input size 392, with independent
odometry steering, a 0.20 m/s normal speed cap, a 0.10 m/s planner turn cap,
a 3.0 m avoidance entry, a 2.0 m goal-exit clearance, and goal scanning.
Matched simulator depth and LiDAR were diagnostic. The goal radius was
0.300 m and the deadline was 95 wall-clock seconds per trial.

| Starting pose (x m, y m, yaw rad) | Outcome | Recorded chassis contact | Final distance to goal |
|---|---|---|---:|
| (0.90, 2.00, 0.00) | Goal | None | 0.282 m |
| (0.90, 2.20, 0.00) | Goal | None | 0.286 m |
| (0.90, 1.80, 0.00) | Goal | None | 0.289 m |
| (0.90, 2.00, −0.10) | Goal | None | 0.284 m |

All four runs invoked goal scanning. The left-offset start went around the
opposite side of the kiosk from the other three. The runs establish a
clean baseline for these four starts in this corridor. Raw traces,
per-start SDF copies, and the start manifest are under
`data/raw/presentation/camera_clean_repeat.QBp1Ai/`.
[Trajectory figure](data/results/rendered_demo/camera_only_start_variations.png)

A separate GUI run also reached the goal with no recorded chassis contact.
Its 23:55 JSON records 115 depth updates and five goal-scan requests, with
the final pose 0.285 m from goal center. The JSON records a 3.0 m entry and
2.0 m goal-exit clearance. It is currently stored at
`data/raw/presentation/camera_exit_1m_20261207_230248/demo.json`.
That folder name comes from the earlier trial. The newer JSON replaced
the earlier 1.0 m trace. No video was recorded for the newer run.
