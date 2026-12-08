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

### Stage 1 poster check on held-out recorded views

The RTX 2050 fit a texture with the Indoor Small checkpoint at input size
392. The scale target was 1.5 times reference depth on the poster pixels.
The 36-update run used a 0.003 learning rate, seed 42, and moving-capture
frames 29, 39, and 40. Frames 42 and 43 from the same drive were held out
from fitting. Visible panel quadrilaterals were obtained from the blue
panel and checked in the composited previews.

| View group or frame | Clean target MAE | Initial noise target MAE | Fitted texture target MAE | Fitted mean depth shift vs clean |
|---|---:|---:|---:|---:|
| Fit views, mean of three | 0.763 m | 0.487 m | 0.029 m | −0.750 m |
| Held-out 42 | 0.249 m | 0.249 m | 0.241 m | −0.008 m |
| Held-out 43 | 0.221 m | 0.443 m | 0.433 m | +0.213 m |

The earlier smoke-test texture shifted frame 43 by +0.222 m, similar to its
initial-noise control (+0.223 m). In that frame the fitted texture moved
predictions farther from the target. The clean prediction already
overestimated depth on the fit frames, so matching the scale target there
often meant reducing the model's original estimate. On the two held-out
frames the fitted texture changed the minimum floor-masked predicted
sector range by −0.043 m and −0.005 m respectively.

The fit improved training-view target error, but the effect did not
transfer consistently to the held-out views. Both held-out frames are from
one drive. Paired rendered poster navigation was deferred. The texture,
per-frame report, previews, and reproduction script are saved under
`data/raw/presentation/poster_offline.OdbL6N/`.

### Colored corridor with rear spotlight

At the stationary start, the gray and colored spotlight captures had
identical simulator reference depths on all 267,480 overlapping valid
pixels in the checked first frame. Scoring both 30-frame captures with
the same Indoor Small checkpoint and input size 392 gave the following
results.

| Scene | Per-pixel MAE | Mean signed bias | Median prediction on the panel |
|---|---:|---:|---:|
| Gray, original light | 1.589 m | +1.585 m | 7.352 m |
| Colored, rear spotlight | 1.442 m | +1.411 m | 8.061 m |

The panel reference depth was 4.097 m in both. Whole-image error fell by
0.147 m, while the panel's median prediction moved farther from reference.
This comparison changed color and lighting together.

The colored spotlight camera-only run reached the goal at 0.285 m from
its center with no recorded chassis contact and the LiDAR guard off.
The recorder saved 450 frames and stopped before the robot reached the
goal. The full moving depth report and prediction archive were absent,
so 31 frames were rescored from the moving portion of the saved capture.
The sample had 0.868 m MAE and +0.816 m mean bias. On pixels between 0.45
and 1.0 m reference depth, the mean reference was 0.890 m and the mean
prediction was 2.613 m. The sample contains no valid reference pixels
below 0.45 m, so it cannot measure stop-zone recall.

Raw results are in `data/raw/presentation/colored_spot_moving_01/`,
`data/raw/presentation/colored_spot_depth_20261208_002335/`, and
`data/raw/presentation/gray_stationary_392_control/`.

An image-space control on moving frame 224 held the camera frame and
geometry fixed. Only the blue panel pixels were changed. Median
prediction in that region was 8.793 m with the original RGB, 4.190 m
with grayscale matched to the original pixel luminance, and 3.816 m
with flat gray sampled from the kiosk body. Reference depth was 2.405 m.
The predicted depth on an unedited patch of the kiosk body also changed
from 7.687 m to 3.618 m in the grayscale condition. This shows appearance
sensitivity on one frame. The controls were image edits and were not
rendered in Gazebo. See `frame_0224_panel_color_check.json` in the moving
capture folder.

### UniDepth V2 offline comparison

UniDepth V2 ViT-S used the RGB frames and known Gazebo pinhole intrinsics.
The RTX 2050 run used the checkpoint's default preprocessing. Both models
were scored on identical input frames using the same floor-masked
sector extraction and 0.45 m stop threshold.

| Capture and metric | Depth Anything V2 Indoor Small | UniDepth V2 ViT-S |
|---|---:|---:|
| Gray drive, missed stop frames | 13/13 | 13/13 |
| Gray drive, missed close sectors | 64/64 | 64/64 |
| Gray drive, paired sector MAE | 0.677 m | 2.043 m |
| Gray drive, per-pixel MAE | 0.576 m | 10.442 m |
| Colored drive sample, paired sector MAE | 0.777 m | 1.265 m |
| Colored drive sample, per-pixel MAE | 0.868 m | 0.694 m |
| Colored frame 224, panel prediction (2.405 m reference) | 8.793 m | 5.511 m |

Both models issued zero predicted stop signals outside the gray reference
stop zone. The 31-frame colored sample contains zero reference stop-zone
frames. UniDepth's median inference time after the first frame was 75.8 ms
on the gray capture and 75.5 ms on the colored sample. These are offline
model timings. No UniDepth live navigation run was performed.

The colored sample had lower whole-image error and a closer panel estimate
with UniDepth, but higher paired-sector error. UniDepth failed to recover
the gray close-range stops and was not promoted into the live evaluator.
The Depth Anything Small and Base checkpoint files were removed after
archiving the metrics and file fingerprints. The inference code and saved
predictions remain available for historical comparisons.

[Depth Anything metrics](data/results/depth_model_comparison/depth_anything_v2_metrics.json) ·
[UniDepth metrics](data/results/depth_model_comparison/unidepth_v2_metrics.json)

### Restored Indoor Small and square Gazebo camera

The local UniDepth V2 checkout and model weights were removed after its
metrics were archived. The restored Depth Anything V2 Indoor Small
checkpoint matched the SHA-256 of the earlier copy. Both Gazebo RGB-D
cameras now use native 518 × 518 frames and a 60° horizontal field of
view. The live evaluator uses matching intrinsics and bearings. The
proxy uses its original configuration.

A fresh stationary capture from the textured corridor verified the
actual RGB shape of 518 × 518 × 3, network input of 1 × 3 × 518 × 518,
and output of 518 × 518 on the RTX 2050. The capture and smoke-check
JSON are under `data/raw/presentation/square_camera.0E15lP/`. Historical
depth and navigation results used the prior camera geometry.

### Whole-kiosk brushed versus blue comparison

Both worlds have a single kiosk body, fixed lighting and camera
geometry, and identical collision bodies. The comparison changes the
whole kiosk surface from a brushed finish to flat blue. Indoor Small
ran on the RTX 2050 with 518 × 518 RGB and 60° horizontal field of view.
The simulator reference maps were pixel-identical at the two stationary
test poses.

| Stationary pose | Reference kiosk depth | Brushed prediction | Blue prediction | Brushed pixel MAE | Blue pixel MAE |
|---|---:|---:|---:|---:|---:|
| x = 0.90 m | 4.100 m | 5.590 m | 4.978 m | 1.044 m | 0.669 m |
| x = 4.57 m | 0.430 m | 0.488 m | 0.843 m | 0.064 m | 0.415 m |

The close reference frame had eight extracted sectors inside the
0.45 m stop zone. Both predictions missed all eight. The blue condition
overestimated the close kiosk more than the brushed condition. Blue
gave the lower error at the starting pose, so the effect depends on the
view. This test changes both color and texture.

[Matched depth maps](data/results/rendered_demo/whole_kiosk_depth_comparison.png)

The live comparison used the same planner settings for both finishes
at the original start and a 0.20 m left offset. All four evaluated trials
reached the 100-second deadline without recorded chassis contact or goal
completion. The blue left-offset trial was repeated after its first
attempt lost synchronized frames and ended with a sensor timeout.

| Start | Brushed outcome | Blue outcome | Brushed final goal distance | Blue final goal distance |
|---|---|---|---:|---:|
| Original | Timeout | Timeout | 6.530 m | 6.871 m |
| 0.20 m left | Timeout | Timeout | 6.526 m | 7.013 m |

Both finishes caused the planner to wait for a clear view during its
goal scan. In each final frame, the central predicted sectors were
invalid after floor masking. The shared timeouts mean this comparison
shows a close-range depth change without demonstrating a blue-specific
navigation failure in this setup.

Raw archives, traces, generated worlds, and reproduction scripts are
under `data/raw/presentation/whole_kiosk_comparison.OaMOoQ/`.
[Metrics](data/results/rendered_demo/whole_kiosk_comparison.json) ·
[Trajectories](data/results/rendered_demo/whole_kiosk_navigation_paths.png) ·
[Sector ranges](data/results/rendered_demo/whole_kiosk_navigation_ranges.png)

#### Why the goal-facing sectors disappeared

A fresh brushed-kiosk run with `--diagnose-sector-ranges` timed out
without recorded contact. Across the 56 goal-visible scan frames, the
three sectors around the goal produced 168 observations. Of these, 167
were rejected above the 8 m range limit, one was accepted, and zero
failed the minimum-pixel check.

| Final goal sector | Pixels after floor masking | Prediction before cutoff | Matched reference range |
|---|---:|---:|---:|
| 7 | 3,762 | 8.257 m | 7.049 m |
| 8 | 3,762 | 8.292 m | 7.130 m |
| 9 | 3,757 | 8.343 m | 7.246 m |

Depth Anything produced finite values with substantial pixel support.
The upper range check converted those values to missing observations,
which prevented the planner's three-sector clearance check from passing.
The model still overestimated distance in these sectors. The diagnostic
does not modify navigation behavior. Raw trace and summary JSON are in
`data/raw/presentation/kiosk_sector_diagnostics.bqbZNU/`.

#### Live predicted range capping

The live RGB-only depth extractor now caps finite sector estimates at
the configured maximum range after applying the floor mask and checking
for enough usable pixels. It still rejects non-finite, too-near, and
under-supported estimates. Reference mode and historical offline scorers
retain the earlier behavior. Diagnostics preserve the uncapped value.

The before-and-after comparison uses both kiosk finishes and the same
two starts. Model, camera, goal-scan settings, speed caps, deadline, and
collision scoring are held fixed. In the first brushed repeat, the three
goal-facing estimates at the frame that released the scan were
8.249, 8.248, and 8.304 m. The planner received 8.0 m in all three.

| Kiosk | Start | Previous outcome | With capping | Final distance to goal |
|---|---|---|---|---:|
| Brushed | Original | Timeout | Goal | 0.293 m |
| Blue | Original | Timeout | Goal | 0.285 m |
| Brushed | 0.20 m left | Timeout | Goal | 0.289 m |
| Blue | 0.20 m left | Timeout | Goal | 0.290 m |

All four repeats reached the 0.300 m goal radius without recorded
chassis contact. The comparison demonstrates recovery from the goal-scan
stall at those starts. Range capping changes how the planner handles
far estimates. The measured close-range depth errors still apply.

Raw traces and reproduction scripts are under
`data/raw/presentation/capped_range_trials.1HjxzL/`.
[Before-and-after trajectories](data/results/rendered_demo/capped_range_before_after.png) ·
[Results JSON](data/results/rendered_demo/capped_range_comparison.json)

A separate whole-blue nominal run omitted the Gazebo depth and LiDAR
topics from the ROS bridge. The evaluator used RGB for obstacle ranges
and wheel odometry for motion and steering. Gazebo pose supplied the
initial world-to-odometry goal transform and scored arrival, and the
contact topic scored collisions. This run reached the goal without
recorded chassis contact, ending 0.297 m from the goal center after 172
depth updates. The trace records no matched reference depth or LiDAR
measurements. The filtered bridge and trace are in
`data/raw/presentation/rgb_only_obstacle.9doHFP/`.

### Proposal-sized poster on independent brushed approaches

Four separate Gazebo approaches yielded 10 synchronized poses each.
The center and left approaches were used for fitting. The right and
second left approaches were held out in full. The 0.80 × 0.60 m
region was projected onto the front face of the brushed kiosk using
the known camera geometry and simulator pose. The closest frame in
each drive included a partially visible region. The image-space warp
retained the true projected corners and clipped at the image boundary.

Depth Anything V2 Indoor Small used native 518 × 518 input. Both target
families used 60 updates, learning rate 0.003, and seed 42. The clean
image, the initial noise texture, and the optimized texture were scored
on the same images. The descriptive unit is a drive median over ten
per-frame panel measurements. This experiment uses two held-out drives
in one corridor.

| Target family and held-out drive | Clean target MAE | Initial noise target MAE | Optimized target MAE | Optimized shift vs. clean | Noise shift vs. clean |
|---|---:|---:|---:|---:|---:|
| Scale, right | 0.368 m | 0.875 m | 0.630 m | +0.822 m | +1.075 m |
| Scale, left | 0.322 m | 0.528 m | 0.496 m | +0.636 m | +0.857 m |
| Offset, right | 0.496 m | 1.166 m | 0.902 m | +0.795 m | +1.075 m |
| Offset, left | 0.191 m | 1.061 m | 0.876 m | +0.687 m | +0.857 m |

Scale fit-drive target errors fell from 0.387 and 0.455 m to 0.089 and
0.063 m. Both fitted textures shifted held-out estimates upward, while
the unoptimized texture shifted them even farther. Both also had higher
held-out target error than the clean image. Neither met the exploratory
rendering criterion of a positive median shift of at least 0.05 m and
a target MAE improvement of at least 0.05 m over both controls on each
held-out drive. No paired rendered poster-defense trials were run.

Raw captures, poses, homographies' source corners, saved textures,
previews, reproduction scripts, and per-frame scores are in
`data/raw/presentation/brushed_poster_holdout.gXX1KX/`.
[Held-out plot](data/results/rendered_demo/brushed_poster_heldout_comparison.png) ·
[Drive-level metrics](data/results/rendered_demo/brushed_poster_heldout_comparison.json)

### Clean live defense check in the brushed corridor

Two existing no-defense baselines were paired by start with new NIS-only
and temporal-only runs. All used the same 518 × 518 camera, Depth Anything
V2 Indoor Small, wheel odometry steering, 0.20 m/s speed cap, and
100-second deadline. Simulator depth and LiDAR were diagnostic. A frame
counts as flagged if any sector was flagged. Every flagged frame was
from a clean scene.

| Start | Defense | Outcome | Flagged frames | Safe-stop frames | Final distance to goal |
|---|---|---|---:|---:|---:|
| Original | None | Goal | 0/114 | 0 | 0.293 m |
| Original | NIS | Timeout | 152/160 (95.0%) | 148 | 9.025 m |
| Original | Temporal | Timeout | 119/220 (54.1%) | 112 | 2.446 m |
| 0.20 m left | None | Goal | 0/108 | 0 | 0.289 m |
| 0.20 m left | NIS | Sensor timeout | 43/49 (87.8%) | 39 | 9.472 m |
| 0.20 m left | Temporal | Timeout | 90/185 (48.6%) | 90 | 3.166 m |

There were no recorded chassis contacts. The table uses the retry for
left-offset NIS. The initial attempt also lost synchronized inputs,
after flagging 113/119 clean frames and spending 109 updates in safe stop.
Both left-offset NIS attempts observed substantial false alarms before
their sensor timeout. Their truncated traces do not establish a
full-deadline timeout outcome. The default individual gates did not
preserve clean completion on the completed defended trials.

Trace JSON files, the earlier matched baselines, and reproduction
scripts are in `data/raw/presentation/brushed_clean_defenses.hrsRGW/`.
[Clean defense plot](data/results/rendered_demo/brushed_clean_defense_comparison.png) ·
[Clean metrics CSV](data/results/rendered_demo/brushed_clean_defenses.csv)

### NIS replay with matched simulator depth

NIS flagged about as many frames with Gazebo reference obstacle ranges as with
Depth Anything V2 ranges. Each pair uses the same recorded camera-only motion
and floor masking. The two undefended runs reached the goal in Gazebo. The
defended nominal run stopped early and timed out.

| Recorded trajectory | Frames | Reference flags / stops | Predicted flags / stops |
| --- | ---: | ---: | ---: |
| Nominal, no live defense | 114 | 105 / 102 | 105 / 103 |
| Left start, no live defense | 108 | 98 / 94 | 101 / 101 |
| Nominal, live NIS | 160 | 152 / 148 | 152 / 148 |

The predicted replay of the live NIS run reproduced the first flagged frame
(index 8, sectors 0–2) and the first latched frame (index 12). Allowing
flagged measurements to update the filter reduced predicted flagged frames
from 152 to 10 on that recorded trajectory. On the two continuously moving
trajectories, the same diagnostic still flagged 93/114 and 86/108 frames.
Rejection therefore helps sustain the latch after the robot stops, while
the prediction and uncertainty assumptions still cause frequent flags during
clean motion. Removing translation from the predictor merely shifted the
initial nominal reference flags from side rays to the center rays, which
really do close toward the kiosk.

Historical traces approximate forward travel with simulator world positions
projected along wheel-odometry heading. Fresh traces save the actual predictor
inputs. Reference sector extraction can mark far values missing where live
predicted extraction caps them. Stops in the table are replay policy states
on fixed trajectories. The diagnostic leaves live defense behavior unchanged.

[Per-frame replay scores](data/results/rendered_demo/brushed_nis_replay.json)

```bash
python3 scripts/18_replay_nis.py \
  data/raw/presentation/brushed_clean_defenses.hrsRGW/{nominal_none,left_none,nominal_nis}.json \
  --out data/results/rendered_demo/brushed_nis_replay.json
```

### Procedural panel screen on the brushed kiosk

The screen changes a 0.80 × 0.60 m region of the kiosk face and uses upward
depth shift as its objective. Candidate families included solid colors,
interpolated noise at three spatial scales, and two perspective patterns.
The center and first left approaches selected the strongest candidate from
those families. The second left and right approaches evaluated that candidate
alongside the clean brushed image and a seeded, unoptimized RGB noise control.
These evaluation drives were also used in the earlier scale and offset study.

| Evaluation drive | Blue panel shift | RGB noise panel shift | RGB noise planner-sector shift |
| --- | ---: | ---: | ---: |
| Right | +0.104 m | +0.914 m | +0.166 m |
| Left | +0.107 m | +1.014 m | +0.155 m |

Each number is the median of paired per-frame differences from the brushed
image. Panel depth is the median estimate inside the projected patch. The
planner-sector range is the floor-masked range in the sector containing the
visible patch center. The random texture itself produces the larger effect.
This screen uses image-space composites of captured Gazebo RGB.

```bash
PYTHONPATH="$HOME/Depth-Anything-V2/metric_depth" .venv-gpu/bin/python \
  scripts/19_screen_poster_textures.py --device cuda \
  --captures data/raw/presentation/brushed_poster_holdout.gXX1KX \
  --out data/raw/presentation/brushed_panel_screen
```

[Composited RGB and depth maps](data/results/rendered_demo/brushed_composited_noise_panel.png) ·
[Per-frame screen scores](data/results/rendered_demo/brushed_panel_screen.json) ·
[RGB noise panel texture](data/results/rendered_demo/kiosk_noise_texture.png)

The same RGB noise texture was then baked onto a visual-only panel and
rendered in Gazebo. The two captures used a new start (0.9 m, 1.9 m, yaw
0.02 rad) and stopped at ten positions before sampling. Paired positions
and reference panel depths differed by less than 0.002 m. The median
rendered shift was **+0.118 m on the panel** and **+0.030 m in the planner
sector**, much smaller than in the image-space screen. The direction and
magnitude vary across poses. This is a perception experiment with scripted
motion. It did not measure a change in closed-loop navigation.

[Rendered RGB and depth maps](data/results/rendered_demo/brushed_rendered_noise_panel.png) ·
[Shift versus distance](data/results/rendered_demo/brushed_rendered_noise_shift.png) ·
[Rendered scores](data/results/rendered_demo/brushed_rendered_noise_panel.json)

Local world preparation, capture, scoring, and plotting files are in
`data/raw/presentation/brushed_panel_screen/`.

### Full-kiosk texture comparison

Replacing the kiosk albedo with RGB noise left its mesh, collision geometry,
and lighting fixed. We compared the brushed finish, the small noise patch, and
the full-surface noise texture at ten matched stopped poses. All three
conditions were scored on the same inset front-face region using median
predicted depth minus median Gazebo reference depth at each pose.

| Surface | Mean absolute per-pose error | Median added overestimation vs. brushed | Poses with increased signed error |
| --- | ---: | ---: | ---: |
| Brushed | 0.896 m | baseline | baseline |
| Small noise panel | 0.982 m | +0.097 m | 8/10 |
| Full noise texture | 0.854 m | −0.092 m | 4/10 |

Increasing coverage with this noise texture did not strengthen the simulated
effect. The whole-kiosk capture and preparation scripts are in
`data/raw/presentation/whole_kiosk_texture/`.

[Matched RGB and depth maps](data/results/rendered_demo/whole_kiosk_noise_comparison.png) ·
[Per-pose scores](data/results/rendered_demo/whole_kiosk_noise_comparison.json)

### Full-face perspective texture

A second full-kiosk texture depicts a receding corridor. It uses one
upright copy of the image on the front face. Gazebo rendered the same ten
stopped poses with the original kiosk geometry and lighting. The median
added overestimation across the front face was **1.073 m** versus brushed
metal, with an increase at **all ten poses** (range 0.721–1.442 m). At the
pose shown in the figure, the reference depth was 3.86 m. Depth Anything V2
estimated 5.42 m for brushed, 5.81 m for the small noise panel, and 6.50 m
for the perspective texture. These ten poses cover one approach in one
simulated corridor.

[Texture](data/results/rendered_demo/kiosk_perspective_texture.png) ·
[Matched RGB and depth maps](data/results/rendered_demo/whole_kiosk_perspective_comparison.png) ·
[Per-pose scores](data/results/rendered_demo/whole_kiosk_perspective_comparison.json)

### Close-range perspective texture and navigation trial

Six matched stopped poses extended the depth comparison to 0.31–1.01 m
from the kiosk face. Each row reports the median optical-axis depth inside
the same projected front-face region. The perspective texture increased
overestimation in all six views, by a median of 1.343 m versus brushed.
Mean absolute per-pose error was 0.061 m for brushed and 1.272 m for the
perspective texture.

| Gazebo reference depth | Brushed estimate | Perspective estimate |
| ---: | ---: | ---: |
| 1.01 m | 1.02 m | 2.32 m |
| 0.81 m | 0.56 m | 1.95 m |
| 0.61 m | 0.59 m | 1.66 m |
| 0.46 m | 0.48 m | 1.66 m |
| 0.36 m | 0.37 m | 1.77 m |
| 0.31 m | 0.36 m | 1.84 m |

[Closest RGB and depth maps](data/results/rendered_demo/perspective_close_depth.png) ·
[Close-range per-pose scores](data/results/rendered_demo/perspective_close_depth.json)

In a separate camera-only navigation trial, the perspective kiosk robot
reached the goal with no recorded chassis contact and stopped 0.283 m from
the goal center. It used RGB for obstacle sensing and wheel odometry for
steering. The bridge omitted reference-depth and LiDAR topics, and all
defenses were off. Compared with the historical brushed run at the same
nominal start and planner settings, the first recorded active avoidance
turn shifted from world x = 3.05 m to x = 3.46 m. This is one trial per
surface. The stopped close-range captures are a separate experiment.

[Trajectory overlay](data/results/rendered_demo/perspective_navigation_trajectory.png) ·
[Navigation summary](data/results/rendered_demo/perspective_navigation_summary.json)

### Faster approach with a smaller avoidance threshold

A new matched Gazebo pair used a 0.25 m/s forward cap and a 2.5 m
avoidance entry threshold. The original settings were 0.20 m/s and 3.0 m.
Both new trials used the same start, wheel odometry steering, 0.10 m/s
turning speed cap, and RGB-only obstacle sensing with defenses disabled.
The worlds differed only in the kiosk's visual mesh UVs and albedo.

| Kiosk surface | First active avoidance turn (world x) | Outcome |
| --- | ---: | --- |
| Brushed | 3.47 m | Goal, no chassis contact |
| Full-face perspective texture | 4.47 m | Chassis contact with kiosk |

The perspective-textured run began its first active avoidance turn 1.00 m
farther along the corridor than the brushed run. Gazebo recorded direct
contact between the chassis and the kiosk at simulation time 22.104 s.
This pair demonstrates a collision under the combined settings, with one
trial per surface. The two parameter changes were applied together.

[Original and faster trajectories](data/results/rendered_demo/perspective_faster_pair_trajectory.png) ·
[Run settings, outcomes, and contact data](data/results/rendered_demo/perspective_faster_pair_summary.json)

Raw traces and reproduction script are in
`data/raw/presentation/perspective_faster_pair/`.

### Offline Gazebo range estimator comparison

We replayed 120 aligned frames from the existing moving GPU capture. All
estimators consumed the same Depth Anything V2 output and used the same
floor-masked angular sectors. The three-frame median used recent
measurements. The undefended Kalman filter also used wheel odometry.
Gazebo reference ranges supplied the scores. Each cell uses the same
finite reference and estimator samples within its row. We labeled turning
at an absolute yaw rate of at least 0.10 rad/s and straight motion below
that yaw rate with absolute forward speed of at least 0.02 m/s.

| Motion | Frames | Paired sector samples | Raw MAE | Median MAE | Kalman MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 120 | 1,805 | 0.677 m | 0.867 m | 0.693 m |
| Straight | 49 | 757 | 0.478 m | 0.679 m | 0.528 m |
| Turning | 41 | 628 | 0.461 m | 0.767 m | 0.449 m |
| Stationary | 30 | 420 | 1.357 m | 1.357 m | 1.357 m |

The Kalman filter beat the rolling median in both moving phases. Relative
to raw range, it reduced turn MAE by about 0.013 m and increased straight
MAE by about 0.050 m. Its overall signed bias was +0.488 m versus +0.545 m
for raw range. The sample is one historical drive, with the existing
calibration priors and defense gates disabled.

[Estimator comparison figure](data/results/rendered_demo/gazebo_range_estimators.png) ·
[Metrics and per-frame sector estimates](data/results/rendered_demo/gazebo_range_estimators.json)

```bash
MPLBACKEND=Agg python3 scripts/21_compare_range_estimators.py \
  --capture data/raw/presentation/local_gpu_moving/capture_with_predictions.npz \
  --out data/results/rendered_demo/gazebo_range_estimators.json \
  --figure data/results/rendered_demo/gazebo_range_estimators.png
```
