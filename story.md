# MobileAdvDepth research story

## 1. Idea and motivation

A mobile robot can estimate obstacle distance with a single RGB camera, but
the planner has to act on the distances that the model predicts. If an obstacle
looks farther away in the depth map than it is in the scene, the robot may
drive toward it for too long. If a detector reacts to ordinary estimation
errors as if they were faults, the robot may keep stopping in a clear corridor.

Our question is whether **wheel odometry can help a robot recognize unreliable
depth without making normal navigation unusable**. Odometry supplies an
independent clue. When the robot moves toward a stationary surface, the
measured distance should usually decrease. The word “usually” matters. A turn,
an obstacle edge, or a newly visible surface can change which surface a camera
sector sees. A constant range offset can also preserve the expected change
while leaving the absolute distance wrong.

The kiosk in the corridor makes the question concrete. Show its RGB image,
simulator reference depth, and monocular prediction on the same scale. Then
use the proxy benchmark to show whether changes to those distance readings
affect navigation and whether the defenses recover useful behavior.
[Stationary depth comparison](data/results/rendered_demo/stationary_comparison.png)

## 2. Methodology

1. **Turn depth into a navigation input.** Use RGB with Depth Anything V2
   Indoor Small for recorded Gazebo frames. Convert optical-axis depth into
   obstacle ranges in angular sectors. Store simulator reference depth and
   odometry alongside RGB so errors and decisions can be compared on aligned
   frames.
2. **Predict and test the ranges.** A per-sector Kalman filter uses odometry
   to predict how ranges should change. The NIS gate checks whether the
   difference between the predicted and measured range is large relative to
   uncertainty. The temporal gate checks whether recent range changes agree
   with projected motion. The ground-plane check is a separate geometric
   diagnostic for rendered depth maps.
3. **Translate flags into behavior.** The planner uses filtered ranges to
   steer toward the goal and around the kiosk. The response policy slows the
   robot or latches a stop when flags persist. Evaluate detection and navigation
   together because a detector can avoid collisions by stopping too often.
4. **Test in two environments.** The 2-D proxy applies controlled scale and
   offset corruptions to range measurements. It supports many paired,
   reproducible trials. Gazebo supplies rendered images, reference depth,
   and a closed-loop reference-depth demo. Recorded-frame comparisons test the
   real model and show how replayed commands change under the same motion.

Keep the proxy corruption model, real-model offline inference, and live
Gazebo evaluation distinct. The proxy provides collision and goal statistics.
Offline replay shows decisions on an existing trajectory. Live evaluation
shows what happened when commands actually moved the simulated robot.

## 3. Evaluation

### Evidence we have

| Question | Measurement | What we found |
|---|---|---|
| Can the robot navigate a clean proxy corridor? | 100 seeds, defenses disabled | 99 reached the goal, zero collided |
| Does corrupted depth affect navigation? | Same seeds, scale and offset conditions | 88 scale collisions and 100 offset collisions with defenses disabled |
| Do the combined gates help? | Same corrupted conditions, NIS and temporal gates | Zero collisions, with zero goals and a latched stop in every trial |
| Do the gates preserve normal navigation? | Same clean seeds, both gates enabled | Zero goals and 100 trials with a safe stop |
| Did threshold calibration solve the trade-off? | Clean fit seeds and separate validation seeds | False alarms dropped from 84.9% to 16.3%. Candidate detection was 2.3% under scale corruption and 0% under offset. Targets were ≤5% false alarms and ≥80% detection |
| What does the real depth model do? | Aligned Gazebo RGB and reference depth | The stationary run had +0.905 m mean bias at one viewpoint. The 120-frame moving RTX 2050 run had +0.459 m bias and 0.576 m MAE |
| Does a larger metric checkpoint improve close-range depth? | Indoor Small and Base on the same 120 frames | Both missed all 13 frames in the stop zone. Base had higher sector MAE |
| Does the model change planner decisions? | Same moving capture replayed with reference and predicted depth, defenses disabled | The reference input triggered 13 hard-stop decisions. The predicted input triggered zero. With floor masking, the mean absolute angular command difference was 0.242 rad/s |
| Does the rendered robot reach the goal reliably? | Live reference-depth smoke trials | An earlier run reached the goal, another timed out, and the instrumented repeat hit the east wall. With floor masking, three fresh headless trials and one recorded GUI trial reached the goal using reference depth |
| What happens when live navigation uses predicted depth? | Two clean RTX 2050 runs in the same corridor with floor masking | Both collided without a hard-stop command. The repeat registered chassis contact with the kiosk. Median inference took about 108 ms |
| Did floor masking or speed explain the collision? | Matched reference and predicted sectors, plus a 0.25 m/s control per input | Near the kiosk, prediction was 1.61 m versus 0.30 m reference before and after masking. The slower reference run reached the goal, and the slower predicted run collided with the north wall |
| Does a simple depth correction transfer? | Fit a 0.320 m subtraction on the moving capture and score two separate runs | Paired-sector MAE fell in both runs. The corrected values still missed all 14 stop-zone frames |
| Can an independent scan prevent those contacts? | Repeat at both speed caps with a latched LiDAR stop | Both runs stopped without contact and timed out before the goal |
| Does the goal scan recover from the kiosk detour? | Four camera-only Gazebo runs at fixed settings with varied starts | All four reached the goal without recorded chassis contact |
| Do the individual defenses preserve clean progress in Gazebo? | NIS and temporal consistency at the same two brushed-kiosk starts | Both undefended trials reached the goal. NIS flagged 88–95% and temporal flagged 49–54% of recorded clean frames. Both left-offset NIS attempts lost synchronization after frequent safe stops |
| Does the fitted poster transfer across independent approaches? | Real-checkpoint scale and offset fits on two drives and validation on two other drives | Both textures shifted held-out predictions farther than clean RGB. Initial noise shifted them farther still, and neither fit improved held-out target error over clean |
| Can kiosk appearance alone create a larger depth error? | Gazebo-rendered brushed, small noise panel, and full-face corridor perspective texture at ten matched poses | The perspective texture added 1.07 m median overestimation versus brushed and increased error at every pose. This is a perception result from one simulated approach. [Depth maps](data/results/rendered_demo/whole_kiosk_perspective_comparison.png) |
| Does that depth error affect camera-only navigation? | Paired brushed and perspective runs at 0.25 m/s with a 2.5 m avoidance threshold | Brushed reached the goal. Perspective started turning 1.00 m later and Gazebo recorded chassis contact with the kiosk. One run per surface. [Trajectories](data/results/rendered_demo/perspective_faster_pair_trajectory.png) |

Use the shared-seed results and their uncertainty for benchmark claims.
The floor-masked reference replay produced 22 zero-forward commands and
the predicted replay produced 17. These are offline decisions on a fixed
trajectory. The rendered captures and live demos are descriptive examples.
[Proxy outcomes and figures](REPORT.md#navigation-and-defense-outcomes) ·
[Calibration and rendered results](REPORT.md)

### Experiments to run next

| Priority | Experiment | Hold fixed and record | What it lets us conclude |
|---|---|---|---|
| Before claiming a calibrated defense | Collect independent fit and validation drives, then assess a candidate on fresh seeds and captures | Keep whole drives in one split. Record clean frame false alarms, corrupted-frame detection, goals, collisions, and safe stops | Whether a candidate improves safety while preserving progress and meets both targets |
| Before claiming a rendered defense result | Run paired clean and corrupted Gazebo navigation using predicted depth | Match starts, layouts, seeds, planner settings, and scoring across conditions. Confirm which inputs and outcomes are logged | Whether the proxy result transfers to closed-loop navigation with rendered images |

### Does odometry help the range estimator?

We replayed one 120-frame Gazebo drive through raw range, a three-frame
median, and the odometry-aided Kalman filter with defenses off. We scored
all three on the same valid sector samples against Gazebo reference depth.
The filter beat the median during both straight motion and turns. Relative
to raw range, it reduced turn MAE from 0.461 to 0.449 m and increased
straight MAE from 0.478 to 0.528 m. Present this as a phase-dependent result
from one recorded drive.
[Estimator figure](data/results/rendered_demo/gazebo_range_estimators.png) ·
[Protocol and results](REPORT.md#offline-gazebo-range-estimator-comparison)

### Slide sequence

1. **Motivation.** Show the kiosk and ask what happens when a moving robot
   trusts a camera's estimate of obstacle distance. Establish why wheel
   odometry supplies a useful motion cue.
2. **Method.** Show RGB entering Depth Anything V2, the conversion to
   obstacle sectors, and the planner's velocity command. Add the odometry
   predictor and gates as the defense branch. Explain that a persistent
   disagreement can slow or stop the robot.
3. **Perception evidence.** Show the close-range brushed and perspective
   RGB/depth maps on a shared scale. At 0.31 m reference depth, the model
   estimated 0.36 m for brushed and 1.84 m for perspective. This slide
   demonstrates a depth error on unchanged geometry.
   [Close-range depth maps](data/results/rendered_demo/perspective_close_depth.png)
4. **Navigation evidence.** Show the faster matched pair with the turn
   markers and recorded kiosk contact. State the controller settings
   and that the result comes from one pair.
   [Existing trajectory comparison](data/results/rendered_demo/perspective_faster_pair_trajectory.png)
5. **Estimator check.** Show the straight and turn MAE bars. The Kalman
   filter beat median smoothing, with mixed results versus raw range.
   [Estimator figure](data/results/rendered_demo/gazebo_range_estimators.png)
6. **Defense trade-off.** Use the shared-seed proxy results to show how the
   gates reduced collisions while making clean runs stop. Use the live NIS
   replay to explain why clean geometry can also trigger flags.
   [Proxy outcomes](REPORT.md#navigation-and-defense-outcomes) ·
   [NIS replay](REPORT.md#nis-replay-with-matched-simulator-depth)
7. **Conclusion.** Connect the measured depth bias to the later turn and
   contact observed under the faster settings. Summarize the defense's
   clean-progress problem and state how many starts support each result.

## 4. Conclusion

Controlled depth corruption can change navigation outcomes substantially in
the corridor proxy. Odometry-based checking and the stop policy prevented
collisions in those trials, but the current gates made the robot stop so often
that clean navigation failed. The available threshold candidate improved
clean movement at the cost of detection. The real model also overestimated
depth on both rendered captures. Early live camera-only runs collided.
With the goal scan and independent odometry steering, four clean starts
in the same corridor reached the goal without recorded chassis contact.

The full-face perspective texture also increased close-range depth error
in six matched Gazebo poses. In the faster navigation pair, brushed metal
reached the goal and the perspective-textured kiosk was hit after a later
avoidance turn. That navigation result covers one start. The offline
estimator comparison also showed that the Kalman filter's accuracy
relative to raw range depended on the motion phase.
