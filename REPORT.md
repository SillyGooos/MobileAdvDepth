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
