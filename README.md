# Mobile Robotics Project: Adversarial Depth Estimation for Monocular Navigation

**Course:** Mobile Robotics (Senior Fall)  
**Author:** Muhammad Haroon Ahmad & Muhammad Sheis Hussain  

## Problem Statement
Mobile robots rely on monocular depth estimation to navigate unfamiliar indoor environments. Adversarial visual patterns (e.g., posters) can corrupt metric depth estimates, causing the robot to drive into walls or misjudge distances. This project studies how well a simulated indoor robot resists such attacks using **odometry as independent evidence**.

We define an explicit state-estimation model and implement two core defenses:
- **Normalized Innovation Squared (NIS) gating**
- **Temporal / geometric consistency test**

A common response policy limits speed, triggers safe stops after N consecutive flags, etc.

## Objectives (Core)
1. Build an indoor simulation of a robot using a monocular camera, a pretrained metric depth estimator, and wheel odometry.
2. Implement viewpoint‑robust adversarial poster attack (image‑space + simulator texture), targeting scale error and offset error.
3. Implement NIS gating and temporal/geometric consistency within a defined estimation model; compare with simple baselines and an oracle.
4. Quantitatively compare navigation safety, detection performance, clean‑scene behavior, and computational overhead.

## Datasets
- **Boreas‑RT** (automotive radar — not used in this course project).
- For this project we use Gazebo indoor corridor with monocular RGB camera, wheel odometry, and metric depth models (Depth Anything V2 / ZoeDepth).

## Tools
- ROS 2 Lyrical (`ros2`)
- Gazebo Sim (`gz sim`)
- Python 3.14, PyTorch CPU, OpenCV, numpy, scipy, matplotlib, tqdm, cv_bridge, image_transport, transforms3d, trimesh, pyqt5.

## Deliverables
- Working simulated robot pipeline (camera → depth map → sector ranges → reactive planner).
- Viewpoint‑robust adversarial poster (stage 1 compositing, stage 2 fine‑tuning).
- Defenses: NIS gate, windowed closing test, ground‑plane check, Student‑t likelihood, disagreement detector.
- Paired evaluation across no‑defense, each defense, baselines, adaptive attacker.
- Confidence intervals over many trials.

## License
Open source / academic.
