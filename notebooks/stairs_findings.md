# Stairs: summary of runs and findings (notebook 03)

Status: 2026-12-07. Seed 42 only so far.

## 1. Setup shared by every run

- Go2, mjlab + rsl_rl PPO, 4096 envs, **1000 iterations** (~33 min on a V100), policy 50 Hz, episodes 20 s.
- Terrain: 10 rows (step height 0 to 20 cm) x 2 columns (`stairs_down` pyramid, `stairs_up` inverted pyramid).
  Curriculum `terrain_levels_vel`: promote if the robot reaches the edge or walks > 6 m, demote if it walks
  < half the commanded distance. Robots that clear the last level are sent back to a random level.
- Commands: forward only (`rel_forward_envs=1.0`), vx in [0.3, 0.8] m/s, vy = wz = 0.
- **Evaluation** (`evaluate_stairs` in notebook 03): 200 robots (100 up, 100 down), constant command vx = 0.5,
  every row at the same difficulty (0.5 = ~10 cm steps, 1.0 = 20 cm steps), first episode only, 20 s, seed 42,
  deterministic policy. Success = terrain edge reached (5.7 m from the start), fall = failure termination,
  stuck = neither after 20 s, progress = fraction of the way to the edge, lateral = max sideways
  distance from the start line.

## 2. Baseline (`2026-12-07_03-12-07_baseline`, seed 42)

Rewards: track_linear_velocity 1.0, track_angular_velocity 0.5, vertical_velocity -0.1, flat_orientation -0.4,
action_rate -0.01, joint_torques_l2 -2e-4, feet_air_time 0.03, joint_power -5e-4, joint_acc_l2 -2.5e-7.
Observations: flat-terrain terms + terrain scan (54 rays), with noise on the actor.

**Training curves**
- Curriculum mean peaks at ~7.2 (it. ~480), then settles at ~6.0. Falls (bad_orientation, base_contact) are high
  between it. 200 and 480, then drop sharply after it. 500.
- Reading: robots pile up on levels 8-9 and fall, then learn to clear them; robots that clear level 9 are recycled
  to a random level, so the mean drops to ~6 (= value expected if every level is cleared) while the policy improves.
- At it. 999: terrain edge ~86 % of episode ends, time-out ~12 %, falls ~2 %.

**Evaluation (vx = 0.5)**

| Model | Steps | Direction | Success | Fall | Stuck | Progress | Lateral max | Time to edge |
|---|---|---|---|---|---|---|---|---|
| model_500 | ~10 cm | down | 0 % | 0 % | 100 % | - | 0.16 m | - |
| model_500 | ~10 cm | up | 0 % | 0 % | 100 % | - | 2.9 m | - |
| model_500 | 20 cm | down | 0 % | 6 % | 94 % | - | 0.7 m | - |
| model_500 | 20 cm | up | 0 % | 9 % | 91 % | - | 1.7 m | - |
| model_999 | ~10 cm | down | 100 % | 0 % | 0 % | 99.5 % | 1.3 m | 15.5 s |
| model_999 | ~10 cm | up | 48 % | 0 % | 52 % | 97.5 % | 5.3 m | 19.3 s |
| model_999 | 20 cm | down | 89 % | 2 % | 9 % | 96.9 % | 3.0 m | 17.4 s |
| model_999 | 20 cm | up | 4 % | 1 % | 95 % | 90.4 % | 5.0 m | 19.6 s |

Re-running the same evaluation (same seed) changes results by 2-3 points (GPU simulation is not bit-exact): differences below ~5 points are not meaningful.

**Viewer observations (model_999)**
- Climbing: natural-looking gait, but strongly diagonal.
- After climbing (flat top): "crawling", very short steps, body close to the ground.
- Descending: the hind legs drag (brake), the front legs catch the body. Looks odd but works (89 % at 20 cm).

**Findings**
1. model_999 is far better than model_500: the efficiency vs climbing trade-off hypothesis is rejected.
2. Descending works, **climbing is the weak point** (4 % at 20 cm). Visual impression said the opposite.
3. Very large sideways drift when climbing (~5 m for a 5.7 m edge): robots go off at 45 deg or more, and the ones
   that succeed arrive just before 20 s.
4. Dragging the hind legs is "free" for our reward (it measures motor power, not foot friction), but risky
   on a real robot (feet catching step edges, wear, depends on the simulated friction).
5. Climbing robots are not blocked: they cover 90-97 % of the way but run out of time. Consistent with the
   diagonal path (~8 m instead of 5.7 m): the heading drift is the main suspect.

## 3. Experiment A: heading command

Question: *does correcting the heading drift improve climbing?*
Single change: `heading_command=True`, target heading 0 (start direction). The yaw-rate command becomes
1.0 x (target heading - current heading), clipped to [-1, 1] rad/s, instead of always 0. Rewards unchanged.
Prediction: lateral drift drops. If success up also rises, the drift was a defect. If it drops, the diagonal
was a climbing strategy.

Results: (to do)