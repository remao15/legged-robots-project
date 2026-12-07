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
  distance from the start line. Also: fall type (tipping = bad_orientation, body contact = base_contact),
  mean body height above the feet, mean nose-down angle.
- Re-running the same evaluation (same seed) changes results by 2-6 points (GPU simulation is not bit-exact):
  differences below ~5 points are not meaningful.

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

**Viewer observations (model_999)**
- Climbing: natural-looking gait, but strongly diagonal.
- After climbing (flat top): "crawling", very short steps, body close to the ground.
- Descending: the hind legs drag (brake), almost in line with the body, the front legs catch the body.
  Looks odd but works (89 % at 20 cm).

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

Run: `2026-12-07_18-33-04_heading` (seed 42). Evaluated with the heading controller on (`keep_heading_control=True`).

| Steps | Direction | Variant | Success | Fall | Stuck | Progress | Lateral max | Time to edge |
|---|---|---|---|---|---|---|---|---|
| ~10 cm | up | baseline | 48 % | 0 % | 52 % | 97.5 % | 5.3 m | 19.3 s |
| ~10 cm | up | heading | 100 % | 0 % | 0 % | 99.5 % | 0.6 m | 15.2 s |
| 20 cm | up | baseline | 4 % | 1 % | 95 % | 90.4 % | 5.0 m | 19.6 s |
| 20 cm | up | heading | 100 % | 0 % | 0 % | 99.5 % | 0.3 m | 15.3 s |
| ~10 cm | down | baseline | 100 % | 0 % | 0 % | 99.5 % | 1.3 m | 15.5 s |
| ~10 cm | down | heading | 42 % | 1 % | 57 % | 95.3 % | 0.2 m | 18.9 s |
| 20 cm | down | baseline | 89 % | 2 % | 9 % | 96.9 % | 3.0 m | 17.4 s |
| 20 cm | down | heading | 67 % | 28 % | 5 % | 80.5 % | 0.4 m | 17.7 s |

**Posture check (20 cm, model_999, second evaluation run)**

| Variant | Direction | Success | Fall | by tipping | by body contact | Body height above feet | Nose-down |
|---|---|---|---|---|---|---|---|
| baseline | down | 87 % | 2 % | 2 % | 0 % | 17.6 cm | 1.4 deg |
| heading | down | 61 % | 29 % | 29 % | 0 % | 24.5 cm | 3.6 deg |
| baseline | up | 3 % | 1 % | 0 % | 1 % | 23.9 cm | -7.8 deg |
| heading | up | 99 % | 1 % | 0 % | 1 % | 29.3 cm | -10.0 deg |

**Training curves:** after it. ~600, time-outs drop (~0.25 vs ~0.75) and terrain edge rises (~6 vs ~5.2);
falls and curriculum levels similar. Reward curves look lower for heading, but episode sums are divided by
the max episode length (20 s): shorter episodes (edge reached sooner) give smaller sums, so they are not
directly comparable between variants.

**Viewer (heading):** no more diagonal, climbing looks even smoother, no more crawling on the flat top, body kept
high. Descent slower with small steps, legs still rub. Descent looked similar to the eye, but see the falls.

**Findings**
1. Climbing is solved: 4 % -> 99-100 % at 20 cm, drift 5 m -> 0.3 m, edge reached in ~15 s instead of ~19.6 s.
   The drift was a defect when climbing.
2. Descending got worse: at 20 cm, 87-89 % -> 61-67 % success and falls 2 % -> 28-29 %; at ~10 cm many robots
   run out of time (57 %, at 95 % progress).
3. Interpretation: the diagonal had opposite roles. Defect when climbing (longer path), but possibly a safety
   strategy when descending (legs reach the lower step one after the other). The eye missed the falls.
4. Overall at 20 cm (mean of up and down): ~84 % vs ~47 % for the baseline.
5. Single seed: differences are far above the evaluation noise, but seeds 1 and 2 are still needed.
6. The heading policy keeps its body ~7 cm higher when descending (+40 %), and all its descent falls are
   tipping over (bad_orientation), none body contact. Consistent with the hypothesis: higher centre of mass
   and no more hind legs used as a brake -> tips forward. But two things changed at once (body height and
   straight descent), so the cause is not isolated.
7. No posture-related reward was changed, so the posture change is unexplained: to check with seed 1
   before trying to fix the descent.

## 4. To do

- [ ] Train heading with seed 1 (`make_heading_env_cfg(seed=1)`, `make_rl_cfg(seed=1)`) and check if the high
      posture and the descent falls are reproduced.
- [ ] Then one experiment on the descent (options: heading stiffness 0.5 to allow a slight angle, or a foot-slip
      penalty against dragging legs).
- [ ] Seeds 1 and 2 for the final configuration.
- [ ] Videos for the slides: baseline (diagonal climb, dragging hind legs), heading (straight climb, descent falls).