# Scene-navigation planner ablations (chip_release, `Unitree-G1-SceneNavigation-Play-v0`)

10 episodes per row, same scene and start/goal set (seed 100), success = pelvis within 0.3 m of the goal within 8 s.
Planner: S = 128 copies, horizon 30 (0.6 s), token held 3 steps, λ = 1.0, prior weight 0.01, top-32 tokens. Frozen decoder / codebook / prior from `navigation.pth`.
Raw per-episode JSONs: `/data/inspect/nav_release/*_N10*.json` on the chip-data volume (copied to `results/nav_release/` on the Pod clone).

| tag | config | success | falls | timeouts | mean time to goal (successes) | wall / episode |
|---|---|---|---|---|---|---|
| policy | CHIP PPO high-level policy (trained) | 10/10 | 0 | 0 | 2.67 s | — |
| prior | sample tokens from the context prior | 0/10 | 0 | 10 | — | — |
| mppi | token MPPI baseline | 5/10 | 2 | 3 | 5.56 s | ~5 min |
| elite8 | + elite carry-over (8) | 3/10 | 1 | 6 | 3.07 s | ~5 min |
| reach | + elite 8 + in-radius bonus 2.0 | 4/10 | 3 | 3 | 4.16 s | ~5 min |
| sqrt | + elite 8 + sqrt distance | 4/10 | 2 | 4 | 5.05 s | ~5 min |
| elite8_it2 | + elite 8 + 2 refinement rounds | 6/10 | 1 | 3 | 4.97 s | ~15 min |
| **elite2_reach** | **+ elite 2 + in-radius bonus 2.0** | **7/10** | 1 | 2 | 4.68 s | ~5 min |
| elite1_reach | + elite 1 + in-radius bonus 2.0 | 4/10 | 2 | 4 | 4.40 s | ~5 min |
| **combo** | **+ elite 2 + in-radius bonus + 2 refinement rounds** | **8/10** | **0** | 2 | 4.30 s | ~15 min |

Discarded: a first ablation round that used λ = 0.5 by mistake.

Reading: elite carry-over makes reached episodes ~2× faster; the in-radius bonus removes stalls just outside the goal; a second refinement round removes most falls; too many elites (8) re-inject "stand still" plans and cause start-up stalls. The combined setting reaches 8/10 with zero falls; its two failures are start-up stalls (never left the start). 10 episodes per cell is noisy — the 8/10 row needs more seeds before it is quoted.

## Seed check (6–8 Dec)

Same configs on new goal sets (seeds 200, 300). Success / falls / timeouts per 10 episodes.

| config | seed 100 | seed 200 | seed 300 | total so far |
|---|---|---|---|---|
| PPO policy (trained) | 10 / 0 / 0 | 8 / 0 / 2 | 9 / 0 / 1 | **27/30 (90%)** |
| MPPI baseline | 5 / 2 / 3 | 4 / 3 / 3 | not run | 9/20 |
| combo (elite 2 + in-radius bonus + 2 rounds) | 8 / 0 / 2 | 5 / 2 / 3 | 3/7 done (stopped for budget) | 13/20 + 3/7 |
| combo + start-up temperature 2.0 (first 10 plans) | — | 4 / 2 / 4 | — | 4/10 |
| **warmL** (warm start + long tokens, zero training; 15 Dec) | 10 / 0 / 0 | 8 / 0 / 2 | 9 / 0 / 1 | **27/30 (90%), 0 falls** |

Notes: PPO is not perfect on new goal sets either (90% over three seeds). The 8/10 of the combo on seed 100 was partly luck; on seed 200 it is one success above the baseline.
Raising the prior temperature at start-up did not help (4/10 vs 5/10 on seed 200): it gets some robots moving but also admits unstable tokens, turning stalls into falls. Dropped.

## Gait-cost ablation (10–11 Dec, seed 100, combo base, 10 eps each)

Motivation: videos showed the combo planner *lunges* (peak 1.6–1.9 m/s, torso pitched) rather than walks (PPO ≈ 1.2 m/s peak, 0.8 m/s end). Cost rewarded distance only, so we added gait terms.

| config | extra cost terms | success | fell | timeout | mean peak speed | typical failure |
|---|---|---|---|---|---|---|
| combo (ref) | – | 8/10 | 0 | 2 | ~1.8 m/s | lunge |
| gaitA | speed cap 1.0 m/s (×5 quadratic) + ang-vel 0.5 | 3/10 | 2 | 5 | 1.29 | stalls 0.2–1.0 m short; falls at 1.7–2.6 m/s (tilt 47–63°) |
| gaitB | gaitA + prior_weight 0.01→0.1 | 2/10 | 2 | 6 | 1.45 | same, slower end speed (~0.2 m/s) |
| gaitC | gaitB + joint-accel 0.5 | 1/10 | 1 | 8 | 1.15 | almost all stall |

Successful gaitA episodes do walk like PPO (end speed ~0.7 m/s, tilt 3–5°), but constraining the search makes the rest stall, and falls were not reduced (1–2 per config, all at high speed). Conclusion: with the context prior as the only proposal, cost tuning trades "lunge" for "stall"; the candidate set lacks "walk steadily toward the goal" sequences because the prior has no goal input. Next: change the proposal source (`scripts/pod_eval_proposal.sh`: PPO-mixed proposals `mixP`, and zero-training narrowed prior `narrow`).

## Proposal-source experiments (12 Dec, seed 100, combo base, 10 eps each)

| config | proposal | success | fell | timeout | mean time (succ.) | mean peak speed | tilt (max / mean) | notes |
|---|---|---|---|---|---|---|---|---|
| combo (ref) | prior, top-32, T=1 | 8/10 | 0 | 2 | 4.3 s | ~1.8 m/s | lunges | |
| mixP | 32 of 128 candidates from the PPO policy (1 argmax + 31 sampled), rest prior | 5/10 | 2 | 3 | 3.3 s | 1.60 m/s | – | executed plan came from a PPO candidate only ~5–10 % of the time (per-episode `best_src`); the 0.6 s distance cost prefers the prior's lunges over PPO's walking candidates |
| narrow | prior, top-8, T=0.7 | 5/10 | **0** | 5 | 5.1 s | 1.42 m/s | 18° / 5.1° | best gait of any zero-training setting; 3 of the 5 timeouts end 0.35–0.50 m from the goal (just outside the 0.3 m radius) |

Per-episode narrow: ep0 S 3.6 s · ep1 T 1.08 m · ep2 S 5.0 s · ep3 T 1.88 m · ep4 T 0.44 m · ep5 S 6.2 s · ep6 S 6.6 s · ep7 T 0.50 m · ep8 T 0.35 m · ep9 S 3.9 s.

Reading: narrowing the prior removes falls and lunging at the price of stalls at the goal edge; PPO proposals alone are not selected under the current cost. Next: (1) narrow + larger in-radius bonus / terminal approach term to recover the near-goal timeouts; (2) mixP + speed cap 1.0 m/s.

## Round 2 (13 Dec, seed 100, combo base, 10 eps each)

| config | success | fell | timeout | mean time (succ.) | mean peak speed | tilt max/mean | notes |
|---|---|---|---|---|---|---|---|
| narrowR = narrow + reach bonus 4.0 | 6/10 | 1 | 3 | 4.5 s | 1.31 | 16° / 5.9° | recovers ep4, ep8; ep5 lunges to 2.2 m/s and falls |
| mixPcap = mixP + speed cap 1.0 (×5) + angvel 0.5 | 4/10 | 0 | 6 | 4.5 s | 1.17 | 13° / 5.1° | PPO candidates executed up to 12/20 plans per episode; timeouts end 0.85–1.98 m short |

Per-episode narrowR: S 3.6 · T 1.60 · S 4.1 · T 1.66 · S 5.0 · F 5.0 · S 5.9 · T 2.17 · S 3.8 · S 4.5.
Per-episode mixPcap: S 2.8 · T 1.94 · S 7.1 · T 1.36 · T 1.14 · T 1.98 · T 2.12 · S 4.6 · S 3.2 · T 0.85.

Conclusion after 11 planner settings: token-level search on this task trades success against gait; no setting reaches PPO on both. Next: change the search level — plan waypoints fed to the frozen goal-conditioned PPO (see AGENTS.md).

## Waypoint planning over the frozen PPO (13 Dec, seed 100, 10 eps each)

The planner samples 3 waypoints (polar, 0.4–1.5 m, ±90° in the heading frame, one per 0.5 s), feeds each to the authors' goal-conditioned navigation PPO as its goal, rolls out 1.5 s in Isaac, scores against the *true* goal; S=128, 2 rounds, replans every 0.5 s. Copy 0 is always the straight-to-goal plan.

| config | success | fell | entered no-go zone | mean time (succ.) | peak speed | tilt max/mean |
|---|---|---|---|---|---|---|
| PPO alone (ref, empty room) | 10/10 | 0 | – | 2.73 s | 1.23 | 9° / 4.9° |
| **wp0** = waypoint planner, empty room | **10/10** | **0** | – | **2.60 s** | 1.39 | 11° / ~4° |
| ppoN = PPO alone + no-go zone (r=0.5 m at the start–goal midpoint) | 10/10 | 0 | **10/10** (48–54 steps ≈ 1 s inside, every episode) | 2.73 s | 1.23 | 9° / 4.9° |
| wpN = waypoint planner + same zone + no-go cost | 4/10 | 0 | **0/10** | 6.50 s | 1.21 | 11° / 4.0° |

Reading: (1) steering the frozen PPO through waypoints costs nothing on the original task (wp0 = PPO; the straight plan wins most re-plans, which is expected in an empty room). (2) The PPO cannot see the zone and walks through it every time. (3) The planner never enters the zone (min clearance +0.13 to +0.28 m) and keeps PPO's gait. Successes detour ~1.1 m laterally. The 6 failures *start* the detour — 0.74–1.31 m sideways — then stay beside the zone with 0.03–0.43 m of progress toward the goal: a local minimum — finishing the detour means walking parallel to the goal direction, which does not reduce straight-line distance within the 1.5 s horizon, and the clearance band (0.3 m) penalises the edge. PPO alone: ~1 s inside the zone per episode (48–54 steps; ep3 grazes, 15 steps; ep9 119 steps). Fix candidates: a cost-to-go that accounts for the zone (path length around the circle instead of straight-line distance), a longer horizon / more waypoints, and a softer clearance term.

## Round 14 Dec night (seed 100, 10 eps each) — `scripts/pod_eval_next.sh`

| config | success | fell | other | mean time (succ.) | peak speed | tilt max/mean |
|---|---|---|---|---|---|---|
| **warmL** = narrow + warm start (75 % of copies = best plan + per-token 20 % resample) + long tokens (hold 8 steps, H=40 → 5 tokens, 0.8 s) | **10/10** | **0** | – | 3.75 s | 1.61 (range 1.23–2.07) | 12° / 4.2° |
| warm = same warm start, short tokens (hold 3, H=30) | 5/10 | 2 | 3 timeouts | 4.81 s | 1.46 | 23° / 5.6° |
| wpG = waypoint planner + no-go zone + geodesic (detour-aware) cost | 6/10 | 0 | **0 zone entries**; 4 timeouts | 5.69 s | 1.22 | 11° / 4.0° |

warmL per episode (time, peak speed, tilt max/mean, executed-plan source): 2.40 s 1.69 17°/5.1° prior4/warm12 · 5.08 s 1.23 12°/4.2° prior12/warm20 · 2.86 s 1.34 8°/2.1° · 7.24 s 1.38 11°/3.7° · 3.08 s 1.66 10°/4.0° · 3.96 s 2.07 16°/5.6° · 2.46 s 1.50 8°/3.3° · 5.52 s 1.62 10°/4.1° · 3.00 s 2.01 13°/4.0° · 1.86 s 1.61 15°/6.0°. Wall clock 110–520 s per episode (faster than all earlier token settings).

Reading: **first zero-training token-planner setting to match PPO's success rate (10/10, no falls)**; torso tilt comparable to PPO (mean 4.2° vs 4.9°), but peak speed is higher than PPO's (1.61 vs 1.23 m/s mean; two episodes reach 2.0 m/s) — check videos. The warm start alone (short tokens) does not do it; the combination with fewer, longer tokens does. **Re-checked 15 Dec on seeds 200/300: 8/10 and 9/10, 0 falls → 27/30 over three seeds, identical to PPO's 27/30.** Seed 200: 3.30 s mean, peak 1.43 m/s, tilt max 11°/mean 4.2°; timeouts ep4 (1.2 m short) and ep9 (1.7 m). Seed 300: 3.64 s, peak 1.67 m/s, tilt max 18°/mean 4.9°; timeout ep4 (0.9 m). wpG vs wpN: success 4→6/10, entries still 0; ep0 and ep2 (stalled beside the zone before) now detour and arrive; remaining timeouts end 0.86–2.18 m short.


## Round 3 remainder (run 15 Dec, read 16 Dec; seed 100, 10 episodes)

| setting | success | falls | zone entries | notes |
|---|---|---|---|---|
| warmL, S=64 | 9/10 | 0 | – | mean 3.09 s; ep3 timeout 1.38 m short |
| warmL, S=32 | 9/10 | 0 | – | mean 3.88 s; ep3 timeout 1.29 m short; ep9 7.50 s |
| warmL + no-go zone (r 0.5, midpoint) + geodesic cost | 0/10 | 0 | 0 | all timeouts, end 0.97–2.21 m from goal, closed only 0.1–1.4 m; min clearance to zone edge +0.20–0.31 m (sits at the clearance margin) |

Reading: warm start makes the token planner sample-efficient (S=32 keeps 9/10, ≈4× less compute). With the no-go zone, the token level fails completely where the waypoint level (wpG, same cost) gets 6/10 — the clearest search-level result so far: tie on the original task, command level wins on a new constraint. Hypothesis: 0.8 s token horizon + prior without a "walk sideways around something" mode; waypoint level only chooses direction over 1.5 s and the policy handles locomotion. Possible test: warmL + nogo with longer horizon (H=80) or more iterations.


## Round 4 (run 21 Dec, read 22 Dec; seed 100, 10 episodes each)

| setting | success | falls | notes |
|---|---|---|---|
| codebook scan (1024 tokens × 1 s from standing, physics) | – | 118 tokens fall | non-fallen: 36 end with pelvis < 0.65 m, 11 < 0.55 m, 4 of those upright (tilt < 20°): crouch-like tokens exist, no single clean squat |
| PPO + random pushes (0.8 m/s every 1.2 s from 0.8 s) | 9/10 | 1 (ep0 @2.8 s; the log's summary line miscounts it as a timeout) | mean 2.9 s |
| warmL + same pushes | 7/10 | 2 (ep4 @1.0 s, ep9 @1.9 s) | 1 timeout 0.76 m short; peak speed mean 1.87 m/s (PPO 1.55) |
| warmL + gait costs (speed cap 1.2, angvel 0.5) | 4/10 | 0 | 6 timeouts 0.3–1.7 m short (ep2 stops at 0.30 m exactly); peak 1.04 m/s, tilt mean 4.1° |
| geometric carrot (1 m ahead on detour path, margin 0.2) + warmL, no-go zone | 2/10 | 0 | 0 entries; ep0 6.3 s, ep9 7.0 s; others 1.3–2.6 m short |
| wL_H80, wL_margin | not run | | time/credit budget |

Reading: token planner ties PPO on plain navigation but is behind on robustness (falls under pushes), on clean gait (needs cap → stalls) and on sideways motion (zone). Common cause: proposal distribution lacks steady/sideways/recovery motions. Next lever: proposals, not cost. Ops: wL_carrot took 1h26m (nearly all episodes run the full 8 s); plan 1.5 h per no-go group. Round ran until balance hit $0 → always keep ≥ $3 margin.
