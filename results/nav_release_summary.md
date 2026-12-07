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

## Seed check (started 6 Dec evening)

Same configs, new goal sets. Success / falls / timeouts per 10 episodes.

| config | seed 100 | seed 200 | seed 300 | mean |
|---|---|---|---|---|
| PPO policy | 10 / 0 / 0 | running | running | |
| MPPI baseline | 5 / 2 / 3 | running | running | |
| **combo** (elite 2 + in-radius bonus + 2 rounds) | 8 / 0 / 2 | **5 / 2 / 3** | running | 6.5/10 so far |

The 8/10 on seed 100 was partly luck: on seed 200 the same setting gets 5/10 (one fall 0.35 m from the goal, one fall at 1.3 s, three stalls). The number to quote will be the three-seed mean.
