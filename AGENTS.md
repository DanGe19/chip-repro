# AGENTS.md: handoff notes for AI agents working on this repo

Read this first. **For the current state and the immediate next step, read `docs/handoff_2026-12-10.md` after this file.** It records what this project is, what has been done, what worked, what broke, and how to keep going without repeating mistakes. Last updated 2026-12-10.

## 1. What the project is

- **Goal.** Reproduce CHIP (Li, Chen, Wong, *Unifying Physics-Based Humanoid Interaction with a Context-Conditioned Interaction Prior*, SIGGRAPH Asia 2026, arXiv 2609.06591) on a Unitree G1. Then **replace CHIP's Stage III (a PPO-trained high-level policy) with a training-free, sampling-based planner (MPPI) that searches over CHIP's discrete skill tokens.** The target is an RSS abstract.
- **Pitch in one line.** CHIP compresses motion into a codebook of skill tokens plus a context prior. We show that the "choose the next token" step can be done by test-time search in a physics simulator instead of RL, with zero task training, and we compare like-for-like against CHIP's own PPO policy.
- **People.** The repo owner is a JHU grad student (GitHub `DanGe19`). The advisor/collaborator is Krishna. **The owner prefers Chinese in conversation** (they will sometimes ask for English, e.g. for text to send to Krishna). Explain things in plain language; they are new to git and Isaac Lab.
- **Scope.** Locomotion/navigation only (TRUMANS data). Object interaction (OMOMO) is parked.

## 2. Two code bases

| | This repo (`DanGe19/chip-repro`) | Authors' release (`jiann-li/chip_release`, released 2026-12-02) |
|---|---|---|
| Stage I (motion-tracking expert) | Our own, trained from scratch. It works but **jitters badly** (arm/waist joint acceleration 30x reference) | Released weights, smooth (they use an actuator model: DelayedPD, stiffness = armature·(2π·10 Hz)², damping ratio 2) |
| Stage II (VQ codebook + context prior) | Our own. Recon mse 0.118; prior overfits (17% top-1 held-out); open-loop rollout falls after ~1.3 s | Released, frozen, in `checkpoints/navigation.pth` |
| Stage III | **Our token-space MPPI planner** | PPO + CFG high-level policy (used as our comparison) |

**Current main line:** our planner on top of the authors' frozen Stage I/II (`navigation.pth`), in their Isaac Lab scene-navigation task. Our own Stage I/II is kept as a record of the reproduction and its problems. Retraining it with the authors' code is possible later (`scripts/export_chip_release_motions.py` converts our TRUMANS→GMR clips to their motion format), but it is not a priority because the authors did not release their training motions.

## 3. Key files

- `chip/planner/mppi.py`: `TokenMPPI` + `MPPIConfig`. Discrete MPPI/CEM over tokens with the prior as the proposal, standardised costs, top-k, `token_repeat`, rolling per-step distribution, `elite_carry` (iCEM-style re-injection of the previous best sequences, shifted), `iters` (refinement rounds), and `start_temperature`/`start_plans`. The planner executes the **lowest-cost sample's** first token, not a weighted average.
- `chip/planner/release_world.py`: `ReleaseNavWorld` wraps the authors' env as a "world" the planner can imagine in: snapshot and restore of ~135 per-env tensors (including actuator delay buffers on axis 1), broadcast to S copies, cost `NavCost` (goal distance, heading, soft height/tilt terms, optional progress / crouch / in-radius bonus / sqrt distance), falls at h < 0.45 m or tilt > 60°.
- `chip/planner/toy_world.py`, `tests/test_mppi.py`: 2-D toy world; 4 tests must pass (`python -m pytest -q tests/test_mppi.py`).
- `scripts/make_plan_nav_release.py`: **generates** `/data/chip_release/scripts/rl_games/plan_nav_mppi.py` from the authors' `run.py`. All `--mppi_*` flags live here. Modes: `mppi`, `prior`, `policy`, `fidelity`. Writes per-run JSON to `/data/inspect/nav_release/{mode}_S{S}_H{H}_R{R}_N{n}{tag}.json`. `--mppi_record` saves per-episode npz (root pose, joint pos + names, goal) to `.../records/` for offline rendering.
- `scripts/render_nav_records.py`: MuJoCo (EGL) offline renderer for those npz files, with optional side-by-side (`--pair policy_rec mppi_rec_combo`). Model: GMR's `g1_mocap_29dof.xml`. Joints are matched by name, since Isaac and MJCF use the same joint names in a different order.
- `scripts/pod_*.sh`: Pod setup and evaluation queues (see §5).
- `results/nav_release_summary.md`: **the authoritative results table**, including the seed check.
- `docs/index.html`: project website (GitHub Pages: https://dange19.github.io/chip-repro/). Videos go in `docs/videos/` (`/videos/` at the repo root is gitignored; `*.npz` is gitignored).
- `docs/status_2026-12-05.md`: English one-page status. `docs/chip_release_notes.md`: notes on the authors' code.

## 4. Results so far (scene navigation, one scanned room, success = pelvis within 0.3 m of goal within 8 s)

Planner settings for every MPPI row: S = 128 copies, horizon 30 steps (0.6 s), token held 3 steps, λ = 1.0 on standardised costs, prior weight 0.01, top-32 tokens. 10 episodes per cell. A seed sets the start/goal pairs (seed+episode index per episode). **Episode 0 has the same start/goal under every seed**, because the first reset happens before seeding.

| config | seed 100 | seed 200 | seed 300 |
|---|---|---|---|
| prior only (no planning) | 0/10 | | |
| **PPO (trained, CHIP)** | 10/10 | 8/10 | 9/10 → **27/30 = 90%** |
| MPPI baseline | 5/10 | 4/10 | not run |
| + elite 8 | 3/10 | | |
| + elite 8 + in-radius bonus | 4/10 | | |
| + elite 8 + 2 refinement rounds | 6/10 | | |
| + elite 2 + in-radius bonus | 7/10 | | |
| + elite 1 + in-radius bonus | 4/10 | | |
| **combo = elite 2 + in-radius bonus (2.0) + 2 rounds** | 8/10, 0 falls | 5/10 | 3 of 7 done (stopped for budget) |
| combo + start-up temperature 2.0 | | 4/10 | (didn't help; dropped) |

What we learned:
- Elite carry-over makes reached episodes about 2× faster (≈3 s vs 5.6 s; PPO 2.7 s).
- The in-radius bonus stops the robot stalling just outside the goal radius.
- A second refinement round removes most falls, at 3× compute.
- Too many elites keep re-injecting "stand still" plans, which causes start-up stalls.
- Raising the prior temperature at start-up turns stalls into falls.
- Weight tuning alone is not the bottleneck; sample quality is. 10 episodes per cell is noisy, so quote multi-seed means.
- Speed: about 5 min of wall time per 8 s episode (about 15 min with 2 rounds), roughly 50× slower than real time, so the planner is offline only for now.

Videos (MuJoCo replay from logged states) are on the site: three side-by-side clips (seed 100, episodes 0–2). **They revealed that the planner's "successes" are lunges, not walks**: it reaches the goal at 1.6 m/s with the torso pitched forward (PPO: 0.8 m/s, upright).

Gait-cost ablation (2026-12-10/11, seed 100, combo base; full table in `results/nav_release_summary.md`): speed cap + ang-vel penalty (gaitA) 3/10 with 2 falls and 5 stalls; + prior weight 0.1 (gaitB) 2/10; + joint-accel penalty (gaitC) 1/10. Successful episodes then walk like PPO (end 0.7 m/s, tilt 3–5°) but the rest stall short of the goal, and falls did not go away. **Conclusion: with the context prior as the only proposal, cost tuning only trades lunging for stalling. The bottleneck is the candidate set — the prior has no goal input, so "walk steadily to the goal" sequences are rare.** Treat all MPPI success rates above as counts that ignore gait quality.

Results (12 Dec, seed 100): **mixP 5/10, 2 falls** — PPO candidates are executed only ~5–10 % of the time (`best_src`), the 0.6 s distance cost prefers the prior's lunges. **narrow 5/10, 0 falls, mean tilt 5°** — best zero-training gait so far; 3 of 5 timeouts end 0.35–0.50 m from the goal. Next: narrow + stronger approach/in-radius term; mixP + speed cap 1.0. Videos: `docs/videos/nav/grid/` (2×2 PPO/combo/gaitA/mixP, and gaitA|B|C), rendered on the pod with `/tmp/render_nav.py` = `scripts/render_nav_records.py --grid`.

Round 2 (13 Dec, `scripts/pod_eval_round2.sh`): **narrowR 6/10, 1 fall** (stronger in-radius bonus recovers two near-goal stalls, re-introduces one lunge/fall); **mixPcap 4/10, 0 falls, tilt 5°** (PPO candidates now executed up to 12/20 plans; speed cap makes half the episodes stop 1–2 m short). After 11 settings the conclusion is firm: token-level search on this task trades success against gait and never reaches PPO on both. Videos `docs/videos/nav/round2/`.

**Decision (13 Dec): change the search level, not the cost.** Next line = *waypoint planning over the frozen goal-conditioned PPO*: the planner samples short sequences of intermediate goal points (e.g. 3 points, one per 0.5 s, within a 0.5–1.5 m forward sector), feeds each to the authors' navigation PPO as its goal observation, rolls out in Isaac (same snapshot/restore world), and scores with the task cost. The policy keeps gait and balance; the planner only steers. Evaluate on tasks the PPO was not trained for: (1) obstacle avoidance (cylinder in the room + clearance cost), (2) crouch-at-goal / speed-limited walking (RGB's tasks), later (3) navigate→manipulate composition using `locomanipulation.pth` as a second low-level policy (planner chooses approach direction and switch time). Zero-training `narrow` (5/10, 0 falls) stays as the pure baseline row. Positioning: "turn a frozen goal-conditioned policy into a planner that accepts arbitrary new constraints without retraining" — vs RGB (joint-space perturbation around PPO, 0.02 s horizon, cannot leave PPO's behaviour), HIPC (fixed goal-type list, retrain for new ones), BFM-Zero (searches a task latent; structural inspiration, no navigation task).

Implementation (13 Dec evening, toy-tested in `tests/test_waypoint_mppi.py`): `chip/planner/waypoint_mppi.py` (`WaypointMPPI`: candidates = Hw polar waypoints (r, θ) in the heading frame at plan time, clipped to a forward sector; rollout feeds each waypoint to the policy for `seg_steps`; copy 0 is always the straight-to-goal plan; elite carry; `best_src` ∈ straight/elite/sample); `release_world.py` gains `pose_xy_yaw`, `set_goal_override` (rewrites `task.target_pos_w` and recomputes only the `target_location` feature — a full `_get_observations()` would push the history buffer twice), `real_step_toward`, and a no-go-zone cost (`NavCost.nogo_xy`, `nogo_violated()`); script mode `--mppi_mode wp` with `--wp_*` flags, `--nogo x y r ...` or `--nogo_mid r` (zone at the start–goal midpoint, re-placed every episode). Batch: `scripts/pod_eval_waypoint.sh` (wp0 / ppoN / wpN). The no-go zone is cost-only (virtual), not a physical obstacle — say so in any write-up; a physical cylinder in the Isaac scene is the follow-up.

**Waypoint results (13 Dec night, seed 100):** wp0 (empty room) **10/10, 0 falls, 2.60 s** — equal to PPO; ppoN (PPO + no-go zone r=0.5 at the start–goal midpoint) 10/10 but **enters the zone in all 10 episodes**; wpN (waypoints + no-go cost) **0/10 entries**, 0 falls, but only **4/10 reach** — the 6 failures step 0.7–1.3 m sideways and then stall beside the zone with ≤0.4 m progress (local minimum of the straight-line distance cost; verified from the logged trajectories). Next fix: zone-aware cost-to-go (shortest path around the circle), longer horizon. Videos rendered off-pod in the cloud workspace with OSMesa (CPU-mode pods have a 512 MB cgroup limit and kill the renderer; the GPU is usually gone when restarting a stopped pod) → `docs/videos/nav/waypoint/`. `render_nav_records.py` now draws `nogo` zones (red cylinders) and has `--stride`.

**22 Dec (round 4): PPO+pushes 9/10 (1 fall), warmL+pushes 7/10 (2 falls); warmL+gait costs 4/10 0 falls (clean gait, stalls); geometric carrot + warmL on no-go 2/10 (vs 0/10); codebook scan: 36 tokens lower pelvis <0.65 m without falling, 4 upright. Conclusion: bottleneck is the proposal distribution. Section 6 on planner.html. Ops rules: budget 1.5 h per no-go group; never start a round that can drain the balance (keep ≥ $3).** **16 Dec: warmL S=64 9/10, S=32 9/10 (0 falls); warmL + no-go zone + geodesic cost 0/10 (0 entries, all stall beside the zone) vs wpG 6/10 → token and command level tie on the original task, command level wins on a new constraint. Planner results now live on their own page `docs/planner.html` (index.html keeps data/Stage I/II).** **15 Dec: warmL on seeds 200/300 = 8/10 and 9/10, 0 falls → 27/30 over three seeds, same as PPO (27/30).** **Results 14 Dec night (seed 100): warmL 10/10, 0 falls, 3.75 s, tilt mean 4.2° — first zero-training token setting to match PPO's success** (peak speed higher than PPO, 1.61 vs 1.23 m/s; two episodes at 2.0 m/s). warm (short tokens) 5/10, 2 falls → long tokens are the key ingredient together with the warm start. wpG 6/10, 0 zone entries (wpN was 4/10): the geodesic cost fixes the stalls of ep0/ep2. Next (`scripts/pod_eval_round3.sh`): warmL on seeds 200/300, warmL + no-go zone (token level vs waypoint level on the same constraint), warmL with S=64/32 (sample-efficiency curve). Related work found 14 Dec: **Sumo** (arXiv 2604.08508, MIT/RAI, Sep 2026) = sample-based MPC (CEM, 1.5 s, 32 rollouts, 4 spline knots, noise ramp) over the command space of a frozen whole-body RL controller; G1 loco-manipulation in sim 8–10/10, real Spot; end-to-end joint-level CEM ≤50 % — closest to our waypoint line, and it already does "walk to and push objects" on a simulated G1. **TTCO** (arXiv 2610.14896): test-time command optimization for humanoid BFMs + compute-scaling analysis. **SWAP** (arXiv 2610.25711): diffusion proposals + RL tracker + best-of-32 selection on G1; without the tracker 17.4 % vs 88.3 %. Positioning consequence: "planning over a frozen policy's commands" is no longer new by itself; our distinctive contribution is the *same-system comparison of search levels* (token vs command) with the diagnosis of why token-level search fails and what fixes it (warm start + long tokens).

Watchdog rule (after the 14 Dec $3.8 idle-pod loss): request terminal access before asking the user to deploy; set a `send_later` check 25–30 min after any pod start that stops the pod if no experiment is running; CPU-mode pods (512 MB) are for reading logs only.

Zone-aware cost-to-go (14 Dec): `geodesic_around_disk()` in `release_world.py` (two tangents + arc around the first zone, radius r + clearance; also returns the direction toward the goal-side tangent point for the heading term), enabled by `NavCost.nogo_geodesic` / `--nogo_geodesic`; used for the stage distance, heading and terminal cost. Unit tests `tests/test_geodesic.py` (incl. "a sidestep reduces the geodesic but not the straight-line distance"). Combined batch `scripts/pod_eval_next.sh`: wpG → warmL → warm.

Token-level warm start (13 Dec, after reading Whole-Body MPPI: 30 samples suffice there because every candidate = previous solution + small noise): `MPPIConfig.warm_frac / warm_keep` — that fraction of copies uses the current best token sequence as the mean and re-samples each position from the prior with probability 1−warm_keep (first warm copy keeps it exactly); the mean is updated within a plan after each round and shifted by one token across plans; `best_src` gains "warm". Toy test reaches the goal around the obstacle with 64 samples. Batch `scripts/pod_eval_warm.sh` (warm: repeat 3/H30; warmL: repeat 8/H40 = 5 tokens, 0.8 s), both on the narrow base. Joint-space MPPI baseline: decided not to run (13 Dec).

Experiment definitions (`scripts/pod_eval_proposal.sh`, planner flags `--mppi_policy_samples/--mppi_policy_temp/--mppi_prior_temp`, planner reports `best_src` = which proposal the executed plan came from):
- `mixP`: 32 of 128 candidates come from the authors' PPO high-level policy (`pi_net.encoder`, 1 argmax + 31 sampled), the rest from the prior. Not zero-training (uses their trained policy as a proposal source) — must be labelled as such. Key readout: the per-episode `best_src` counts. If ≳95 % policy, the planner adds nothing on this task; the value would then have to be shown on a task PPO was not trained for (obstacle cost, crouch-at-goal).
- `narrow`: zero-training; prior temperature 0.7 and top-8 tokens only.

## 5. Infrastructure (RunPod) and how to operate it

- **Network volume `chip-data`** (CA-MTL-1, 100 GB) holds everything persistent at `/data`: `/data/chip-repro` (git clone), `/data/chip_release` (authors' repo with LFS checkpoints), `/data/IsaacLab` (Isaac Lab **v2.3.2**, required by chip_release; the image ships 2.3.0), and `/data/inspect/` (logs, results, records).
- Pods are created from the volume: Storage → chip-data → *Configure Pod with volume* → template **`isaaclab-chip`** (under *My templates*; the page sometimes defaults to a PyTorch template, so check it), mount `/data`, GPU **A40** ($0.59/h). Pod names so far run chip-dev3 … chip-dev9.
- **Stopped pods often lose their GPU** ("GPUs no longer available"). When that happens, deploy a new pod from the volume instead of migrating. A40s in CA-MTL-1 are often sold out; the only alternative there is usually an H100 ($4.39/h), which is too expensive.
- **Every new container must be set up again** (container disk is wiped): `bash scripts/pod_bootstrap.sh; bash scripts/pod_setup_chip_release.sh; (cd /data/IsaacLab && ./isaaclab.sh --install none)`, about 15 min. Launcher: `/data/IsaacLab/isaaclab.sh -p ...` (it masks exit codes, so grep the logs).
- The base eval command (inside `/data/chip_release`):
  ```
  python3 /data/chip-repro/scripts/make_plan_nav_release.py --release /data/chip_release
  /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py --test --task Unitree-G1-SceneNavigation-Play-v0 \
    --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth \
    env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
    --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 \
    --mppi_episodes 10 --mppi_seed 100 --mppi_mode mppi [--mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2] [--mppi_record]
  ```
- **Isaac cannot render on RunPod** (it crashes at Vulkan init with `--video`). Record states with `--mppi_record` and render offline with `scripts/render_nav_records.py`.
- **Auto-stop**: end long queues with `runpodctl stop pod "$RUNPOD_POD_ID"`. This works. Never `pkill -f` broadly: in November a stray `pkill` killed the job, the pod idled, and the balance hit $0.
- **The Pod has no GitHub credentials.** It can pull but not push. Code changes go: edit → the owner pushes from their Mac → `git pull` on the Pod. If the Pod clone has local commits, pull with `git pull --no-rebase --no-edit` (a merge); never reset it. To get files off the Pod, the owner runs `scp -P <port> -i ~/.ssh/id_ed25519 root@<pod-ip>:...` on their Mac. **Port and IP change with every pod; read them from the pod's Connect tab.**
- **Web terminal quirks** (when driving it through a browser): typed keys and Ctrl+C don't reach xterm, but a synthetic `paste` ClipboardEvent followed by Enter does. Long pastes get truncated, so write files in ~300-char base64 chunks and verify with md5sum. Output is only readable from screenshots. Launch long jobs with `setsid nohup ... < /dev/null > log 2>&1 &`.
- **RunPod console actions (checking stock, Deploy, Stop) are now done by the owner in their own browser**: the owner started getting CAPTCHAs after the agent polled the deploy page from the built-in browser. The agent only drives the Pod's web terminal.
- **Budget is tight** (top-ups of about $10). Check the balance before long runs, always end queues with auto-stop, and don't leave pods idle overnight.
- **Shared account.** Pods named `qarf-*` belong to the owner's other project. Don't stop, modify or compete with them unless asked.

## 6. Mistakes already made (don't repeat them)

1. A first ablation round used λ = 0.5 / prior weight 0.05 / seed 0 instead of the baseline's λ = 1.0 / 0.01 / seed 100. The results were discarded and deleted. **Always copy settings from the baseline JSON's `args`, not from old comments.**
2. Restore the snapshot **before** decoding the executed action (the copies end imagination in different states).
3. Push the observation history exactly once per physics state; actuator delay buffers must be in the snapshot; index-constant tensors must not be broadcast; `env_spacing=0` so all copies share the scene and goal.
4. Seed 100's 8/10 for the combo was partly luck (seed 200: 5/10). Don't quote single-seed numbers.
5. An scp command was once given with the previous pod's IP. Re-read it from the console every time.
6. **Every new container needs the setup chain before any experiment** (2026-12-12 lost ~1 h and one pod restart to this): `bash scripts/pod_bootstrap.sh; bash scripts/pod_setup_chip_release.sh; (cd /data/IsaacLab && ./isaaclab.sh --install none)`. Without it the Isaac python still points at the image's bundled Isaac Lab 2.3.0 (`/workspace/isaaclab`) and the nav task fails with `ImportError: MultiMeshRayCasterCameraCfg`. The error is invisible in the run log because Isaac Sim swallows Python's stderr after the app launches; the script just "exits cleanly" ~20 s in. To see such errors, wrap `main()` in try/except and print to stdout, or check `/isaac-sim/kit/logs/Kit/Isaac-Sim/5.1/kit_*.log`.
7. The pod image has no `python3` on PATH; use `/data/IsaacLab/isaaclab.sh -p` for every Python call in pod scripts.
8. A batch script that ends with `runpodctl stop pod` will stop the pod even when every experiment inside it failed in seconds. Launch it only after one episode has been seen running, or kill it (`pkill -f <script>; pkill -f 'sleep 60'`) immediately on failure.

## 7. Related work (for positioning)

- **RGB: RL-Guided Whole-Body MPPI** (arXiv 2606.25123, KIST, Jun 2026): the PPO action is the mean of the MPPI sampling distribution; 128 Gaussian-perturbed joint-target rollouts in MJPC, horizon 0.02 s, G1 sim only. New tasks by adding cost terms without retraining: straight-walk drift suppression (lateral RMSE 0.34→0.02 m) and squatting to a height reference. Limitation they state: behaviour stays anchored to the prior. **This is the joint-space version of our `mixP` line; position against it** (token space → whole human-like motion segments and a 0.6 s horizon; mixed prior+policy proposals; tasks PPO cannot do).
- **Latent Jacobian Steer** (arXiv 2611.27338, Nov 2026): CEM in a frozen BFM-Zero latent on the G1, simulator in the loop, no policy training, contact-rich tasks. 1024 candidates × 4 CEM rounds per decision, 1–3 min per run on a 4090. Single-shot success 3/10 hurdle, 7/10 shutter, 10/10 door-cube; 30/30 with retries. Sim only; authors say it needs privileged state and saved-state resets, so not real-time.
- **BFM-Zero** (ICLR 2026, CMU LeCAR): real G1. Tasks are embedded as a latent z zero-shot; harder ones refined by CEM starting from the zero-shot z (DIAL-MPC-style annealing for trajectories), in simulation, then the z is deployed. Real-world results mostly qualitative.
- **HIPC** (arXiv 2610.41334, SJTU et al., Oct 2026): latent-diffusion motion planner + SONIC tracker closed loop on a real G1 (planner 2 Hz off-board). Replica navigation in sim: 90 % with A*, 70 % with OmniNav (50 trials each). Not sampling-based, but the closest task benchmark and the deployment pattern to copy (plan → tracker).
- Pattern across all of these: (1) the proposal source already knows the task (RL policy, zero-shot latent, goal-conditioned generator) — none plans from a goal-blind prior alone; (2) sampling-based planners stay in simulation, and real-robot results come from executing a planned latent/trajectory through a tracker; (3) the selling point is always "new task without retraining", not raw success rate on the original task.
- **FIBER** (arXiv 2610.24675, Oct 2026): offline-trained flow planner in a frozen BFM latent.
- **H-GAP** (2024): planning in a VQ token space with a learned dynamics model.
- Techniques we borrowed: **iCEM** (elite reuse), **DIAL-MPC** (multi-round annealed refinement); MPPI itself is from Williams et al.
- Possible real-robot route: plan offline in simulation, then replay the motion on the G1 with Amazon FAR's **Holosoma-Tracker (Global)**.
- What's new in our work: a discrete codebook plus a context prior as the proposal distribution, the physics simulator as the model, and a like-for-like comparison against the same system's RL high-level policy.

## 8. Open items / next steps

1. Finish seed 300 for the baseline and the combo, then report three-seed means. PPO is already done (27/30).
2. Read `mixP` / `narrow` results (`/data/inspect/proposal_*.log`, `proposal_done.txt`), update the summary and site, then decide positioning: (a) honest zero-training line with a stated ceiling, plus (b) "PPO proposal + planner refinement" as a second line whose selling point is editing a frozen policy's behaviour without retraining.
3. "New task without retraining" demo — now the highest-value experiment, directly comparable to RGB: on top of `mixP`, add a cost PPO never saw (crouch at the goal, or keep torso below a height to pass under something; later obstacle clearance from the heightmap). Show PPO alone fails and mixP succeeds. This is the method's main selling point and has no experiment behind it yet. Also check whether the local heightmap is actually enabled in the observation masks.
4. A continuous-action MPPI baseline (perturb the 29 joint targets directly) to show why token space helps.
5. Real-robot route (as HIPC/BFM-Zero do it): take a successful planned trajectory from the npz records, replay it through the Holosoma tracker in simulation first, to show planned motions are trackable. No online MPPI on hardware.
6. Speed: replace Isaac as the imagination engine with MuJoCo Warp/MJX; try fewer samples and a shorter horizon.
7. The planner's episodes 1–2 (seed 100, combo) were recorded on 2026-12-08 and are on the volume at `/data/inspect/nav_release/records/mppi_rec_combo_s100_ep{1,2}.npz`, but not yet pulled. Next time a pod is up, scp them to `~/chip-repro/results/records/`, render with `scripts/render_nav_records.py --pair policy_rec mppi_rec_combo`, and replace the PPO-only clips in the site's `NAV` list with side-by-side clips. Also add a scene/room overlay to the renders.
