# SO-101 Sim2Real — Teleop & GR00T Policy Evaluation

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)

Teleoperation data collection and closed-loop policy evaluation for the SO-101
robot in Isaac Lab. This repository extends the
[GTC26 Sim2Real Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)
environment with a strict evaluation client, persistent per-episode results and
a sim-only GR00T N1.7 baseline.

## Results

| Date | Experiment | Policy | Episodes | Success | Report |
|---|---|---|---:|---:|---|
| 2026-11-28 | Vials-to-Rack baseline | GR00T N1.7 local checkpoint (step 10,000) | 100 | **44.0%** (95% CI 34.7–53.8) | [report](experiments/2026-11-28_vials_rack_left_baseline/README.md) |

The baseline uses the strict success metric introduced in this repository: no
vial is pre-placed in the rack at reset (`rack_placement_prob=0.0`), and a vial
must be lifted above `min_lift_height=0.10` m while grasped before it can count
as placed, so push-only placements do not count. See
[`experiments/`](experiments/README.md) for the full report, commands,
environment and structured results.

## What this repository adds

- **Strict evaluation criteria** for the `Lerobot-So101-Teleop-*-Eval` configs:
  no reset-time rack pre-placement and a required 0.10 m grasp lift before a
  placement counts.
- **Persistent evaluation results**: `lerobot_eval_client` writes `run.json`,
  `episodes.csv` and `summary.txt` under `eval_results/<run_name>/`, with
  `--results_dir`, `--run_name`, `--model_id`, `--notes` and
  `--no_save_results`.
- **Evaluation loop fix**: the client stops immediately after the final
  requested episode instead of starting one extra episode before exiting.
- **GR00T client/server fixes** for the remote policy-evaluation flow,
  including the client wire-format handling.
- **Reproducible experiment record** for the 2026-11-28 vials-to-rack baseline
  (100 episodes, 44/100).

## Repository layout

| Path | Contents |
|---|---|
| `source/lerobot_so101_teleop/` | Isaac Lab extension: tasks, MDP terms, recorder, eval client and GR00T client |
| `experiments/` | Curated experiment reports and structured results (tracked) |
| `eval_results/` | Generated evaluation output (gitignored; curated runs are copied to `experiments/`) |
| `evals/` | Raw evaluation terminal logs (gitignored) |
| `cosmos/`, `docker/` | Cosmos data-augmentation utilities and container builds |
| `docs/upstream.md` | Original GTC26 workshop documentation |

## Tasks

| Task | Description |
|---|---|
| `Lerobot-So101-Teleop-Vials-To-Rack-Left` | Main task: pick up the vial and place it in the yellow rack |
| `Lerobot-So101-Teleop-Vials-To-Tray-Left` | Pick and place from the mat to the blue tray |
| `Lerobot-So101-Teleop-Base` | Teleop debug environment |
| `Lerobot-So101-Teleop-Task` | Lightbox, cameras and other non-task debugging |

## Quick start

### Installation

```bash
conda create -y -n lerobot-isaac-lab python=3.11
conda activate lerobot-isaac-lab
conda install ffmpeg=7.1.1 -c conda-forge
pip install uv

# Isaac Sim (accept the EULA once by running `isaacsim`)
uv pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
isaacsim

# Isaac Lab 2.3.0
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && git checkout v2.3.0 && ./isaaclab.sh -i
cd ..

# This repository
git clone https://github.com/18853477039/so101-teleop-sim2real.git
cd so101-teleop-sim2real
git lfs fetch  # assets
uv pip install -e source/lerobot_so101_teleop

# LeRobot
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout e670ac5daf9b76
uv pip install -e ".[groot]"
uv pip install ninja "packaging>=24.2,<26.0"
uv pip install "flash-attn>=2.5.9,<3.0.0" --no-build-isolation
uv pip install numpy==1.26.0 lxml==4.9.4 packaging==23.2
```

Calibrate the leader arm first, then set the port and id:

```bash
export TELEOP_PORT=<so-101 leader port>
export TELEOP_ID=<so-101 leader id>
```

Verify the installation with `list_envs`; you should see the
`Lerobot-So101-Teleop-*` environments. Full installation notes are in
[upstream documentation](docs/upstream.md#installation).

### Teleoperate

```bash
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
# if needed:
LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6 lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
```

### Record a dataset

```bash
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
  --repo_id <hf-user>/so101_teleop_vials \
  --repo_root $(pwd)/datasets/so101_teleop_vials \
  --task_name "Pick up the vial and place it in the rack"
```

- `S` starts/stops recording, `C` cancels the current recording, `R` resets and
  stops recording.
- See [dataset recording and upload](docs/upstream.md#record-a-dataset) for
  playback and Hugging Face Hub upload.

### Evaluate a policy

Start the policy server (see
[`experiments/2026-11-28_vials_rack_left_baseline/command.txt`](experiments/2026-11-28_vials_rack_left_baseline/command.txt)
for a GR00T example), then run the evaluation client:

```bash
lerobot_eval_client \
  --task Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval \
  --rename_map '{"external_D455": "front", "ego": "wrist"}' \
  --policy_host localhost --policy_port 5555 \
  --model_id <hf-or-local-model-id> \
  --run_name my_eval \
  --notes "what changed in this run"
```

`--num_episodes` (default `10`) runs that many independent episodes; each
episode ends on success or the task timeout. Results are written to
`eval_results/<run_name>/`:

- `run.json` — task/seed/command/git/package/GPU metadata, per-episode records and summary
- `episodes.csv` — one row per episode (status, success, steps, duration, placed vial names)
- `summary.txt` — human-readable summary

Use `--results_dir`, `--run_name`, `--model_id` and `--notes` to organize a run
for sharing or committing to GitHub; `--no_save_results` disables saving.
`run.json` includes the command, working directory, git and GPU metadata;
review it before publishing. When running inside the teleop container, either
bind-mount `eval_results/` or pass `--results_dir outputs/eval_results`
(`outputs/` is already mounted).

The Eval configs use stricter success detection than the teleop task: no vial
is pre-placed in the rack at reset (`rack_placement_prob=0.0`), and a vial must
have been lifted while grasped (`min_lift_height=0.10` m) before it can count
as placed; pushing alone does not count.

## Experiments

Each experiment directory contains a report, the exact commands, environment
and model metadata, structured results (`run.json`, `episodes.csv`,
`summary.txt`) and a condensed process log. See
[`experiments/`](experiments/README.md) for the index and the strict success
metric; the headline result is shown under [Results](#results).

## Documentation

- [Experiments](experiments/README.md) — experiment index, success metric and reports.
- [Upstream workshop documentation](docs/upstream.md) — original tasks, full
  installation, dataset recording/upload, Cosmos augmentation, Mimic and
  task-authoring guide.
- [CHANGELOG](CHANGELOG) — notable changes.

## Acknowledgements

- Based on the
  [GTC26 Sim2Real Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)
  environment by the Isaac Sim team and contributors.
- SO-101 USD assets by [LycheeAI](https://lycheeai-hub.com/); see
  [Contributors](docs/upstream.md#contributors).

## Limitations

- Simulated teleoperation can be hard, but training makes perfect.
