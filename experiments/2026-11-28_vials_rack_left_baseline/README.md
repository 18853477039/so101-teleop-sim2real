# 2026-11-28 — Vials-to-Rack Sim Evaluation (Baseline)

GR00T N1.7 policy evaluated in the Isaac Lab SO-101 vials-to-rack task.

## Headline result

| Metric | Value |
|---|---|
| Episodes | 100 |
| Successes | 44 |
| Success rate | **44.0%** |
| 95% Wilson CI | **34.7% – 53.8%** |
| Timeouts | 56 |
| Manual resets | 0 |
| Wall-clock duration | 24m 27s (1467.16 s) |
| Mean episode duration | 14.67 s |
| Mean episode steps | 380.5 / 450 |

This run uses the stricter evaluation criteria introduced on 2026-11-28:
no vial is pre-placed in the rack at reset (`rack_placement_prob=0.0`), and a
vial must have been lifted above `min_lift_height=0.10 m` while in contact
before it can count as placed. Push-only placements are rejected.

## Run status

**The run completed successfully; it did not end with a Python error.**

- `run.json` summary: `status=completed`, `finished_at=2026-11-28T12:22:30.752889Z`.
- Isaac Sim Kit log shows a normal shutdown at 12:22:32Z
  (`SimulationApp.close: Stage closed` / `Simulation App Shutting Down`).
- No Python traceback appears in the terminal log or Kit log.
- The terminal log shows a `Rollout (ep 101, success: 44.0%)` progress bar.
  That is an artifact of the old evaluation loop: after episode 100 it reset
  once and took one extra environment step before checking the completion
  condition. No 101st episode was recorded. The loop was fixed after this run;
  future runs stop immediately after the final requested episode.

An earlier pilot at 19:36:56Z recorded only 3 episodes (0/3, all timeouts) and
ended at 19:37:55Z. It was an aborted setup attempt and is excluded from the
headline result; its files are not included here.

## Setup

- Hardware and software: [environment.md](environment.md)
- Exact server/client commands: [command.txt](command.txt)
- Training configuration: [training/config.yaml](training/config.yaml),
  [training/final_model_config.json](training/final_model_config.json)
- Model metadata correction: [model_metadata.json](model_metadata.json)

Summary:

- GPU: NVIDIA RTX 5090 32 GB, driver 580.178.04
- Isaac Sim 5.1.0, Isaac Lab 0.47.2, LeRobot 0.4.3, PyTorch 2.7.0+cu128
- Policy: local GR00T N1.7 (`Gr00tN1d7`) fine-tune, backbone
  `nvidia/Cosmos-Reason2-2B`, bf16, checkpoint step 10000
- Served checkpoint: `~/Projects/Isaac-GR00T/ephemeral/so101_teleop_vials_rack_left_fixed`
- Training data: `sreetz-nv/so101_teleop_vials_rack_left`
- Evaluation: seed 1984, action horizon 16, warmup 10, 100 episodes
- Task: `Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval`
- Cameras: `external_D455 -> front`, `ego -> wrist`

## Results

### Episode outcomes

| Status | Episodes | Mean steps | Mean duration |
|---|---:|---:|---:|
| success | 44 | 292.0 | 11.43 s |
| timeout | 56 | 450.0 | 17.22 s |

### Which vial was placed

Among the 44 successful episodes:

| Vial | Successful episodes |
|---|---:|
| `vial_1` | 31 |
| `vial_2` | 12 |
| `vial_3` | 1 |

Among the 56 timeout episodes, 9 had a vial flagged as placed but did not pass
the 25-step confirmation (or timed out before confirmation):

| Placed vial(s) in timeout | Episodes |
|---|---:|
| none | 47 |
| `vial_2` | 4 |
| `vial_1` | 3 |
| `vial_3` | 1 |
| `vial_1` + `vial_2` | 1 |

The remaining 47 episodes never placed any vial.

### Interpretation

- The policy succeeds on 44% of 100 independent episodes under the strict
  metric. With n=100 the 95% Wilson interval is still wide (34.7%–53.8%).
- The policy strongly favors `vial_1`; `vial_3` was placed in only one
  successful episode. This is a useful failure-mode signal for the next
  training iteration.
- The previous loose evaluation (`5/10 = 50%`) is **not comparable**: it used
  only 10 episodes and allowed reset pre-placement and push-only placements.
  Do not compare the two numbers as a regression or improvement.

## Artifacts

| File | Description |
|---|---|
| [results/run.json](results/run.json) | Full metadata, per-episode records and summary |
| [results/episodes.csv](results/episodes.csv) | One row per episode, including `placed_vials` |
| [results/summary.txt](results/summary.txt) | Human-readable run summary |
| [process_log.txt](process_log.txt) | Condensed terminal process log |
| [command.txt](command.txt) | Exact server and client commands |
| [environment.md](environment.md) | Hardware, software, model and training details |
| [model_metadata.json](model_metadata.json) | Correction of the recorded `model_id` |

The raw terminal log (`evals/vials_rack_left_baseline_terminal.log`) and the
69 GB model checkpoint remain local and are not committed.

## Metadata correction

`run.json` records:

```text
model_id = Jishoukai/grootn17-finetune_sreetz-so101_teleop_vials_rack_left
```

That Hugging Face repository was a partial, incorrectly trained upload and has
been deleted. The policy actually evaluated in this run was the local
checkpoint `~/Projects/Isaac-GR00T/ephemeral/so101_teleop_vials_rack_left_fixed`
at step 10000. The `--model_id` argument is metadata only; it does not affect
inference. See [model_metadata.json](model_metadata.json).

## Reproduce

1. Start the GR00T policy server with the local checkpoint (see
   [command.txt](command.txt)).
2. Run `lerobot_eval_client` with the recorded task, rename map, seed,
   action horizon and 100 episodes.
3. Results are written to `eval_results/<run_name>/` automatically.

The local checkpoint and dataset are not included in this repository. The
`training/config.yaml` file records the training setup, and the evaluation
results include the exact command and software versions.
