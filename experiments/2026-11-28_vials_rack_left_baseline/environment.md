# Environment and model

## Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32,607 MiB |
| GPU driver | 580.178.04 |
| CPU | AMD Ryzen 9 9950X3D, 16 cores / 32 threads |
| RAM | 94,132 MB total |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-149-generic |

## Software stack

| Package | Version |
|---|---|
| Isaac Sim | 5.1.0 |
| Isaac Lab | 0.47.2 |
| LeRobot | 0.4.3 |
| PyTorch | 2.7.0+cu128 |
| NumPy | 1.26.4 |
| Rerun SDK | 0.26.2 |
| FlashAttention | 2.8.3.post2 |
| Python | 3.11 (conda env `lerobot-isaac-lab`) |

The evaluation was run from the `lerobot-isaac-lab` conda environment with
`LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6` to avoid the Isaac Sim /
LeRobot libstdc++ conflict.

## Policy model

The served model is a local GR00T N1.7 fine-tune:

| Field | Value |
|---|---|
| Architecture | `Gr00tN1d7` |
| Backbone | `nvidia/Cosmos-Reason2-2B` (Qwen) |
| Precision | bfloat16 |
| Hidden size | 1024 |
| Training action horizon | 40 |
| Served checkpoint | `~/Projects/Isaac-GR00T/ephemeral/so101_teleop_vials_rack_left_fixed` |
| Served step | 10000 |
| Final training loss | 0.0198 |
| Training dataset | `sreetz-nv/so101_teleop_vials_rack_left` |
| Training dataset path | `sreetz-nv_so101_teleop_vials_rack_left_conv/sreetz-nv/so101_teleop_vials_rack_left` |

Training configuration (copied from the checkpoint's `experiment_cfg/`):

- `max_steps=10000`
- `global_batch_size=16`, `gradient_accumulation_steps=2`
- `learning_rate=1e-4`, cosine schedule, `warmup_ratio=0.05`
- `weight_decay=1e-5`, `paged_adamw_8bit`
- `bf16=true`, `use_flash_attention=true`
- `tune_llm=false`, `tune_visual=false`
- `tune_projector=true`, `tune_diffusion_model=true`, `tune_vlln=true`
- Save every 2000 steps; final checkpoint 10000

The 69 GB local checkpoint is **not** included in this repository. The
`training/config.yaml` and `training/final_model_config.json` files are included
for reproducibility.

## Evaluation setup

| Field | Value |
|---|---|
| Task | `Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval` |
| Seed | 1984 |
| Episodes | 100 |
| Action horizon | 16 |
| Warmup steps | 10 |
| Episode length | 7.5 s (450 control steps at 60 Hz) |
| Language instruction | "Pick up the vial and place it in the yellow rack" |
| Camera rename map | `external_D455 -> front`, `ego -> wrist` |
| Success termination | `vial_placed_on_rack_termination` |
| Pre-placed vials at reset | disabled (`rack_placement_prob=0.0`) |
| Required lift | `min_lift_height=0.10 m` while in contact |
| Success confirmation | 25 consecutive steps |

## Metadata correction

`run.json` records `model_id = Jishoukai/grootn17-finetune_sreetz-so101_teleop_vials_rack_left`.
That Hugging Face repository was a partial, incorrect upload and has been deleted.
The actual evaluated policy was the local checkpoint listed above. The
`--model_id` argument is metadata only; it does not affect inference.
