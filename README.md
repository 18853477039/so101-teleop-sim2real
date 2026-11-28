# GTC26 Sim2Real Workshop teleop environent!

Follow the installation steps below and learn how to collect demonstrations, record and upload your dataset to Huggingface hub.

### Tasks

#### Debug envs
- `Lerobot-So101-Teleop-Base` : Teleop debug
- `Lerobot-So101-Teleop-Task` : Lightbox, cameras, non-task related debug

#### Tasks
- `Lerobot-So101-Teleop-Vials-To-Tray-Left` - simple pick and place from mat to a blue tray
- `Lerobot-So101-Teleop-Vials-To-Rack-Left` - main task for the workshop - pick up the vial and place it in the yellow rack



## Quick start

To run the sim2real environment

Set SO-101 leader port and id enviroment variables

```bash
export TELEOP_PORT=<so-101 leader port>
export TELEOP_ID=<so-101 leader id>
```

Start teleoperation

```bash
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6 lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
```

Add dataset arguments to enable recording

```bash
    lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --repo_id sreetz-nv/so101_teleop_vials_to_tray_more_dr_test_delete \
    --repo_root $(pwd)/datasets/so101_teleop_vials_to_tray_more_dr \
    --task_name "Pick up the vial and place it on the tray"
```

```bash
lerobot-dataset-viz \
    --repo-id liorbenhorin-nv/so101_teleop_vials \
    --root $(pwd)/datasets/so101_teleop_vials \
    --episode-index 0 # or other episode
```

```bash
lerobot_utils \
    --push \
    --repo-id liorbenhorin-nv/so101_teleop_vials \
    --root $(pwd)/datasets/so101_teleop_vials \
    --tags robotics teleop vials
```

## Eval with the server

_Instruction how to start the server goes here_

```bash
    lerobot_eval_client \
    --task Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval \
    --rename_map '{"external_D455": "front", "ego": "wrist"}'
```

`--num_episodes` (default `10`) runs that many independent episodes; each
episode ends on success or the task timeout. Evaluation results are written
to `eval_results/<run_name>/` by default:

- `run.json` — task/seed/command/git/package/GPU metadata, per-episode records and summary
- `episodes.csv` — one row per episode (status, success, steps, duration, placed vial names)
- `summary.txt` — human-readable summary

Use `--results_dir`, `--run_name`, `--model_id` and `--notes` to organize a
run for sharing or committing to GitHub; `--no_save_results` disables saving.
`run.json` includes the command, working directory, git and GPU metadata;
review it before publishing. When running inside the teleop container, either
bind-mount `eval_results/` or pass `--results_dir outputs/eval_results`
(`outputs/` is already mounted).

The Eval configs use stricter success detection than the teleop task: no vial
is pre-placed in the rack at reset (`rack_placement_prob=0.0`), and a vial must
have been lifted while grasped (`min_lift_height=0.10` m) before it can count as
placed; pushing alone does not count.

```bash
    lerobot_eval_client \
    --task Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval \
    --rename_map '{"external_D455": "front", "ego": "wrist"}' \
    --policy_host localhost --policy_port 5555 \
    --model_id Jishoukai/so101-groot-checkpoint \
    --run_name so101_groot_eval \
    --notes "baseline sim-only checkpoint"
```


## Experiments

- [2026-11-28 Vials-to-Rack baseline](experiments/2026-11-28_vials_rack_left_baseline/README.md) — 100 episodes, 44/100 (44.0%) under the strict success metric, using a local GR00T N1.7 checkpoint. See [`experiments/`](experiments/README.md) for the report, commands, environment and structured results.


## Cosmos

Augmenting with COSMOS is a manual process

### Record videos

Start by collecting a small dataset (5-10) episode with the `--cosmos` flag
```bash
export HF_USER=liorbenhorin-nv
export DATASET=so101_teleop_vials_rack_left
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --repo_id $HF_USER/$DATASET \
    --repo_root $(pwd)/datasets/$DATASET \
    --task_name "Pick up the vial and place it in the rack" \
    --save_mp4 --depth --instance_id_seg
```
The RGB, Depth and Segmentation videos will be saved at `$(pwd)/datasets/$DATASET/mp4/`

Create the inference spec files:
```bash
python cosmos/spec_gen.py $(pwd)/datasets/$DATASET/mp4/$DATASET --spec_template cosmos/spec_template.yaml
```

### Setup COSMOS inference node

Run the [launchable using this link](https://brev.nvidia.com/launchable/deploy?launchableID=env-38ypzfnPsPIZDSujel3YYYZYfcm)
Connect to your instance once its ready.

copy data to instance 

```bash
export BREV_INSTANCE_ID=<your instance name>
brev cp ./cosmos/launchable/run_all.sh $BREV_INSTANCE_ID:~/cosmos-transfer2.5
brev cp ./datasets/$DATASET/mp4/$DATASET $BREV_INSTANCE_ID:~/cosmos-transfer2.5/assets
```

Now, on the brev instance
```bash
./run_transfer2.5_docker.sh
# now you are inside the container
hf auth login
./run_all.sh assets/$DATASET #<--- inference will land at ./outputs
```

Download the results from the instence
```bash
brev cp $BREV_INSTANCE_ID:~/cosmos-transfer2.5/outputs ./datasets/$DATASET/cosmos_outputs/
rm ./datasets/$DATASET/cosmos_outputs/*.txt
rm ./datasets/$DATASET/cosmos_outputs/*.json
rm ./datasets/$DATASET/cosmos_outputs/*.log
rm ./datasets/$DATASET/cosmos_outputs/*.yaml
rm ./datasets/$DATASET/cosmos_outputs/*_depth.mp4
rm ./datasets/$DATASET/cosmos_outputs/*_edge.mp4
rm ./datasets/$DATASET/cosmos_outputs/*_seg.mp4
```

Update the dataset with the processed videos

```bash
python cosmos/dataset_utils/dataset_augment.py \
  --dataset datasets/$DATASET \
  --videos datasets/$DATASET/cosmos_output
```

Push to hub


### Mimic

record using

```bash
lerobot_agent --task  Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --mimic_record \
    --mimic_output_path "$(pwd)/mimic"
```

replay

```bash
lerobot_replay --task  Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --mimic_recording "$(pwd)/mimic/user_demo.hdf5"
```

# Lerobot SO-101 Teleop Isaac Lab environment


[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)


![](./banner.jpg)


[](https://github.com/user-attachments/assets/39d67d5d-b2f9-4184-9aa8-4c874476afd0)


[example.webm](https://github.com/user-attachments/assets/f66d9502-2cda-4ac9-b0ff-f750d6b19e2d)

Sample Environment for the LeRobot SO-101 Robot in Isaac Lab to collect demonstrations in a simulation. This can be utilized to later procedurally scale up datasets using various methods of domain randomization and style transfer techniques ✨ 🤖

Episoded are recorded directly to Lerobot Dataset, and can quickly be uploaded to HuggingFace Hub 🚀



## Installation

- Create a Conda environment
    ```bash
    conda create -y -n lerobot-isaac-lab python=3.11
    ```

- In your the new environment, Install the following:

    
    ```bash
    conda install ffmpeg=7.1.1 -c conda-forge

    pip install uv

    # install Isaac Sim
    uv pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
    # run isaac sim and accept the EULA
    isaacsim
  
    # Install Isaac Lab
    git clone https://github.com/isaac-sim/IsaacLab.git
    cd IsaacLab
    git checkout v2.3.0
    ./isaaclab.sh -i
    cd ..

    # Install this repo!
    git clone https://github.com/liorbenhorin/lerobot_so101_teleop.git
    cd lerobot_so101_teleop
    git lfs fetch # assets
    uv pip install -e source/lerobot_so101_teleop
    cd ..

    git clone https://github.com/huggingface/lerobot.git
    cd lerobot
    git checkout e670ac5daf9b76 # Add  basic PEFT support to train script + record module (#1411)
    uv pip install -e ".[groot]"
    uv pip install ninja "packaging>=24.2,<26.0"
    uv pip install "flash-attn>=2.5.9,<3.0.0" --no-build-isolation

    # Fix numpy dependency
    uv pip install numpy==1.26.0 lxml==4.9.4 packaging==23.2
    ```

- Make sure your Lerobot _Leader_ arm has been [calibrated](https://huggingface.co/docs/lerobot/en/so101#calibrate).

- Set SO-101 leader port and id enviroment variables

    ```bash
    export TELEOP_PORT=<so-101 leader port>
    export TELEOP_ID=<so-101 leader id>
    ```

- Verify that the extension is correctly installed by listing the available tasks:

    ```bash
    list_envs
    ```
    You should see a several environments named like `Lerobot-So101-Teleop-*`


- Run the environment

    ```bash
    lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
    ```
- Get familiar with the teleop feeling

## Record a dataset

- Run the environment and include dataset repo-id and repo-root (They will get created if not already exists)

    ```bash
    lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --repo_id ${HF_USER}/so101_teleop \
    --repo_root $(pwd)/datasets/so101_teleop \
    --task_name "Pick up the yellow ring and put it on the pole"
    ```

    - Click `S` to start/stop the recording. 
    - Click `C` to cancel current recording (Very useful!).
    - Reset the environment `R` will also stop the recording.
    - Episodes are queued for processing, while you work.
    - When you are done recodring, look for this massage in the console: `[INFO]: No more episodes in queue. Stopping processor thread...`
    - Exit the simulation with `Ctrl+C`.


## Playback & Upload

- To playback dataset episodes, use lerobot rerun visualizer
    ```bash
    lerobot-dataset-viz \
    --repo-id ${HF_USER}/so101_teleop \
    --root $(pwd)/datasets/so101_teleop \
    --episode-index 0 # or other episode
    ```

- To push your dataset to HuggingFace Hub (Optional)
    ```bash
    python scripts/lerobot_utils.py \
    --push \
    --repo-id sreetz-nv/so101_teleop_vials_to_tray_more_dr \
    --root /home/sreetz/lerobot_so101_teleop/datasets/so101_teleop_vials_to_tray_more_dr \
    --tags robotics so101 pick-and-place
    ```

    

## Evaluate policy

We assume you already trained a model based on the data collected (either in simulation or in real) and have a model ready to use

```bash
    lerobot_eval \
    --task Lerobot-So101-Teleop-Vials-To-Tray-Left-Eval \
    --policy_path sreetz-nv/gr00t-so101_teleop_vials_tray_merged
```

If your policy has differnt camera names, you can also provide a mapping.
The key is the simulated camera name and the value is the policy camera name.

```bash
    --rename_map '{"ego":"front", "external":"top"}'
```

## Creating new Tasks

To learn how to add new tasks, [follow this guide](source/lerobot_so101_teleop/docs/tasks.md)

## Contributors

- Thank you [LycheeAI](https://lycheeai-hub.com/) for making the SO101 arm available in USD format  💚 [https://github.com/MuammerBay/so-arm101-ros2-bridge/tree/main/IsaacSim_USD](https://github.com/MuammerBay/so-arm101-ros2-bridge/tree/main/IsaacSim_USD)

- Contributions are welcome via pull requests

## Limitations

- Simulated teleoperation can be hard - but training makes perfect 🏅


