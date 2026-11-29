# GTC26 Sim2Real Workshop — Original Documentation

Upstream documentation for the GTC26 Sim2Real Workshop teleoperation
environment, preserved for reference. For this repository's evaluation work,
experiments and results, see the [project README](../README.md).

Source: [isaac-sim/Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop).

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab/)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)

![](../banner.jpg)

[](https://github.com/user-attachments/assets/39d67d5d-b2f9-4184-9aa8-4c874476afd0)

[example.webm](https://github.com/user-attachments/assets/f66d9502-2cda-4ac9-b0ff-f750d6b19e2d)

Sample environment for the LeRobot SO-101 robot in Isaac Lab to collect
demonstrations in simulation. This can be utilized to later procedurally scale
up datasets using various methods of domain randomization and style transfer
techniques.

Episodes are recorded directly to a LeRobot Dataset and can quickly be uploaded
to the Hugging Face Hub.

## Tasks

### Debug envs

- `Lerobot-So101-Teleop-Base` : Teleop debug
- `Lerobot-So101-Teleop-Task` : Lightbox, cameras, non-task related debug

### Tasks

- `Lerobot-So101-Teleop-Vials-To-Tray-Left` - simple pick and place from mat to a blue tray
- `Lerobot-So101-Teleop-Vials-To-Rack-Left` - main task for the workshop - pick up the vial and place it in the yellow rack

## Installation

The steps below install this repository; the upstream workshop repository is
linked at the top of this document.

- Create a Conda environment:

    ```bash
    conda create -y -n lerobot-isaac-lab python=3.11
    ```

- In the new environment, install the following:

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
    git clone https://github.com/18853477039/so101-teleop-sim2real.git
    cd so101-teleop-sim2real
    git lfs fetch # assets
    uv pip install -e source/lerobot_so101_teleop
    cd ..

    git clone https://github.com/huggingface/lerobot.git
    cd lerobot
    git checkout e670ac5daf9b76 # Add basic PEFT support to train script + record module (#1411)
    uv pip install -e ".[groot]"
    uv pip install ninja "packaging>=24.2,<26.0"
    uv pip install "flash-attn>=2.5.9,<3.0.0" --no-build-isolation

    # Fix numpy dependency
    uv pip install numpy==1.26.0 lxml==4.9.4 packaging==23.2
    ```

- Make sure your LeRobot _Leader_ arm has been
  [calibrated](https://huggingface.co/docs/lerobot/en/so101#calibrate).

- Set the SO-101 leader port and id environment variables:

    ```bash
    export TELEOP_PORT=<so-101 leader port>
    export TELEOP_ID=<so-101 leader id>
    ```

- Verify that the extension is correctly installed by listing the available
  tasks:

    ```bash
    list_envs
    ```

    You should see several environments named like `Lerobot-So101-Teleop-*`.

- Run the environment:

    ```bash
    lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
    ```

- Get familiar with the teleoperation feeling.

## Quick start

To run the sim2real environment, set the SO-101 leader port and id environment
variables (see [Installation](#installation)), then start teleoperation:

```bash
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6 lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left
```

Add dataset arguments to enable recording:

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

## Record a dataset

- Run the environment and include the dataset repo-id and repo-root (they will
  get created if they do not already exist):

    ```bash
    lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --repo_id ${HF_USER}/so101_teleop \
    --repo_root $(pwd)/datasets/so101_teleop \
    --task_name "Pick up the yellow ring and put it on the pole"
    ```

    - Click `S` to start/stop the recording.
    - Click `C` to cancel the current recording (very useful).
    - Reset the environment with `R`; this also stops the recording.
    - Episodes are queued for processing while you work.
    - When you are done recording, look for the message
      `[INFO]: No more episodes in queue. Stopping processor thread...`
    - Exit the simulation with `Ctrl+C`.

## Playback & Upload

- To play back dataset episodes, use the LeRobot rerun visualizer:

    ```bash
    lerobot-dataset-viz \
    --repo-id ${HF_USER}/so101_teleop \
    --root $(pwd)/datasets/so101_teleop \
    --episode-index 0 # or other episode
    ```

- To push your dataset to the Hugging Face Hub (optional):

    ```bash
    python scripts/lerobot_utils.py \
    --push \
    --repo-id sreetz-nv/so101_teleop_vials_to_tray_more_dr \
    --root /home/sreetz/lerobot_so101_teleop/datasets/so101_teleop_vials_to_tray_more_dr \
    --tags robotics so101 pick-and-place
    ```

## Cosmos

Augmenting with COSMOS is a manual process.

### Record videos

Start by collecting a small dataset (5-10 episodes) with the `--cosmos` flag:

```bash
export HF_USER=liorbenhorin-nv
export DATASET=so101_teleop_vials_rack_left
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --repo_id $HF_USER/$DATASET \
    --repo_root $(pwd)/datasets/$DATASET \
    --task_name "Pick up the vial and place it in the rack" \
    --save_mp4 --depth --instance_id_seg
```

The RGB, depth and segmentation videos will be saved at
`$(pwd)/datasets/$DATASET/mp4/`.

Create the inference spec files:

```bash
python cosmos/spec_gen.py $(pwd)/datasets/$DATASET/mp4/$DATASET --spec_template cosmos/spec_template.yaml
```

### Setup COSMOS inference node

Run the [launchable using this link](https://brev.nvidia.com/launchable/deploy?launchableID=env-38ypzfnPsPIZDSujel3YYYZYfcm)
and connect to your instance once it is ready.

Copy data to the instance:

```bash
export BREV_INSTANCE_ID=<your instance name>
brev cp ./cosmos/launchable/run_all.sh $BREV_INSTANCE_ID:~/cosmos-transfer2.5
brev cp ./datasets/$DATASET/mp4/$DATASET $BREV_INSTANCE_ID:~/cosmos-transfer2.5/assets
```

Now, on the Brev instance:

```bash
./run_transfer2.5_docker.sh
# now you are inside the container
hf auth login
./run_all.sh assets/$DATASET # <--- inference will land at ./outputs
```

Download the results from the instance:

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

Update the dataset with the processed videos:

```bash
python cosmos/dataset_utils/dataset_augment.py \
  --dataset datasets/$DATASET \
  --videos datasets/$DATASET/cosmos_output
```

Push to the hub afterwards.

## Mimic

Record using:

```bash
lerobot_agent --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --mimic_record \
    --mimic_output_path "$(pwd)/mimic"
```

Replay:

```bash
lerobot_replay --task Lerobot-So101-Teleop-Vials-To-Rack-Left \
    --mimic_recording "$(pwd)/mimic/user_demo.hdf5"
```

## Evaluate policy

We assume you have already trained a model based on the collected data (either
in simulation or in the real world) and have a model ready to use.

```bash
    lerobot_eval \
    --task Lerobot-So101-Teleop-Vials-To-Tray-Left-Eval \
    --policy_path sreetz-nv/gr00t-so101_teleop_vials_tray_merged
```

If your policy uses different camera names, provide a mapping. The key is the
simulated camera name and the value is the policy camera name.

```bash
    --rename_map '{"ego":"front", "external":"top"}'
```

For client/server evaluation with persistent per-episode results, see the
[project README](../README.md#evaluate-a-policy).

## Creating new Tasks

To learn how to add new tasks, [follow this guide](../source/lerobot_so101_teleop/docs/tasks.md).

## Contributors

- Thank you [LycheeAI](https://lycheeai-hub.com/) for making the SO-101 arm
  available in USD format.
  [https://github.com/MuammerBay/so-arm101-ros2-bridge/tree/main/IsaacSim_USD](https://github.com/MuammerBay/so-arm101-ros2-bridge/tree/main/IsaacSim_USD)
- Contributions are welcome via pull requests.

## Limitations

- Simulated teleoperation can be hard, but training makes perfect.
