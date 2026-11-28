#!/bin/bash

# Detect the ultimate Brev user. We will run the script as them.
if id "nvidia" &>/dev/null; then
  RUN_USER="nvidia"
elif id "shadeform" &>/dev/null; then
  RUN_USER="shadeform"
elif id "ubuntu" &>/dev/null; then
  RUN_USER="ubuntu"
else
  RUN_USER="root"
fi

sudo -u $RUN_USER bash -lc '
# Install required packages
sudo apt-get update && sudo apt-get install -y git-lfs bc

# Move into $HOME/cosmos-transfer2.5
cd $HOME/cosmos-transfer2.5

# Initialize git-lfs and pull LFS files to ensure complete clone
git lfs install
git lfs pull

# Build the Cosmos Transfer 2.5 docker image
docker build --ulimit nofile=131071:131071 -f Dockerfile . -t transfer2.5

# Create folders to share HuggingFace files and .venv with the container
# Use /ephemeral for large files (3TB disk) instead of $HOME (limited space on root filesystem)
HF_HOME=/ephemeral/.cache/huggingface
VENV_DIR=/ephemeral/.venv_transfer2.5
mkdir -p $HF_HOME
mkdir -p $VENV_DIR

# Find out number of GPUs and CPUs
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
NUM_CPUS=$(nproc)

# Set OMP_NUM_THREADS to FLOOR(NUM_CPUS/NUM_GPUS)
OMP_NUM_THREADS=$(echo "scale=0; $NUM_CPUS/$NUM_GPUS" | bc)

# Create script to run the container
VOL="-v $HF_HOME:/root/.cache/huggingface -v $HOME/cosmos-transfer2.5:/workspace -v $VENV_DIR:/workspace/.venv"
ENV="-e HF_HOME=/root/.cache/huggingface -e OMP_NUM_THREADS=$OMP_NUM_THREADS -e NUM_GPUS=$NUM_GPUS"
RUN_CMD="docker run -it --rm --ipc=host --name transfer2.5 $VOL $ENV transfer2.5"
echo "$RUN_CMD" > $HOME/run_transfer2.5_docker.sh
chmod +x $HOME/run_transfer2.5_docker.sh
'