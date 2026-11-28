FROM nvidia/cuda:12.8.0-devel-ubuntu24.04
RUN apt-get update && apt-get install -y \
    software-properties-common \
    build-essential \
    cmake \
    git \
    curl \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /

RUN git clone https://github.com/NVIDIA/Isaac-GR00T.git 
WORKDIR /Isaac-GR00T
RUN uv sync --python 3.10 --extra gpu
RUN uv pip install -e .

ENV VIRTUAL_ENV="/Isaac-GR00T/.venv"
ENV PATH="/Isaac-GR00T/.venv/bin:$PATH"
RUN echo "source /Isaac-GR00T/.venv/bin/activate" >> /root/.bashrc

WORKDIR /Isaac-GR00T/gr00t/eval/real_robot/SO100
RUN uv pip install -e .
RUN uv pip install feetech-servo-sdk

# for rerun GUI
RUN apt-get update && apt-get install -y \
    libx11-6 \
    libxcb1 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libgl1 \
    libegl1 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /

COPY docker/utils.sh /root/tmp/utils.sh
RUN cat /root/tmp/utils.sh >> /root/.bashrc && rm /root/tmp/utils.sh
