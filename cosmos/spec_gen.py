import argparse
import json
import random
from pathlib import Path
from typing import NamedTuple

import yaml
from jinja2 import Template

parser = argparse.ArgumentParser(description="Generate spec files from video directories")
parser.add_argument("videos_dir", type=Path, help="Path to videos directory")
parser.add_argument("--seed", type=int, default=2016, help="Random seed for reproducibility")
parser.add_argument("--spec_template", type=Path, default=Path("cosmos/spec_template.yaml"), help="Path to spec template file")
parser.add_argument("--repeat", type=int, default=1, help="Number of times to repeat the spec generation")
args = parser.parse_args()

LIGHTING_MODES = [
    "bright, controlled lighting",
    "dim, soft lighting",
    "dark, no lighting",
    "florecent, blue lighting",
    "tungsten, warm lighting",
    "overexposed, bright lighting",
    "underexposed, dark lighting",
    "mixed lighting, bright and dark areas",
    "red lighting",
    "colored neon lighting",
]

MAT_COLORS = [
    "dark black",
    "gray",
    "white",
    "light gray",
    "dark gray",
    "light blue",
    "dark blue",
    "light green",
    "dark green",
    "light red",
    "dark red",
]

BG_COLORS = [
    "white",
    "gray"
]

ROBOT_COLORS = [
    "orange",
    "teal",
    "white",
    "black",
]


class EpisodeParams(NamedTuple):
    lighting_mode: str
    mat_color: str
    robot_color: str
    bg_color: str


def get_episode_params(episode: str, seed: int) -> EpisodeParams:
    """Deterministically select all random params for an episode."""
    rng = random.Random(seed + int(episode))
    return EpisodeParams(
        lighting_mode=rng.choice(LIGHTING_MODES),
        mat_color=rng.choice(MAT_COLORS),
        robot_color=rng.choice(ROBOT_COLORS),
        bg_color=rng.choice(BG_COLORS),
    )


def main():
    videos_dir = args.videos_dir.resolve()
    template = Template((args.spec_template).read_text())

    for name_dir in sorted(videos_dir.iterdir()):
        if not name_dir.is_dir():
            continue
        name = name_dir.name

        for i in range(args.repeat):
            _seed = args.seed + i * 10007
            for video_path in name_dir.glob(f"{name}_rgb_*.mp4"):
                episode = video_path.stem.split("_")[-1]
                params = get_episode_params(episode, _seed)
                print(
                    f"{video_path.name}: {episode}: {name} [{params.lighting_mode}] [{params.mat_color}] [{params.robot_color}] [{params.bg_color}]"
                )

                rendered = template.render(
                    name=name,
                    episode=episode,
                    repeat=i,
                    lighting_mode=params.lighting_mode,
                    mat_color=params.mat_color,
                    seed=_seed,
                    robot_color=params.robot_color,
                    bg_color=params.bg_color,
                )
                spec = yaml.safe_load(rendered)

                output_path = videos_dir / f"{name}_{episode}_{i}.json"
                output_path.write_text(json.dumps(spec, indent=4))


if __name__ == "__main__":
    main()
