#!/usr/bin/env python3
"""
Extract video from a LeRobot v3 dataset for a specific episode.

Usage:
    # Extract all cameras combined side-by-side (default):
    python extract_episode_video.py --dataset ./downloads --episode 75 --output episode_75.mp4
    
    # Extract a specific camera view:
    python extract_episode_video.py --dataset ./downloads --episode 75 --camera observation.images.ego --output episode_75_ego.mp4
    
    # Extract all cameras as separate files:
    python extract_episode_video.py --dataset ./downloads --episode 75 --all-cameras --output episode_75.mp4
"""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd


def get_episode_video_info(dataset_path: Path, episode_index: int):
    """Read episode metadata and return video timestamps."""
    # Load episode parquet
    episodes_parquet = dataset_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(episodes_parquet)
    
    # Filter for the requested episode
    episode_row = df[df["episode_index"] == episode_index]
    if episode_row.empty:
        raise ValueError(f"Episode {episode_index} not found in dataset")
    
    episode = episode_row.iloc[0]
    
    # Get info.json to find video keys
    info_path = dataset_path / "meta" / "info.json"
    with open(info_path) as f:
        info = json.load(f)
    
    # Find all video features
    video_keys = [
        key for key, val in info["features"].items() 
        if val.get("dtype") == "video"
    ]
    
    video_info = {}
    for video_key in video_keys:
        chunk_col = f"videos/{video_key}/chunk_index"
        file_col = f"videos/{video_key}/file_index"
        from_ts_col = f"videos/{video_key}/from_timestamp"
        to_ts_col = f"videos/{video_key}/to_timestamp"
        
        video_info[video_key] = {
            "chunk_index": int(episode[chunk_col]),
            "file_index": int(episode[file_col]),
            "from_timestamp": float(episode[from_ts_col]),
            "to_timestamp": float(episode[to_ts_col]),
        }
    
    return video_info, info


def extract_video_segment(
    dataset_path: Path,
    video_key: str,
    chunk_index: int,
    file_index: int,
    from_timestamp: float,
    to_timestamp: float,
    output_path: Path,
):
    """Extract a video segment using ffmpeg."""
    # Build video path based on v3 format
    video_path = (
        dataset_path 
        / "videos" 
        / video_key 
        / f"chunk-{chunk_index:03d}" 
        / f"file-{file_index:03d}.mp4"
    )
    
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    duration = to_timestamp - from_timestamp
    
    # Use ffmpeg to extract the segment
    # -ss before -i for fast seeking, -t for duration
    # Re-encode to H.264 for compatibility (source is AV1)
    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-ss", str(from_timestamp),
        "-i", str(video_path),
        "-t", str(duration),
        "-c:v", "libx264",  # Re-encode to H.264 for compatibility
        "-preset", "fast",
        "-crf", "18",  # High quality
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    
    print(f"Extracting video segment:")
    print(f"  Source: {video_path}")
    print(f"  Time range: {from_timestamp:.3f}s - {to_timestamp:.3f}s (duration: {duration:.3f}s)")
    print(f"  Output: {output_path}")
    print()
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg stderr:", result.stderr)
        raise RuntimeError(f"ffmpeg failed with return code {result.returncode}")
    
    print(f"Successfully extracted video to: {output_path}")


def extract_and_combine_videos(
    dataset_path: Path,
    video_info: dict,
    output_path: Path,
    layout: str = "hstack",  # "hstack" for side-by-side, "vstack" for top-bottom
):
    """Extract all camera views and combine them into a single video."""
    import tempfile
    import os
    
    camera_keys = list(video_info.keys())
    
    if len(camera_keys) == 1:
        # Only one camera, just extract it
        cam_info = video_info[camera_keys[0]]
        extract_video_segment(
            dataset_path=dataset_path,
            video_key=camera_keys[0],
            chunk_index=cam_info["chunk_index"],
            file_index=cam_info["file_index"],
            from_timestamp=cam_info["from_timestamp"],
            to_timestamp=cam_info["to_timestamp"],
            output_path=output_path,
        )
        return
    
    # Build ffmpeg command with multiple inputs
    cmd = ["ffmpeg", "-y"]
    
    # Add all video inputs with seeking
    for camera_key in camera_keys:
        cam_info = video_info[camera_key]
        video_path = (
            dataset_path 
            / "videos" 
            / camera_key 
            / f"chunk-{cam_info['chunk_index']:03d}" 
            / f"file-{cam_info['file_index']:03d}.mp4"
        )
        duration = cam_info["to_timestamp"] - cam_info["from_timestamp"]
        
        cmd.extend([
            "-ss", str(cam_info["from_timestamp"]),
            "-t", str(duration),
            "-i", str(video_path),
        ])
        
        print(f"Input: {camera_key}")
        print(f"  Source: {video_path}")
        print(f"  Time range: {cam_info['from_timestamp']:.3f}s - {cam_info['to_timestamp']:.3f}s")
    
    # Build filter for combining videos
    if layout == "hstack":
        # Side-by-side layout
        filter_complex = f"[0:v][1:v]hstack=inputs={len(camera_keys)}"
    else:
        # Top-bottom layout
        filter_complex = f"[0:v][1:v]vstack=inputs={len(camera_keys)}"
    
    cmd.extend([
        "-filter_complex", filter_complex,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ])
    
    print(f"\nCombining {len(camera_keys)} cameras ({layout})...")
    print(f"Output: {output_path}")
    print()
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ffmpeg stderr:", result.stderr)
        raise RuntimeError(f"ffmpeg failed with return code {result.returncode}")
    
    print(f"Successfully created combined video: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract video from a LeRobot v3 dataset for a specific episode."
    )
    parser.add_argument(
        "--dataset", 
        type=str, 
        required=True,
        help="Path to the LeRobot v3 dataset directory"
    )
    parser.add_argument(
        "--episode", 
        type=int, 
        required=True,
        help="Episode index to extract"
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Specific camera/video key to extract (e.g., 'observation.images.ego'). "
             "If not specified, combines all cameras side-by-side."
    )
    parser.add_argument(
        "--all-cameras",
        action="store_true",
        help="Extract all cameras as separate files (adds camera name suffix to output)"
    )
    parser.add_argument(
        "--layout",
        type=str,
        choices=["hstack", "vstack"],
        default="hstack",
        help="Layout for combined video: 'hstack' (side-by-side) or 'vstack' (top-bottom). Default: hstack"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output MP4 file path. Default: episode_{N}.mp4"
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List available cameras in the dataset and exit"
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    # Get video info for the episode
    video_info, info = get_episode_video_info(dataset_path, args.episode)
    
    if args.list_cameras:
        print("Available cameras:")
        for key in video_info:
            print(f"  - {key}")
        return
    
    # Set base output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(f"episode_{args.episode}.mp4")
    
    # Handle different extraction modes
    if args.camera:
        # Extract a specific camera
        if args.camera not in video_info:
            print(f"Camera '{args.camera}' not found. Available cameras:")
            for key in video_info:
                print(f"  - {key}")
            return
        
        cam_info = video_info[args.camera]
        extract_video_segment(
            dataset_path=dataset_path,
            video_key=args.camera,
            chunk_index=cam_info["chunk_index"],
            file_index=cam_info["file_index"],
            from_timestamp=cam_info["from_timestamp"],
            to_timestamp=cam_info["to_timestamp"],
            output_path=output_path,
        )
    
    elif args.all_cameras:
        # Extract all cameras as separate files
        base_name = output_path.stem
        suffix = output_path.suffix
        
        for camera_key in video_info:
            # Create output filename with camera suffix
            camera_suffix = camera_key.replace(".", "_").replace("/", "_")
            cam_output = output_path.parent / f"{base_name}_{camera_suffix}{suffix}"
            
            cam_info = video_info[camera_key]
            extract_video_segment(
                dataset_path=dataset_path,
                video_key=camera_key,
                chunk_index=cam_info["chunk_index"],
                file_index=cam_info["file_index"],
                from_timestamp=cam_info["from_timestamp"],
                to_timestamp=cam_info["to_timestamp"],
                output_path=cam_output,
            )
            print()
    
    else:
        # Default: combine all cameras
        print(f"Combining all {len(video_info)} cameras...")
        extract_and_combine_videos(
            dataset_path=dataset_path,
            video_info=video_info,
            output_path=output_path,
            layout=args.layout,
        )


if __name__ == "__main__":
    main()
