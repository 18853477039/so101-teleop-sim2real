#!/usr/bin/env python3
"""
Replace videos in a LeRobot v3 dataset with augmented/generated videos.

This script handles the mapping between source video naming conventions
(e.g., ego_001.mp4, external_D455_001.mp4) and the LeRobot dataset format
(e.g., videos/observation.images.ego/chunk-000/file-000.mp4).

Usage:
    # Replace videos without re-encoding (updates info.json to reflect h264 codec):
    python dataset_augment.py --dataset ./datasets/so101_teleop_cosmos --videos ./datasets/outputs
    
    # Replace videos with re-encoding to av1 (maintains original codec):
    python dataset_augment.py --dataset ./datasets/so101_teleop_cosmos --videos ./datasets/outputs --reencode
    
    # Dry run to see what would be done:
    python dataset_augment.py --dataset ./datasets/so101_teleop_cosmos --videos ./datasets/outputs --dry-run
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path


# Mapping from source video prefix to dataset video key
CAMERA_MAPPING = {
    "ego": "observation.images.ego",
    "external_D455": "observation.images.external_D455",
}


def get_source_videos(videos_path: Path) -> dict:
    """
    Scan the videos directory and return a mapping of (camera_key, episode_index) -> source_path.
    
    Expected source structure:
        videos_path/
            ego_001.mp4
            ego_002.mp4
            ...
            external_D455_001.mp4
            ...
    """
    source_videos = {}
    
    for video_file in videos_path.iterdir():
        if not video_file.is_file() or video_file.suffix.lower() != ".mp4":
            continue
        
        # Get filename without extension (e.g., "ego_001" from "ego_001.mp4")
        file_stem = video_file.stem
        
        # Parse filename to extract camera prefix and episode number
        # Expected format: {camera_prefix}_{episode_number:03d}
        for camera_prefix, camera_key in CAMERA_MAPPING.items():
            if file_stem.startswith(camera_prefix + "_"):
                # Extract episode number (1-indexed in source, 0-indexed in dataset)
                try:
                    episode_str = file_stem[len(camera_prefix) + 1:]
                    episode_num = int(episode_str)
                    episode_index = episode_num - 1  # Convert to 0-indexed
                    
                    source_videos[(camera_key, episode_index)] = video_file
                except ValueError:
                    print(f"Warning: Could not parse episode number from file: {video_file.name}")
                break
    
    return source_videos


def get_dataset_video_path(dataset_path: Path, camera_key: str, episode_index: int, chunk_index: int = 0) -> Path:
    """Get the target path for a video in the dataset."""
    return (
        dataset_path
        / "videos"
        / camera_key
        / f"chunk-{chunk_index:03d}"
        / f"file-{episode_index:03d}.mp4"
    )


def get_video_info(video_path: Path) -> dict:
    """Get video codec and other info using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,pix_fmt",
        "-of", "json",
        str(video_path),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {result.stderr}")
    
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise RuntimeError(f"No video streams found in {video_path}")
    
    return data["streams"][0]


def reencode_to_av1(source_path: Path, dest_path: Path, fps: int = 30) -> None:
    """Re-encode a video to AV1 codec using SVT-AV1 (fast encoder)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-i", str(source_path),
        "-c:v", "libsvtav1",  # SVT-AV1 encoder (much faster than libaom-av1)
        "-crf", "30",  # Quality (lower = better)
        "-preset", "6",  # Speed preset (0=slow/best, 13=fast/worst), 6 is good balance
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-an",  # No audio
        str(dest_path),
    ]
    
    print(f"  Re-encoding to AV1: {source_path.name} -> {dest_path.name}")
    # Use Popen to show progress instead of blocking silently
    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE,
        text=True
    )
    _, stderr = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr}")
    print(f"  Done: {dest_path.name}")


def copy_video(source_path: Path, dest_path: Path) -> None:
    """Copy a video file without re-encoding."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, dest_path)
    print(f"  Copied: {source_path.name} -> {dest_path.name}")


def update_info_json(dataset_path: Path, new_codec: str) -> None:
    """Update the info.json file to reflect the new video codec."""
    info_path = dataset_path / "meta" / "info.json"
    
    with open(info_path, "r") as f:
        info = json.load(f)
    
    # Update codec for all video features
    for key, feature in info["features"].items():
        if feature.get("dtype") == "video":
            if "info" in feature:
                old_codec = feature["info"].get("video.codec", "unknown")
                feature["info"]["video.codec"] = new_codec
                print(f"  Updated {key}: codec {old_codec} -> {new_codec}")
    
    with open(info_path, "w") as f:
        json.dump(info, f, indent=4)
    
    print(f"Updated: {info_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Replace videos in a LeRobot v3 dataset with augmented/generated videos."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to the LeRobot v3 dataset directory",
    )
    parser.add_argument(
        "--videos",
        type=str,
        required=True,
        help="Path to the directory containing new videos (with ego_XXX and external_D455_XXX folders)",
    )
    parser.add_argument(
        "--reencode",
        action="store_true",
        default=False,
        help="Re-encode videos to AV1 codec (default: False, just copy and update metadata)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Backup original videos before replacing",
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    videos_path = Path(args.videos)
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not videos_path.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_path}")
    
    # Load dataset info
    info_path = dataset_path / "meta" / "info.json"
    with open(info_path, "r") as f:
        info = json.load(f)
    
    total_episodes = info.get("total_episodes", 0)
    fps = info.get("fps", 30)
    
    print(f"Dataset: {dataset_path}")
    print(f"  Total episodes: {total_episodes}")
    print(f"  FPS: {fps}")
    print()
    
    # Get source videos
    source_videos = get_source_videos(videos_path)
    print(f"Found {len(source_videos)} source videos:")
    for (camera_key, episode_index), source_path in sorted(source_videos.items()):
        print(f"  {camera_key} ep{episode_index}: {source_path.name}")
    print()
    
    if not source_videos:
        print("No source videos found. Expected structure:")
        print("  videos_path/ego_001.mp4")
        print("  videos_path/external_D455_001.mp4")
        return
    
    # Check source video properties
    sample_source = next(iter(source_videos.values()))
    source_info = get_video_info(sample_source)
    source_codec = source_info.get("codec_name", "unknown")
    print(f"Source video codec: {source_codec}")
    print(f"Re-encoding to AV1: {args.reencode}")
    print()
    
    if args.dry_run:
        print("=== DRY RUN - No changes will be made ===")
        print()
    
    # Process each source video
    replaced_count = 0
    for (camera_key, episode_index), source_path in sorted(source_videos.items()):
        dest_path = get_dataset_video_path(dataset_path, camera_key, episode_index)
        
        print(f"Processing: {camera_key} episode {episode_index}")
        print(f"  Source: {source_path}")
        print(f"  Dest:   {dest_path}")
        
        if args.dry_run:
            if args.reencode:
                print(f"  [DRY RUN] Would re-encode to AV1")
            else:
                print(f"  [DRY RUN] Would copy (no re-encoding)")
            print()
            replaced_count += 1
            continue
        
        # Backup original if requested
        if args.backup and dest_path.exists():
            backup_path = dest_path.with_suffix(".mp4.bak")
            if not backup_path.exists():
                shutil.copy2(dest_path, backup_path)
                print(f"  Backed up original to: {backup_path.name}")
        
        # Replace video
        if args.reencode:
            reencode_to_av1(source_path, dest_path, fps=fps)
        else:
            copy_video(source_path, dest_path)
        
        replaced_count += 1
        print()
    
    # Update info.json if not re-encoding
    if not args.reencode and not args.dry_run and source_codec != "av1":
        print("Updating dataset metadata...")
        update_info_json(dataset_path, source_codec)
        print()
    
    print(f"{'Would replace' if args.dry_run else 'Replaced'} {replaced_count} videos")
    
    if not args.reencode and not args.dry_run:
        print(f"\nNote: Videos were copied without re-encoding.")
        print(f"      Dataset info.json was updated to reflect '{source_codec}' codec.")


if __name__ == "__main__":
    main()
