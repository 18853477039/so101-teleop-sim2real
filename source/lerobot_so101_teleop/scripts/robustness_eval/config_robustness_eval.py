#!/usr/bin/env python3
"""
Configuration Robustness Evaluation Script

This script evaluates robot policy performance across different joint range configurations.
It systematically modifies the SO101_USD_MAPPING parameters to test robustness.
"""

import argparse
import json
import os
import select
import subprocess
import sys
import threading
import time
import tty
import termios
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import shutil


# Original SO101_USD_MAPPING values (baseline)
ORIGINAL_MAPPING = {
    "shoulder_pan": {"joint_min": -110, "joint_max": 110},
    "shoulder_lift": {"joint_min": -100, "joint_max": 100},
    "elbow_flex": {"joint_min": -100, "joint_max": 90},
    "wrist_flex": {"joint_min": -95, "joint_max": 95},
    "wrist_roll": {"joint_min": -160, "joint_max": 160},
    "gripper": {"joint_min": -10, "joint_max": 100},
}


def generate_config_variations() -> Dict[str, Dict]:
    """
    Generate symmetric and asymmetric variations of the SO101_USD_MAPPING.
    
    Symmetric variations: Keep the original mean value, change the range
    - Offset min and max in opposite directions (e.g., min-10, max+10)
    
    Asymmetric variations: Shift the mean value in positive direction, keep the range
    - Offset min and max in the same direction (e.g., min+10, max+10)
    
    Magnitudes: Medium (10 degrees), Large (20 degrees)
    
    Returns:
        Dictionary with config names as keys and modified mappings as values
    """
    configs = {"baseline": ORIGINAL_MAPPING.copy()}
    
    # Define variation magnitudes
    # Symmetric: keep mean, change range (min_offset = -max_offset)
    # Asymmetric: shift mean in one direction, keep range (min_offset = max_offset)
    variations = [
        ("symmetric_medium", -10, 10),    # Expands range, keeps mean
        ("symmetric_large", -20, 20),     # Expands range more, keeps mean
        ("asymmetric_medium", 10, 10),    # Shifts mean up by 10
        ("asymmetric_large", 20, 20),     # Shifts mean up by 20
    ]
    
    for var_name, min_offset, max_offset in variations:
        modified_mapping = {}
        for joint, ranges in ORIGINAL_MAPPING.items():
            modified_mapping[joint] = {
                "joint_min": ranges["joint_min"] + min_offset,
                "joint_max": ranges["joint_max"] + max_offset,
            }
        configs[var_name] = modified_mapping
    
    return configs


def modify_lerobot_interface(mapping: Dict, interface_path: Path, backup_path: Path):
    """
    Modify the SO101_USD_MAPPING in lerobot_interface.py
    
    Args:
        mapping: New joint mapping configuration
        interface_path: Path to lerobot_interface.py
        backup_path: Path to backup file
    """
    # Read the file
    with open(interface_path, 'r') as f:
        lines = f.readlines()
    
    # Find and replace the SO101_USD_MAPPING section
    modified_lines = []
    in_mapping = False
    mapping_started = False
    
    for i, line in enumerate(lines):
        if "SO101_USD_MAPPING = {" in line:
            in_mapping = True
            mapping_started = True
            modified_lines.append(line)
            
            # Write the new mapping
            for joint, ranges in mapping.items():
                modified_lines.append(f'        "{joint}": {{"joint_min": {ranges["joint_min"]}, "joint_max": {ranges["joint_max"]}}},\n')
            
            continue
        
        if in_mapping and line.strip() == "}":
            modified_lines.append(line)
            in_mapping = False
            continue
        
        if not in_mapping:
            modified_lines.append(line)
    
    # Write modified file
    with open(interface_path, 'w') as f:
        f.writelines(modified_lines)
    
    print(f"[INFO] Modified SO101_USD_MAPPING in {interface_path}")


def restore_backup(interface_path: Path, backup_path: Path):
    """Restore the original lerobot_interface.py from backup"""
    shutil.copy(backup_path, interface_path)
    print(f"[INFO] Restored original configuration from backup")


class KeyboardListener:
    """Listen for keyboard input in raw mode (non-blocking, immediate)"""
    
    def __init__(self):
        self.last_key = None
        self.running = True
        self.lock = threading.Lock()
        self.old_settings = None
        
    def start_raw_mode(self):
        """Put terminal in raw mode for immediate key detection"""
        try:
            self.old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        except Exception as e:
            print(f"[WARNING] Could not set raw mode: {e}")
    
    def stop_raw_mode(self):
        """Restore terminal to normal mode"""
        try:
            if self.old_settings:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
        except Exception as e:
            print(f"[WARNING] Could not restore terminal: {e}")
    
    def get_key(self) -> Optional[str]:
        """Get the last pressed key and clear it"""
        with self.lock:
            key = self.last_key
            self.last_key = None
            return key
    
    def listen(self):
        """Listen for keyboard input in a separate thread"""
        while self.running:
            try:
                # Check if input is available
                if sys.stdin in select.select([sys.stdin], [], [], 0.1)[0]:
                    key = sys.stdin.read(1).lower()
                    if key in ['s', 'f']:
                        with self.lock:
                            self.last_key = key
            except Exception:
                pass
    
    def stop(self):
        """Stop the listener"""
        self.running = False


def run_evaluation_with_feedback(
    task: str,
    policy_path: str,
    n_episodes: int,
    config_name: str,
    cumulative_stats: Dict,
    extra_args: List[str] = None
) -> Dict:
    """
    Run evaluation and collect real-time keyboard feedback.
    
    Args:
        task: Isaac Lab task name
        policy_path: Path to policy checkpoint
        n_episodes: Number of episodes to evaluate for this config
        config_name: Name of current configuration
        cumulative_stats: Dictionary to update with cumulative success/failure counts
        extra_args: Additional arguments to pass to lerobot_eval
        
    Returns:
        Dictionary with evaluation results for this configuration
    """
    print(f"\n{'='*80}")
    print(f"CONFIGURATION: {config_name}")
    print(f"{'='*80}")
    print(f"\nRunning {n_episodes} episodes for this configuration")
    print(f"Press 's' for SUCCESS or 'f' for FAILURE after each episode")
    print(f"Isaac Lab simulation starting...\n")
    
    results = {
        "config_name": config_name,
        "episodes": [],
        "num_successes": 0,
        "num_failures": 0,
        "success_rate": 0.0,
    }
    
    # Build command - run many episodes continuously
    cmd = [
        "lerobot_eval",
        "--task", task,
        "--policy_path", policy_path,
        "--num_episodes", str(n_episodes * 10),  # Run more than needed so it doesn't exit
    ]
    
    if extra_args:
        cmd.extend(extra_args)
    
    # Start subprocess
    process = None
    keyboard_listener = None
    
    try:
        # Launch Isaac Lab evaluation
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        
        print(f"[INFO] Isaac Lab process started (PID: {process.pid})")
        print(f"[INFO] Waiting for episodes...")
        print(f"[INFO] Press 's' for SUCCESS or 'f' for FAILURE after each episode")
        print(f"[INFO] Episode counter: 0/{n_episodes}\n")
        
        # Start keyboard listener with raw mode
        keyboard_listener = KeyboardListener()
        keyboard_listener.start_raw_mode()
        listener_thread = threading.Thread(target=keyboard_listener.listen, daemon=True)
        listener_thread.start()
        
        episode_count = 0
        last_print_time = time.time()
        
        # Wait for keyboard input for each episode
        while episode_count < n_episodes:
            key = keyboard_listener.get_key()
            
            if key == 's':
                episode_count += 1
                results["num_successes"] += 1
                cumulative_stats["total_successes"] += 1
                cumulative_stats["total_episodes"] += 1
                
                results["episodes"].append({
                    "episode_idx": episode_count,
                    "success": True,
                })
                
                # Calculate rates
                config_success_rate = (results['num_successes'] / episode_count) * 100
                config_fail_rate = (results['num_failures'] / episode_count) * 100
                overall_success_rate = (cumulative_stats['total_successes'] / cumulative_stats['total_episodes']) * 100
                overall_fail_rate = (cumulative_stats['total_failures'] / cumulative_stats['total_episodes']) * 100
                
                print(f"\n{'='*70}")
                print(f"✓ SUCCESS - Episode {episode_count}/{n_episodes}")
                print(f"{'='*70}")
                print(f"This Configuration:")
                print(f"  Successes: {results['num_successes']:3d}  ({config_success_rate:5.1f}%)")
                print(f"  Failures:  {results['num_failures']:3d}  ({config_fail_rate:5.1f}%)")
                print(f"  Total:     {episode_count:3d}")
                print(f"\nOverall (All Configurations):")
                print(f"  Successes: {cumulative_stats['total_successes']:3d}  ({overall_success_rate:5.1f}%)")
                print(f"  Failures:  {cumulative_stats['total_failures']:3d}  ({overall_fail_rate:5.1f}%)")
                print(f"  Total:     {cumulative_stats['total_episodes']:3d}")
                print(f"{'='*70}\n")
                
            elif key == 'f':
                episode_count += 1
                results["num_failures"] += 1
                cumulative_stats["total_failures"] += 1
                cumulative_stats["total_episodes"] += 1
                
                results["episodes"].append({
                    "episode_idx": episode_count,
                    "success": False,
                })
                
                # Calculate rates
                config_success_rate = (results['num_successes'] / episode_count) * 100
                config_fail_rate = (results['num_failures'] / episode_count) * 100
                overall_success_rate = (cumulative_stats['total_successes'] / cumulative_stats['total_episodes']) * 100
                overall_fail_rate = (cumulative_stats['total_failures'] / cumulative_stats['total_episodes']) * 100
                
                print(f"\n{'='*70}")
                print(f"✗ FAILURE - Episode {episode_count}/{n_episodes}")
                print(f"{'='*70}")
                print(f"This Configuration:")
                print(f"  Successes: {results['num_successes']:3d}  ({config_success_rate:5.1f}%)")
                print(f"  Failures:  {results['num_failures']:3d}  ({config_fail_rate:5.1f}%)")
                print(f"  Total:     {episode_count:3d}")
                print(f"\nOverall (All Configurations):")
                print(f"  Successes: {cumulative_stats['total_successes']:3d}  ({overall_success_rate:5.1f}%)")
                print(f"  Failures:  {cumulative_stats['total_failures']:3d}  ({overall_fail_rate:5.1f}%)")
                print(f"  Total:     {cumulative_stats['total_episodes']:3d}")
                print(f"{'='*70}\n")
            
            # Print reminder every 5 seconds if no input
            current_time = time.time()
            if current_time - last_print_time > 5:
                print(f"[WAITING] Episode {episode_count}/{n_episodes} - Press 's' or 'f' when ready...")
                last_print_time = current_time
            
            # Small sleep to avoid busy waiting
            time.sleep(0.1)
        
        # Calculate final success rate for this config
        total_episodes = len(results["episodes"])
        if total_episodes > 0:
            results["success_rate"] = (results["num_successes"] / total_episodes) * 100
        
        print(f"\n[RESULTS] Configuration '{config_name}' completed:")
        print(f"  Config success rate: {results['num_successes']}/{total_episodes} ({results['success_rate']:.1f}%)")
        
    except KeyboardInterrupt:
        print("\n[INFO] Evaluation interrupted by user")
        raise
    
    finally:
        # Stop keyboard listener and restore terminal
        if keyboard_listener:
            keyboard_listener.stop()
            keyboard_listener.stop_raw_mode()
        
        # Kill the subprocess
        if process and process.poll() is None:
            print(f"\n[INFO] Terminating Isaac Lab process...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print(f"[WARNING] Process did not terminate, killing it...")
                process.kill()
                process.wait()
            print(f"[INFO] Isaac Lab process terminated")
    
    return results


def save_results(all_results: List[Dict], output_path: Path, config_details: Dict):
    """Save evaluation results to JSON file"""
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "configurations": config_details,
        "results": all_results,
        "summary": {
            config["config_name"]: {
                "success_rate": config["success_rate"],
                "successes": config["num_successes"],
                "failures": config["num_failures"],
                "total_episodes": len(config["episodes"]),
            }
            for config in all_results
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n[INFO] Results saved to {output_path}")


def print_summary(all_results: List[Dict]):
    """Print a summary table of all results"""
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"{'Configuration':<20} {'Success Rate':<15} {'Successes':<12} {'Total':<10}")
    print(f"{'-'*80}")
    
    for result in all_results:
        config_name = result["config_name"]
        success_rate = result["success_rate"]
        num_successes = result["num_successes"]
        total = len(result["episodes"])
        
        print(f"{config_name:<20} {success_rate:>6.1f}%{'':<8} {num_successes:>3}/{total:<8} {total:<10}")
    
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate robot policy robustness across different joint configurations"
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Isaac Lab task name (e.g., Lerobot-So101-Teleop-Vials-To-Tray-Left)"
    )
    parser.add_argument(
        "--policy_path",
        type=str,
        required=True,
        help="Path to policy checkpoint (HuggingFace or local)"
    )
    parser.add_argument(
        "--n_episodes",
        type=int,
        default=5,
        help="Number of episodes to evaluate per configuration (default: 5)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./config_eval_results",
        help="Directory to save results (default: ./config_eval_results)"
    )
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=None,
        help="Specific configurations to test (default: all). Options: baseline, small_narrow, small_wide, medium_narrow, medium_wide, large_narrow, large_wide"
    )
    parser.add_argument(
        "--rename_map",
        type=str,
        default=None,
        help="JSON mapping for camera renaming (passed to lerobot_eval)"
    )
    
    args = parser.parse_args()
    
    # Setup paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find lerobot_interface.py
    # Go up from scripts/robustness_eval/ -> scripts/ -> lerobot_so101_teleop/ -> utils/
    interface_path = Path(__file__).parent.parent.parent / "utils" / "lerobot_interface.py"
    if not interface_path.exists():
        print(f"[ERROR] Could not find lerobot_interface.py at {interface_path}")
        sys.exit(1)
    
    backup_path = interface_path.parent / "lerobot_interface.py.backup"
    
    # Create backup
    shutil.copy(interface_path, backup_path)
    print(f"[INFO] Created backup at {backup_path}")
    
    # Generate configurations
    all_configs = generate_config_variations()
    
    # Filter configs if specified
    if args.configs:
        configs_to_test = {k: v for k, v in all_configs.items() if k in args.configs}
        if not configs_to_test:
            print(f"[ERROR] None of the specified configs found: {args.configs}")
            print(f"[INFO] Available configs: {list(all_configs.keys())}")
            sys.exit(1)
    else:
        configs_to_test = all_configs
    
    print(f"\n[INFO] Testing {len(configs_to_test)} configurations: {list(configs_to_test.keys())}")
    print(f"[INFO] Running {args.n_episodes} episodes per configuration")
    print(f"[INFO] Total episodes: {len(configs_to_test) * args.n_episodes}")
    
    # Prepare extra args for lerobot_eval
    extra_args = []
    if args.rename_map:
        extra_args.extend(["--rename_map", args.rename_map])
    
    # Cumulative statistics across all configurations
    cumulative_stats = {
        "total_episodes": 0,
        "total_successes": 0,
        "total_failures": 0,
    }
    
    all_results = []
    
    try:
        for idx, (config_name, mapping) in enumerate(configs_to_test.items(), 1):
            # Modify the interface
            modify_lerobot_interface(mapping, interface_path, backup_path)
            
            # Print current configuration
            print(f"\n[CONFIG {idx}/{len(configs_to_test)}] {config_name}:")
            for joint, ranges in mapping.items():
                orig_ranges = ORIGINAL_MAPPING[joint]
                min_diff = ranges["joint_min"] - orig_ranges["joint_min"]
                max_diff = ranges["joint_max"] - orig_ranges["joint_max"]
                print(f"  {joint:20s}: [{ranges['joint_min']:>4}, {ranges['joint_max']:>4}]  "
                      f"(Δmin: {min_diff:+3}, Δmax: {max_diff:+3})")
            
            # Run evaluation with feedback
            result = run_evaluation_with_feedback(
                task=args.task,
                policy_path=args.policy_path,
                n_episodes=args.n_episodes,
                config_name=config_name,
                cumulative_stats=cumulative_stats,
                extra_args=extra_args,
            )
            
            all_results.append(result)
            
            # Save intermediate results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            intermediate_path = output_dir / f"intermediate_results_{timestamp}.json"
            save_results(all_results, intermediate_path, configs_to_test)
            
            # Print status between configs
            if idx < len(configs_to_test):
                print(f"\n{'='*80}")
                print(f"LOADING NEXT CONFIGURATION ({idx + 1}/{len(configs_to_test)})")
                print(f"Overall progress: {cumulative_stats['total_successes']}/{cumulative_stats['total_episodes']} "
                      f"({cumulative_stats['total_successes']/cumulative_stats['total_episodes']*100:.1f}% success rate)")
                print(f"{'='*80}\n")
                time.sleep(2)  # Brief pause before next config
    
    except KeyboardInterrupt:
        print("\n[INFO] Evaluation interrupted by user")
    
    finally:
        # Always restore the backup
        restore_backup(interface_path, backup_path)
        backup_path.unlink()  # Remove backup file
        print(f"[INFO] Cleaned up backup file")
    
    # Save final results
    if all_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"config_robustness_results_{timestamp}.json"
        save_results(all_results, output_path, configs_to_test)
        
        # Print summary
        print_summary(all_results)
        
        # Print overall cumulative statistics
        print(f"\n{'='*80}")
        print("OVERALL STATISTICS (All Configurations)")
        print(f"{'='*80}")
        print(f"Total Episodes: {cumulative_stats['total_episodes']}")
        print(f"Total Successes: {cumulative_stats['total_successes']}")
        print(f"Total Failures: {cumulative_stats['total_failures']}")
        if cumulative_stats['total_episodes'] > 0:
            overall_rate = (cumulative_stats['total_successes'] / cumulative_stats['total_episodes']) * 100
            print(f"Overall Success Rate: {overall_rate:.1f}%")
        print(f"{'='*80}\n")
    else:
        print("[INFO] No results to save")


if __name__ == "__main__":
    main()
