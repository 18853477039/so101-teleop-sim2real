#!/usr/bin/env python
"""
Calibrate SO101 leader/follower pair with fixed IDs: orange_robot (follower), orange_teleop (leader).
Saves to default calibration dir. Uses lerobot-find-port to discover each arm's port, then runs lerobot-calibrate.
Run with the lerobot conda env active.
"""

import os
import re
import subprocess
import sys

try:
    import cv2
except ImportError:
    cv2 = None
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def ask_run_step(prompt: str, default_yes: bool = True) -> bool:
    """Ask to run a step. Returns True to run, False to skip. Default is Y (run) or N (skip) when default_yes is True/False."""
    suffix = " [Y/n]: " if default_yes else " [y/N]: "
    raw = input(prompt + suffix).strip().lower()
    if not raw:
        return default_yes
    return raw in ("y", "yes")


def _preview_camera_opencv(cap: "cv2.VideoCapture", index: int) -> None:
    """Show live preview in OpenCV window. Raises if highgui not available."""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(f"Camera index {index} — press 'q' for next", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def _preview_camera_matplotlib(cap: "cv2.VideoCapture", index: int) -> None:
    """Show live preview using matplotlib (works without OpenCV GUI/GTK)."""
    if plt is None:
        raise RuntimeError("matplotlib not available for camera preview")
    fig, ax = plt.subplots()
    fig.canvas.manager.set_window_title(f"Camera index {index} — press 'q' for next")
    stop = False

    def on_key(event):
        nonlocal stop
        if event.key == "q":
            stop = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    try:
        while not stop:
            ok, frame = cap.read()
            if not ok:
                break
            ax.clear()
            ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax.set_axis_off()
            ax.set_title(f"Camera index {index} — press 'q' for next")
            plt.draw()
            plt.pause(0.03)
    finally:
        plt.close(fig)


def check_camera_and_show_window() -> bool:
    """Detect cameras and show each feed so you can identify which index is which. Returns True if at least one camera was found."""
    if cv2 is None:
        print("OpenCV not installed; skipping camera check.", file=sys.stderr)
        return False
    use_matplotlib = False
    found_any = False
    for index in range(4):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        ok, _ = cap.read()
        if not ok:
            cap.release()
            continue
        found_any = True
        print(f"Showing camera index {index}. Identify which physical camera this is, then press 'q' for next.", flush=True)
        try:
            if use_matplotlib:
                _preview_camera_matplotlib(cap, index)
            else:
                try:
                    _preview_camera_opencv(cap, index)
                except cv2.error as e:
                    if "not implemented" in str(e).lower() or "cvShowImage" in str(e):
                        use_matplotlib = True
                        _preview_camera_matplotlib(cap, index)
                    else:
                        raise
        finally:
            cap.release()
    if not found_any:
        print("No camera detected.", file=sys.stderr)
        return False
    return True


def run_find_port() -> str:
    """Run lerobot-find-port interactively; return the detected port path from its output."""
    proc = subprocess.Popen(
        ["lerobot-find-port"],
        stdin=None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    port = None
    pattern = re.compile(r"The port of this MotorsBus is '([^']+)'")
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            print(line, end="")
            m = pattern.search(line)
            if m:
                port = m.group(1)
    proc.wait()
    if proc.returncode != 0:
        sys.exit(proc.returncode)
    if not port:
        raise RuntimeError("lerobot-find-port did not print a port. Run it manually to check.")
    return port


def run_calibrate(device_type: str, port: str, device_id: str, robot: bool) -> bool:
    """Run lerobot-calibrate with terminal attached. Returns True on success."""
    args = [
        "lerobot-calibrate",
        f"--{'robot' if robot else 'teleop'}.type={device_type}",
        f"--{'robot' if robot else 'teleop'}.port={port}",
        f"--{'robot' if robot else 'teleop'}.id={device_id}",
    ]
    result = subprocess.run(
        args,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    if result.returncode != 0:
        print(f"\nlerobot-calibrate exited with code {result.returncode}.", file=sys.stderr)
        return False
    return True


def run_calibrate_robot(port: str, robot_id: str) -> bool:
    return run_calibrate("so101_follower", port, robot_id, robot=True)


def run_calibrate_teleop(port: str, teleop_id: str) -> bool:
    return run_calibrate("so101_leader", port, teleop_id, robot=False)


def run_teleoperate(robot_port: str, teleop_port: str, robot_id: str, teleop_id: str) -> bool:
    """Run lerobot-teleoperate with the given ports and ids (so-r-*, so-t-*). No cameras. Returns True on success."""
    args = [
        "lerobot-teleoperate",
        "--robot.type=so101_follower",
        f"--robot.port={robot_port}",
        f"--robot.id={robot_id}",
        "--robot.cameras={}",
        "--teleop.type=so101_leader",
        f"--teleop.port={teleop_port}",
        f"--teleop.id={teleop_id}",
        "--display_data=false",
    ]
    result = subprocess.run(
        args,
        stdin=sys.stdin,
        stdout=sys.stdout,
        stderr=sys.stderr,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    if result.returncode != 0:
        print(f"\nlerobot-teleoperate exited with code {result.returncode}.", file=sys.stderr)
        return False
    return True


def main() -> None:
    robot_port: str | None = None
    teleop_port: str | None = None

    if ask_run_step("Run camera check?"):
        check_camera_and_show_window()

    robot_id = "orange_robot"
    teleop_id = "orange_teleop"

    print("--- Robot (follower) ---")
    if ask_run_step("Run find-port for robot?"):
        input("Press Enter to run lerobot-find-port for ROBOT")
        robot_port = run_find_port()
        print(f"Using robot port: {robot_port}")
    else:
        port_in = input("Enter robot port (or leave blank to skip robot steps): ").strip()
        robot_port = port_in or None

    if robot_port and ask_run_step("Run robot calibration?"):
        print("Launching lerobot-calibrate (may pause briefly while connecting)...", flush=True)
        if not run_calibrate_robot(robot_port, robot_id):
            sys.exit(1)
        print("Robot calibration done.")
    elif robot_port:
        print("Skipped robot calibration.")

    print("\n--- Teleop (leader) ---")
    if ask_run_step("Run find-port for teleop?"):
        print("Connect only the TELEOP (leader) arm. Disconnect other arms.")
        input("Press Enter to run lerobot-find-port for TELEOP...")
        teleop_port = run_find_port()
        print(f"Using teleop port: {teleop_port}")
    else:
        port_in = input("Enter teleop port (or leave blank to skip teleop steps): ").strip()
        teleop_port = port_in or None

    if teleop_port and ask_run_step("Run teleop calibration?"):
        print("Launching lerobot-calibrate (may pause briefly while connecting)...", flush=True)
        if not run_calibrate_teleop(teleop_port, teleop_id):
            sys.exit(1)
        print("Teleop calibration done.")
    elif teleop_port:
        print("Skipped teleop calibration.")

    print("\nCalibrations saved to default disk location (e.g. ~/.cache/huggingface/lerobot/calibration/...).")
    print(f"  Robot:  id={robot_id}")
    print(f"  Teleop: id={teleop_id}")

    if robot_port and teleop_port and ask_run_step("Run teleoperation with this pair?", default_yes=False):
        print("Launching lerobot-teleoperate (connect both arms if not already)...", flush=True)
        run_teleoperate(robot_port, teleop_port, robot_id, teleop_id)


if __name__ == "__main__":
    main()
