"""Persistent result recording for SO-101 evaluation runs.

Results are written incrementally so a run that is interrupted still leaves
usable data behind::

    <results_dir>/<run_name>/
        run.json      # metadata, per-episode records and final summary
        episodes.csv  # one row per episode, spreadsheet-friendly
        summary.txt   # human-readable summary

The recorder intentionally depends only on the Python standard library so it
can be imported from Isaac Lab, LeRobot, or a plain Python process.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

SUCCESS_CRITERIA = (
    "vial_placed_on_rack_termination: vial vertical (|up_z| > 0.7), inside "
    "rack-local x/y 0-0.12 and z < 0.1, jaw-vial contact > 2 N within the last "
    "20 steps, the vial was lifted above min_lift_height (0.10 m) while in "
    "contact at least once, not currently grasped, and confirmed for 25 "
    "consecutive steps. Eval configs disable reset rack pre-placement "
    "(rack_placement_prob=0.0), so push-only placements are not counted."
)

CSV_FIELDS = [
    "rollout",
    "episode",
    "status",
    "success",
    "counted",
    "terminated",
    "truncated",
    "env_steps",
    "policy_steps",
    "duration_s",
    "sim_time_s",
    "started_at",
    "ended_at",
    "vial_grasped_last",
    "vial_placed_last",
    "placed_vials",
    "note",
]

_PACKAGES = [
    "torch",
    "numpy",
    "lerobot",
    "isaaclab",
    "isaacsim",
    "rerun-sdk",
    "gr00t",
    "flash-attn",
]


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-")
    return cleaned or "eval_run"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def _git_value(cwd: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _git_info(cwd: Path) -> dict[str, Any]:
    dirty_output = _git_value(cwd, "status", "--porcelain")
    return {
        "commit": _git_value(cwd, "rev-parse", "HEAD"),
        "branch": _git_value(cwd, "rev-parse", "--abbrev-ref", "HEAD"),
        "remote": _git_value(cwd, "remote", "get-url", "origin"),
        "dirty": None if dirty_output is None else bool(dirty_output),
    }


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_info() -> list[dict[str, str]] | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None

    gpus: list[dict[str, str]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "memory_total": parts[1], "driver": parts[2]})
    return gpus or None


class EvalResultsRecorder:
    """Record evaluation metadata, episodes and a summary to disk.

    Writes are incremental: every call to :meth:`record_episode` rewrites
    ``run.json``, ``episodes.csv`` and ``summary.txt`` atomically. This keeps
    partial results usable if the simulation is interrupted or crashes.
    """

    def __init__(
        self,
        *,
        results_dir: str = "eval_results",
        run_name: str | None = None,
        enabled: bool = True,
        task: str | None = None,
        seed: int | None = None,
        num_episodes_requested: int | None = None,
        policy_host: str | None = None,
        policy_port: int | None = None,
        action_horizon: int | None = None,
        lang_instruction: str | None = None,
        rename_map: dict[str, str] | None = None,
        warmup_steps: int = 10,
        model_id: str | None = None,
        notes: str | None = None,
        eval_config: dict[str, Any] | None = None,
    ) -> None:
        self.enabled = enabled
        self.episodes: list[dict[str, Any]] = []
        self.started_at = utc_now_iso()
        self.finished_at: str | None = None
        self.status = "running"
        self._finished = False
        self.num_episodes_requested = num_episodes_requested

        self.run_dir: Path | None = None
        self.run_json_path: Path | None = None
        self.episodes_csv_path: Path | None = None
        self.summary_txt_path: Path | None = None
        self.payload: dict[str, Any] | None = None

        if not self.enabled:
            return

        resolved_name = run_name or self._default_run_name(task)
        self.run_dir = self._create_run_dir(results_dir, resolved_name)
        self.run_json_path = self.run_dir / "run.json"
        self.episodes_csv_path = self.run_dir / "episodes.csv"
        self.summary_txt_path = self.run_dir / "summary.txt"

        cwd = Path.cwd()
        eval_metadata: dict[str, Any] = {
            "task": task,
            "seed": seed,
            "num_episodes_requested": num_episodes_requested,
            "policy_host": policy_host,
            "policy_port": policy_port,
            "action_horizon": action_horizon,
            "lang_instruction": lang_instruction,
            "rename_map": rename_map,
            "warmup_steps": warmup_steps,
        }
        if eval_config:
            eval_metadata.update(eval_config)

        self.payload = {
            "schema_version": SCHEMA_VERSION,
            "run": {
                "run_id": self.run_dir.name,
                "run_dir": str(self.run_dir),
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "status": self.status,
                "command": shlex.join(sys.argv),
                "cwd": str(cwd),
                "hostname": platform.node(),
                "platform": platform.platform(),
                "python": sys.version,
                "git": _git_info(cwd),
                "packages": _package_versions(),
                "gpu": _gpu_info(),
                "eval": eval_metadata,
                "model_id": model_id,
                "notes": notes,
                "success_criteria": SUCCESS_CRITERIA,
            },
            "episodes": self.episodes,
            "summary": {},
        }
        self._write()

    @staticmethod
    def _default_run_name(task: str | None) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{_sanitize_name(task or 'eval')}_{timestamp}"

    @staticmethod
    def _create_run_dir(results_dir: str, run_name: str) -> Path:
        base_dir = Path(results_dir).expanduser()
        if not base_dir.is_absolute():
            base_dir = Path.cwd() / base_dir
        base_dir.mkdir(parents=True, exist_ok=True)

        candidate = base_dir / _sanitize_name(run_name)
        suffix = 2
        while candidate.exists():
            candidate = base_dir / f"{_sanitize_name(run_name)}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True)
        return candidate

    def record_episode(self, record: dict[str, Any]) -> None:
        """Append one episode record and flush all result files."""
        if not self.enabled:
            return

        episode = dict(record)
        episode.setdefault("episode", None)
        episode.setdefault("status", "unknown")
        episode.setdefault("success", False)
        episode.setdefault("counted", True)
        episode.setdefault("terminated", False)
        episode.setdefault("truncated", False)
        episode.setdefault("env_steps", 0)
        episode.setdefault("policy_steps", 0)
        episode.setdefault("duration_s", 0.0)
        episode.setdefault("sim_time_s", None)
        episode.setdefault("started_at", utc_now_iso())
        episode.setdefault("ended_at", utc_now_iso())
        episode.setdefault("subtask", {})
        episode.setdefault("placed_vials", [])
        episode.setdefault("note", None)
        episode["rollout"] = len(self.episodes) + 1

        self.episodes.append(episode)
        self._write()

    def finish(self, status: str = "completed") -> None:
        """Finalize the summary. Safe to call more than once."""
        if not self.enabled or self._finished:
            return
        self._finished = True
        self.status = status
        self.finished_at = utc_now_iso()
        self._write()

    def _summary(self) -> dict[str, Any]:
        counted = [episode for episode in self.episodes if episode.get("counted", True)]
        completed = len(counted)
        successes = sum(1 for episode in counted if episode.get("success"))
        durations = [
            float(episode["duration_s"])
            for episode in counted
            if episode.get("duration_s") is not None
        ]
        env_steps = [
            int(episode["env_steps"])
            for episode in counted
            if episode.get("env_steps") is not None
        ]
        success_rate = successes / completed if completed else 0.0

        return {
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "episodes_requested": self.num_episodes_requested,
            "episodes_completed": completed,
            "episodes_recorded": len(self.episodes),
            "manual_resets": sum(
                1 for episode in self.episodes if episode.get("status") == "manual_reset"
            ),
            "successes": successes,
            "success_rate": success_rate,
            "success_rate_pct": success_rate * 100.0,
            "total_duration_s": sum(durations),
            "mean_duration_s": (sum(durations) / len(durations)) if durations else 0.0,
            "total_env_steps": sum(env_steps),
            "mean_env_steps": (sum(env_steps) / len(env_steps)) if env_steps else 0.0,
        }

    def _csv_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for episode in self.episodes:
            subtask = episode.get("subtask") or {}
            rows.append(
                {
                    "rollout": episode.get("rollout"),
                    "episode": episode.get("episode"),
                    "status": episode.get("status"),
                    "success": int(bool(episode.get("success"))),
                    "counted": int(bool(episode.get("counted", True))),
                    "terminated": int(bool(episode.get("terminated"))),
                    "truncated": int(bool(episode.get("truncated"))),
                    "env_steps": episode.get("env_steps"),
                    "policy_steps": episode.get("policy_steps"),
                    "duration_s": episode.get("duration_s"),
                    "sim_time_s": episode.get("sim_time_s"),
                    "started_at": episode.get("started_at"),
                    "ended_at": episode.get("ended_at"),
                    "vial_grasped_last": subtask.get("vial_grasped"),
                    "vial_placed_last": subtask.get("vial_placed"),
                    "placed_vials": ";".join(
                        str(name) for name in (episode.get("placed_vials") or [])
                    ),
                    "note": episode.get("note"),
                }
            )
        return rows

    def _summary_text(self) -> str:
        assert self.payload is not None
        run = self.payload["run"]
        summary = self._summary()
        success_rate = summary["success_rate_pct"]
        lines = [
            "SO-101 evaluation run",
            "=====================",
            f"Run ID:              {run['run_id']}",
            f"Task:                {run['eval'].get('task')}",
            f"Model:               {run.get('model_id')}",
            f"Policy server:       {run['eval'].get('policy_host')}:{run['eval'].get('policy_port')}",
            f"Started (UTC):       {summary['started_at']}",
            f"Finished (UTC):      {summary['finished_at']}",
            f"Status:              {summary['status']}",
            "",
            f"Episodes requested:  {summary['episodes_requested']}",
            f"Episodes completed:  {summary['episodes_completed']}",
            f"Episodes recorded:   {summary['episodes_recorded']}",
            f"Manual resets:       {summary['manual_resets']}",
            f"Successes:           {summary['successes']}",
            f"Success rate:        {summary['successes']}/{summary['episodes_completed']} "
            f"({success_rate:.1f}%)",
            f"Total duration:      {summary['total_duration_s']:.2f} s",
            f"Mean duration:       {summary['mean_duration_s']:.2f} s/episode",
            f"Total env steps:     {summary['total_env_steps']}",
            f"Mean env steps:      {summary['mean_env_steps']:.1f}/episode",
            "",
            "Files:               run.json, episodes.csv",
        ]
        if run.get("notes"):
            lines.extend(["", f"Notes: {run['notes']}"])
        lines.extend(["", "Success criteria:", run["success_criteria"]])
        return "\n".join(lines) + "\n"

    def _write(self) -> None:
        if not self.enabled:
            return
        assert self.payload is not None

        self.payload["run"]["finished_at"] = self.finished_at
        self.payload["run"]["status"] = self.status
        self.payload["summary"] = self._summary()

        assert self.run_json_path is not None
        assert self.episodes_csv_path is not None
        assert self.summary_txt_path is not None

        _atomic_write_text(
            self.run_json_path,
            json.dumps(self.payload, indent=2, ensure_ascii=False, default=str) + "\n",
        )
        _atomic_write_csv(self.episodes_csv_path, self._csv_rows())
        _atomic_write_text(self.summary_txt_path, self._summary_text())
