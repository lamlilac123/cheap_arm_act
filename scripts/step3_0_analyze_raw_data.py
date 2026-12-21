# File: scripts/step3_0_analyze_raw_data.py
"""Đo phân bố "đoạn đứng yên" trong dataset_raw/ và in ra 3 giá trị horizon cho ACT.

Chỉ đọc (read-only): `robot_config.json` + mọi `dataset_raw/**/meta.csv`, rồi in
`chunk_size` / `exec_chunk_steps` / `max_idle_run` nên dùng cho `make convert-trim`.
Script không sửa file nào và không bắt buộc phải làm theo khuyến nghị.

Usage:
    make recommend
    python3 scripts/step3_0_analyze_raw_data.py [--config PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_CONFIG_REL = Path("src/vla_arm_nodes/config/robot_config.json")
_RAW_DIR_REL = Path("dataset_raw")
_EPS_DEG = 0.5


def _resolve_config_path(cli_value: str | None) -> Path:
    """Xác định robot_config.json: --config -> VLA_ARM_CONFIG_PATH -> đường dẫn trong kho."""
    if cli_value:
        return Path(cli_value).expanduser()
    try:  # chỉ dùng package resolver khi PYTHONPATH có src
        from vla_arm_nodes.config_schema import (  # noqa: PLC0415
            resolve_default_config_path,
        )

        return resolve_default_config_path()
    except Exception:  # pydantic chưa cài -> fallback đường dẫn tương đối
        return _CONFIG_REL


def load_config(cfg_path: Path) -> dict[str, Any]:
    """Đọc robot_config.json thành dict (không cần validate schema ở bước này)."""
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy config: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config không phải JSON object: {cfg_path}")
    return data


def parse_robot_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lấy các tham số ảnh hưởng tới khuyến nghị (chỉ đọc)."""
    arm = cfg.get("arm", {})
    ctrl = cfg.get("control", {})

    num_joints = int(arm.get("num_joints", 4))
    joint_names = list(arm.get("joint_names", [f"j{i}" for i in range(num_joints)]))
    joint_min = [float(x) for x in arm.get("joint_min", [0.0] * num_joints)]
    fps = int(arm.get("fps", 25))

    # Khớp gripper: ưu tiên theo tên, fallback khớp cuối
    gripper_idx = (
        joint_names.index("gripper") if "gripper" in joint_names else num_joints - 1
    )

    # Bước nhảy teleop suy ra từ key_map (ví dụ 5°)
    key_map = arm.get("key_map", {})
    steps = [
        abs(float(v[1]))
        for v in key_map.values()
        if isinstance(v, (list, tuple)) and len(v) == 2
    ]
    teleop_step_deg = float(np.median(steps)) if steps else 5.0

    # Gripper coi là "đang kẹp" khi góc <= joint_min + 1 bước phím
    gripper_closed_max_deg = joint_min[gripper_idx] + teleop_step_deg

    raw_max_step = arm.get("max_step_per_tick", [10.0] * num_joints)
    max_step_per_tick = np.asarray(raw_max_step, dtype=np.float32) * np.ones(
        num_joints, dtype=np.float32
    )

    return {
        "raw_dir": Path(ctrl.get("dataset_raw_dir", str(_RAW_DIR_REL))).expanduser(),
        "num_joints": num_joints,
        "fps": fps,
        "gripper_idx": gripper_idx,
        "gripper_closed_max_deg": gripper_closed_max_deg,
        "max_step_per_tick": max_step_per_tick,
        "cfg": {
            "chunk_size": ctrl.get("chunk_size"),
            "exec_chunk_steps": ctrl.get(
                "exec_chunk_steps", ctrl.get("n_action_steps")
            ),
            "max_idle_run": ctrl.get("max_idle_run"),
        },
    }


def compute_recommendations(
    p_all: np.ndarray,
    p_grip: np.ndarray | None,
    fps: int,
) -> dict[str, float]:
    """Bảo đảm bất đẳng thức: chunk_size > exec_chunk_steps > max_idle_run."""
    all_p75, all_p99 = p_all[1], p_all[4]

    base_idle = all_p75
    if p_grip is not None:
        base_idle = 0.5 * all_p75 + 0.5 * p_grip[1]

    rec_idle = int(np.clip(round(base_idle), 3, 6))
    rec_chunk = int(np.clip(round(all_p99), max(12, rec_idle + 6), 24))

    target_exec = int(round(rec_chunk * 0.6))
    min_exec = rec_idle + 2
    max_exec = rec_chunk - 2
    rec_exec = int(np.clip(target_exec, min_exec, max(min_exec, max_exec)))

    return {
        "max_idle_run": rec_idle,
        "exec_chunk_steps": rec_exec,
        "chunk_size": rec_chunk,
        "idle_sec": rec_idle / max(fps, 1),
        "exec_sec": rec_exec / max(fps, 1),
        "chunk_sec": rec_chunk / max(fps, 1),
    }


def _collect_idle_stats(
    params: dict[str, Any], eps: float = _EPS_DEG
) -> tuple[list[int], list[int], list[int]]:
    """Quét mọi meta.csv, trả về (độ dài episode, các idle run, các lần giữ gripper)."""
    raw_root: Path = params["raw_dir"]
    num_joints: int = params["num_joints"]
    gripper_idx: int = params["gripper_idx"]
    gripper_closed_max_deg: float = params["gripper_closed_max_deg"]

    ep_lengths: list[int] = []
    runs: list[int] = []
    gripper_hold_runs: list[int] = []

    for meta_csv in sorted(raw_root.rglob("meta.csv")):
        states: list[list[float]] = []
        actions: list[list[float]] = []
        with meta_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                states.append([float(row[f"state_{j}"]) for j in range(num_joints)])
                actions.append([float(row[f"action_{j}"]) for j in range(num_joints)])

        if len(states) < 2:
            continue

        state_arr = np.asarray(states, dtype=np.float32)
        action_arr = np.asarray(actions, dtype=np.float32)
        ep_lengths.append(len(state_arr))

        max_ds = np.max(np.abs(np.diff(state_arr, axis=0)), axis=1)
        max_da = np.max(np.abs(np.diff(action_arr, axis=0)), axis=1)

        # Idle: cả state và action gần như không đổi
        idle = (max_ds < eps) & (max_da < eps)
        run = 0
        for flag in idle:
            if flag:
                run += 1
            elif run > 0:
                runs.append(run)
                run = 0
        if run > 0:
            runs.append(run)

        # Riêng đoạn đang giữ gripper (kẹp vật và đứng yên)
        gripper_hold = (
            idle
            & (state_arr[1:, gripper_idx] <= gripper_closed_max_deg)
            & (action_arr[1:, gripper_idx] <= gripper_closed_max_deg)
        )
        gripper_run = 0
        for flag in gripper_hold:
            if flag:
                gripper_run += 1
            elif gripper_run > 0:
                gripper_hold_runs.append(gripper_run)
                gripper_run = 0
        if gripper_run > 0:
            gripper_hold_runs.append(gripper_run)

    return ep_lengths, runs, gripper_hold_runs


def analyze(params: dict[str, Any], eps: float = _EPS_DEG) -> int:
    """In ra 3 giá trị khuyến nghị; trả về mã thoát 0 (hoặc 1 khi thiếu dữ liệu)."""
    raw_root: Path = params["raw_dir"]
    fps: int = params["fps"]

    if not raw_root.is_dir():
        print(
            f"[recommend] Không thấy thư mục {raw_root} -> thu dữ liệu trước: make collect"
        )
        return 1

    ep_lengths, runs, gripper_hold_runs = _collect_idle_stats(params, eps=eps)
    if not ep_lengths or not runs:
        print(
            f"[recommend] Không có dữ liệu hợp lệ trong {raw_root} -> chạy: make collect"
        )
        return 1

    p_all = np.percentile(np.asarray(runs, dtype=np.float64), [50, 75, 90, 95, 99, 100])
    p_grip = (
        np.percentile(
            np.asarray(gripper_hold_runs, dtype=np.float64), [50, 75, 90, 95, 99, 100]
        )
        if gripper_hold_runs
        else None
    )
    rec = compute_recommendations(p_all, p_grip, fps=fps)

    chunk = int(rec["chunk_size"])
    exec_steps = int(rec["exec_chunk_steps"])
    idle = int(rec["max_idle_run"])
    assert chunk > exec_steps > idle, "Vi phạm ràng buộc chunk > exec > idle"

    print(
        f"\n[recommend] {raw_root} | {len(ep_lengths)} episode | "
        f"{sum(ep_lengths)} frame | {fps} fps\n"
    )
    print('Khuyến nghị cho mục "control" của robot_config.json:\n')
    for key, new_val, sec in (
        ("chunk_size", chunk, rec["chunk_sec"]),
        ("exec_chunk_steps", exec_steps, rec["exec_sec"]),
        ("max_idle_run", idle, rec["idle_sec"]),
    ):
        current = params["cfg"][key]
        now = "chưa đặt" if current is None else f"giá trị hiện tại: {current}"
        print(f'  "{key}": {new_val},'.ljust(30) + f"# {sec:.2f} s | {now}")
    print()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Chỉ có --config; các tham số khác đọc từ robot_config.json."""
    parser = argparse.ArgumentParser(
        description="Gợi ý chunk_size / exec_chunk_steps / max_idle_run từ dataset_raw/."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Đường dẫn robot_config.json (mặc định: VLA_ARM_CONFIG_PATH hoặc config trong kho)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Đọc config, phân tích dataset_raw/ và in khuyến nghị."""
    args = parse_args(argv)
    cfg_path = _resolve_config_path(args.config)
    try:
        cfg = load_config(cfg_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[recommend] {exc}")
        return 1
    return analyze(parse_robot_params(cfg), eps=_EPS_DEG)


if __name__ == "__main__":
    sys.exit(main())
