import csv
import json
from pathlib import Path
import numpy as np

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
CONFIG_PATH = Path(
    "../src/vla_arm_nodes/config/robot_config.json"
)  # <--- Điền đường dẫn tới robot_config.json
RAW_DATASET_DIR_OVERRIDE = Path(
    "../dataset_raw"  # Để None nếu muốn dùng dataset_raw_dir trong json
)
EPS = 0.5
# ======================================================


def load_config(cfg_path: Path) -> dict:
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file config: {cfg_path}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def parse_robot_params(cfg: dict) -> dict:
    arm = cfg.get("arm", {})
    ctrl = cfg.get("control", {})

    num_joints = int(arm.get("num_joints", 4))
    joint_names = list(arm.get("joint_names", [f"j{i}" for i in range(num_joints)]))
    joint_min = [float(x) for x in arm.get("joint_min", [0.0] * num_joints)]
    joint_max = [float(x) for x in arm.get("joint_max", [180.0] * num_joints)]
    fps = int(arm.get("fps", 25))

    # Tự tìm index khớp gripper theo tên, fallback về khớp cuối
    gripper_idx = (
        joint_names.index("gripper") if "gripper" in joint_names else num_joints - 1
    )

    # Suy ra bước nhảy teleop từ key_map (nếu có)
    key_map = arm.get("key_map", {})
    steps = [
        abs(float(v[1]))
        for v in key_map.values()
        if isinstance(v, (list, tuple)) and len(v) == 2
    ]
    teleop_step_deg = float(np.median(steps)) if steps else 5.0

    # Ngưỡng góc gripper được xem là "đang đóng/kẹp": joint_min + 1 bước phím
    # Với config hiện tại: joint_min[3]=5 + step=5 -> 10.0 deg
    gripper_closed_max_deg = joint_min[gripper_idx] + teleop_step_deg

    # Giới hạn góc tối đa mỗi frame (tick)
    raw_max_step = arm.get("max_step_per_tick", [10.0] * num_joints)
    if isinstance(raw_max_step, (int, float)):
        max_step_per_tick = np.full(num_joints, float(raw_max_step), dtype=np.float32)
    else:
        max_step_per_tick = np.asarray(raw_max_step, dtype=np.float32)

    raw_dir = RAW_DATASET_DIR_OVERRIDE or Path(
        ctrl.get("dataset_raw_dir", "dataset_raw")
    )
    cfg_chunk = ctrl.get("chunk_size")
    cfg_exec_steps = ctrl.get("exec_chunk_steps", ctrl.get("n_action_steps"))

    return {
        "raw_dir": raw_dir,
        "num_joints": num_joints,
        "joint_names": joint_names,
        "joint_min": joint_min,
        "joint_max": joint_max,
        "fps": fps,
        "gripper_idx": gripper_idx,
        "gripper_closed_max_deg": gripper_closed_max_deg,
        "teleop_step_deg": teleop_step_deg,
        "max_step_per_tick": max_step_per_tick,
        "cfg_chunk": cfg_chunk,
        "cfg_exec_steps": cfg_exec_steps,
    }


def compute_recommendations(
    p_all: np.ndarray,
    p_grip: np.ndarray | None,
    fps: int,
) -> dict:
    """Tính bộ thông số đảm bảo bất đẳng thức: chunk_size > exec_chunk_steps > max_idle_run."""
    all_p50, all_p75, all_p90, all_p95, all_p99, _ = p_all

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
        "p90": int(round(all_p90)),
        "p95": int(round(all_p95)),
        "p99": int(round(all_p99)),
        "idle_sec": rec_idle / max(fps, 1),
        "exec_sec": rec_exec / max(fps, 1),
        "chunk_sec": rec_chunk / max(fps, 1),
        "ratio": rec_exec / max(rec_chunk, 1),
    }


def analyze_idle_runs(params: dict, eps: float = 0.5):
    raw_root: Path = params["raw_dir"]
    num_joints: int = params["num_joints"]
    gripper_idx: int = params["gripper_idx"]
    gripper_closed_max_deg: float = params["gripper_closed_max_deg"]
    max_step_per_tick: np.ndarray = params["max_step_per_tick"]
    fps: int = params["fps"]

    if not raw_root.exists():
        print(f"[!] Lỗi: Đường dẫn không tồn tại -> {raw_root}")
        return

    print("=== THAM SỐ ĐỌC TỪ CONFIG ===")
    print(
        f"raw_dir={raw_root} | num_joints={num_joints} | fps={fps} | "
        f"gripper='{params['joint_names'][gripper_idx]}' (idx={gripper_idx}, "
        f"closed <= {gripper_closed_max_deg:.1f}°)"
    )
    print(
        f"teleop_step={params['teleop_step_deg']:.1f}° | "
        f"max_step_per_tick={max_step_per_tick.tolist()}"
    )
    print(
        f"Config control hiện tại: chunk_size={params['cfg_chunk']}, "
        f"exec_chunk_steps={params['cfg_exec_steps']}\n"
    )

    runs = []
    gripper_hold_runs = []
    ep_lengths = []
    moving_deltas = []
    over_cap_frames = 0

    for meta_csv in sorted(raw_root.rglob("meta.csv")):
        states, actions = [], []
        with meta_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                states.append([float(row[f"state_{j}"]) for j in range(num_joints)])
                actions.append([float(row[f"action_{j}"]) for j in range(num_joints)])

        if len(states) < 2:
            continue

        s = np.asarray(states, dtype=np.float32)
        a = np.asarray(actions, dtype=np.float32)
        ep_lengths.append(len(s))

        ds_vec = np.abs(np.diff(s, axis=0))
        da_vec = np.abs(np.diff(a, axis=0))
        ds = np.max(ds_vec, axis=1)
        da = np.max(da_vec, axis=1)

        # Kiểm tra bước nhảy theo giới hạn max_step_per_tick của từng khớp
        over_cap_frames += int(
            np.sum(np.any(da_vec > max_step_per_tick + 1e-6, axis=1))
        )
        active_da = da[da >= eps]
        if active_da.size > 0:
            moving_deltas.extend(active_da.tolist())

        # Idle chung (cả state & action gần như không đổi)
        idle = (ds < eps) & (da < eps)
        run = 0
        for flag in idle:
            if flag:
                run += 1
            elif run > 0:
                runs.append(run)
                run = 0
        if run > 0:
            runs.append(run)

        # Riêng đoạn đang giữ gripper (đóng + đứng yên)
        g_hold = (
            idle
            & (s[1:, gripper_idx] <= gripper_closed_max_deg)
            & (a[1:, gripper_idx] <= gripper_closed_max_deg)
        )
        grun = 0
        for flag in g_hold:
            if flag:
                grun += 1
            elif grun > 0:
                gripper_hold_runs.append(grun)
                grun = 0
        if grun > 0:
            gripper_hold_runs.append(grun)

    def summary(arr, name):
        if not arr:
            print(f"{name}: empty")
            return None
        x = np.asarray(arr)
        p = np.percentile(x, [50, 75, 90, 95, 99, 100])
        print(
            f"{name}: count={len(x)} | p50={p[0]:.1f}, p75={p[1]:.1f}, "
            f"p90={p[2]:.1f}, p95={p[3]:.1f}, p99={p[4]:.1f}, max={p[5]:.0f} frames"
        )
        return p

    if not ep_lengths:
        print(f"[!] Không tìm thấy file meta.csv hợp lệ nào trong: {raw_root}")
        return

    print(
        f"Episodes={len(ep_lengths)} | ep_len min/p50/max="
        f"{min(ep_lengths)}/{np.median(ep_lengths):.0f}/{max(ep_lengths)}"
    )
    p_all = summary(runs, "ALL_IDLE_RUNS")
    p_grip = summary(gripper_hold_runs, "GRIPPER_HOLD_IDLE_RUNS")

    if moving_deltas:
        md = np.asarray(moving_deltas)
        mdp = np.percentile(md, [50, 95, 99, 100])
        print(
            f"MOVING_DELTA_ACTION: p50={mdp[0]:.1f}°, p95={mdp[1]:.1f}°, "
            f"p99={mdp[2]:.1f}°, max={mdp[3]:.1f}° | vượt max_step_per_tick: {over_cap_frames} frames"
        )

    if p_all is None:
        return

    rec = compute_recommendations(p_all, p_grip, fps=fps)
    assert rec["chunk_size"] > rec["exec_chunk_steps"] > rec["max_idle_run"]

    print("\n--- KHUYẾN NGHỊ (BÁM P75 / ÉP BẤT ĐẲNG THỨC) ---")
    print(
        f"max_idle_run khuyến nghị     : {rec['max_idle_run']} frames "
        f"(~{rec['idle_sec']:.2f}s @ {fps}fps)"
    )
    print(
        f"exec_chunk_steps khuyến nghị : {rec['exec_chunk_steps']} frames "
        f"(~{rec['exec_sec']:.2f}s | chiếm {rec['ratio'] * 100:.0f}% chunk_size)"
    )
    print(
        f"chunk_size khuyến nghị       : {rec['chunk_size']} frames "
        f"(~{rec['chunk_sec']:.2f}s | bao phủ p95={rec['p95']}..p99={rec['p99']})"
    )
    print(
        f"Kiểm tra bất đẳng thức       : "
        f"chunk_size ({rec['chunk_size']}) > exec_chunk_steps ({rec['exec_chunk_steps']}) > "
        f"max_idle_run ({rec['max_idle_run']}) [OK]"
    )


if __name__ == "__main__":
    cfg_data = load_config(CONFIG_PATH)
    robot_params = parse_robot_params(cfg_data)
    analyze_idle_runs(robot_params, eps=EPS)
