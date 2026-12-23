# cheap_arm_act — agent facts

Cập nhật: 2026-12-23. Mọi con số dưới đây đọc từ code; nếu code khác file này thì code đúng — sửa file này.

## Commands (qua Makefile, chạy trong container `vla_arm`)

| Việc | Lệnh |
| :--- | :--- |
| Build + lint + typecheck + test offline | `make dev-check` |
| Lint / format / typecheck / test | `make lint` · `make format` · `make typecheck` · `make test` |
| Compose syntax | `make compose-check` |
| Bring-up phần cứng (Gate 2) | `make test-hw` (cần `/dev/ttyUSB0` + camera) |
| Calib | `make calib` |
| Thu thập teleop | `make collect` |
| Gợi ý chunk/vùng idle | `make recommend` |
| Convert + trim + audit (Gate 2b) | `make convert-trim` · `make verify-data` |
| Overfit-N (Gate 2c, target `ValMAE_near < 1.5°`) | `make overfit` |
| Train full + export ONNX | `make train` |
| Gate 3 (metadata + parity + p95 CPU ≤ 100 ms) | `make test-policy` |
| Gate 5 (end-to-end, ≥ 8/10) | `make deploy-check` |

Không có `python3` trên host với đủ deps: dùng `make ...` hoặc
`docker compose exec -T vla_arm /usr/local/bin/ros_entrypoint.sh <cmd>`.

## Layout

```
src/vla_arm_nodes/vla_arm_nodes/   config_schema.py protocol.py arm_controller.py policy_runner.py
                                   ports.py adapters.py mcu_writer_node.py data_collector_node.py
                                   vla_inference_node.py
src/vla_arm_nodes/{config,launch,models,test}/   robot_config.json, collect/deploy.launch.py, test_tier1..4
scripts/step1_test_hardware.py step2_calib_hardware.py step3_0_analyze_raw_data.py
        step3_convert_lerobot.py step4_train_act.py step5_test_policy.py
firmware/{main.cpp, platformio.ini, src/CMakeLists.txt, COLCON_IGNORE}
```

## Contracts

- **Wire:** `[0xAA, s0..s3, crc8]` 6 byte, CRC-8 poly `0x07` init `0x00` trên `[0xAA, s0..s3]`,
  sliding resync `0xAA`. Golden: `[90,90,90,0]→AA 5A 5A 5A 00 63`, `[0,0,0,0]→AA 00 00 00 00 2E`,
  `[180,180,180,180]→AA B4 B4 B4 B4 B1`. Cửa sổ false-accept ~1/256 được pin ở tier 2.
- **ROS 2 humble**, service `vla_arm`, entrypoint `/usr/local/bin/ros_entrypoint.sh`.
  Topic lệnh: `Int32MultiArray` / `servo_angles`. Env: `VLA_ARM_CONFIG_PATH`, `VLA_ARM_CONFIG`,
  `VLA_ARM_SERIAL_PORT`, `VLA_ARM_CAMERA_SOURCE`, `VLA_ARM_DEVICE`.
- **ONNX:** input `observation.images.main` `(B,n_obs,3,H,W)` + `observation.state` `(B,n_obs,J)`,
  output `action` `(B,chunk_size,J)`; opset 17, không sidecar. **16 `metadata_props`** = 13 key trong
  `policy_runner.REQUIRED_METADATA_KEYS` + `train_mode`, `overfit_episodes`, `stats_source`.
  Loader fail nếu thiếu key.
- **Dataset:** writer tự viết theo layout LeRobot **v2.1** (`codebase_version: "v2.1"`,
  `data/chunk-XXX/episode_XXXXXX.parquet`, `videos/chunk-XXX/<key>/episode_XXXXXX.mp4`,
  `meta/{info,splits,stats,manifest,processed_takes}.json`). **Không** dùng `lerobot` package
  (library hiện hành ghi `v3.0` với layout khác — đừng trộn hai format).
- `meta/stats.json`: `stats_mode: shared_state_action`, `computed_on: train_only`.

## Numbers (từ `config/robot_config.json` + code)

- 4 joint `base/shoulder/elbow/gripper`; `home_pose [70,40,120,5]`, `joint_min [0,40,115,5]`,
  `joint_max [140,100,165,20]`, `max_step_per_tick` 10 mỗi khớp, `servo_speed_deg_per_s 600`,
  `velocity_safety_factor 0.41666`; PWM 500–2500 µs @ 50 Hz; FPS 25.
- Serial `/dev/ttyUSB0` 115200, heartbeat 150 ms, reconnect 0.1→1.0 s, `mcu_watchdog_timeout_ms 500`.
- Camera 352×288 @ 25, `max_frame_age_s 0.35`; `startup_grace_period_s 3.0`, `camera_timeout_s 1.2`,
  `ai_timeout_s 1.0`; `n_obs_steps 1`, `chunk_size 18`, `exec_chunk_steps 11`, `max_idle_run 4`,
  `intra_op_num_threads 4`.
- Firmware: `espressif32@6.9.0` (ESP-IDF), GPIO 14/27/26/25 (LEDC ch0–3), status LED GPIO 2,
  14-bit LEDC 50 Hz, watchdog 500 ms giữ duty cuối, tick 5 ms.
- Gate: coverage `fail_under 75`; overfit `ValMAE_near < 1.5°`; p95 CPU ≤ 100 ms; fail-safe ≤ 500 ms
  (MCU) / ≤ 1200 ms (host); task ≥ 80 % (8/10).

## Decisions & pitfalls đã trả giá

- Shared state/action stats: stats tách rời dạy policy offset ảo khi `action == state` (robot đứng yên)
  — preconditions "cùng đại lượng/đơn vị/hệ quy chiếu/thứ tự" được thoả ở repo này (absolute joint deg).
  Đừng "khôi phục" per-field stats trừ khi action đổi sang delta/velocity.
- `--min-delta` (mặc định 0.0): `<` tuyệt đối để nhiễu val (~0.5 %) reset patience và export checkpoint
  may mắn; `make train` dùng 0.005.
- `--best-metric val_mae_near`: MAE toàn horizon che mất lỗi bước đầu — chính là bước controller chạy.
- Default theo tổng optimizer step: `steps/ep` phụ thuộc số frame, nên epoch cố định ≠ lượng cập nhật.
- `--ema-decay ≈ 1 − 1/steps_per_epoch` (0.997 cho ~390 steps/ep); ONNX xuất trọng số EMA.
- `[KL INERT]` = free-bits clamp bão hoà ⇒ gradient KL = 0 ⇒ `--kl-weight` vô hiệu; hạ free-bits,
  không tăng weight. `[AUG HINT]`: `--cutout-prob` chỉ có trên đường GPU. `[EMA HINT]`/
  `[EARLY-STOP HINT]`/`[PARAMS]` để phát hiện tham số không tác dụng.
- Gate 3 từng ghi 30 ms trong doc khi code là 100 ms ⇒ docs phải cite code, threshold sống trong code.
- Log panel cố định 79 cột vì `docker compose exec` non-TTY dễ wrap.
- `chunk_size`/`exec_chunk_steps` luôn đọc từ `robot_config.json` (18/11), không hardcode.
- Firmware clamp compile-time: đổi joint limit phải sửa `firmware/main.cpp` cùng lúc với JSON.
- Core module không được import `rclpy`/`serial`/`torch`/`cv2.imshow` ⇒ giữ được 4-tier offline.

## Known quirks

- `firmware/.pio/`, `lerobot_dataset/`, `lerobot_dataset.zip` (117 MB), `runs/`, `act_outputs*/`,
  `log/`, `install/`, `build/` là artifact — giữ ngoài git và ngoài Docker context.
- `PROJECT_BLUEPRINT.txt`/`project_blueprint.txt`, `RELEASE_PLAN.md` là artifact lập kế hoạch gốc,
  không phải nguồn sự thật hiện hành.
- `docs/` chỉ chứa ảnh lắp ráp và đấu dây.
