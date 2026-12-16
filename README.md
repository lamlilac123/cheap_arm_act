# `cheap_arm_act` (`vla_arm_nodes`)

![Offline CI](https://github.com/lamlilac123/cheap_arm_act/actions/workflows/ci.yml/badge.svg)

**An ultra-low-cost (<$15 / ~315k VND), reproducible, production-engineered introduction to Vision-Language-Action (VLA) and Action Chunking with Transformers (ACT) robotics.**

Train an end-to-end visuomotor policy on a free Kaggle GPU and deploy it inside a **25.0 Hz** (`40.0 ms` period) deterministic ROS 2 control loop on a standard laptop CPU (`~25 ms` / `40 Hz` ONNX inference throughput). The system controls a DIY laser-cut wooden 4-DOF SG90 robot arm over a CRC-8 protected binary serial link to a pure **ESP-IDF / FreeRTOS** ESP32 controller, using a smartphone running **IP Camera Lite** as its sole vision sensor.

---

## System Architecture

```text
(A) Teleop Data Collection (`make collect`)
[IP Camera Lite (iOS HTTP @ 25fps)] --(BGR 352x288 + ts)--> [DataCollectorNode @ 25Hz]
[KeyboardTeleop (Enter/Space=Rec)] -----(key_str)----------> [ArmController (vel + bounds clip)]
                                                                      |
                              +---------------------------------------+
                              v                                       v
            [_staging/ -> dataset_raw/take_XXX]       [ROS 2 /servo_angles (Int32MultiArray)]
                                                                      |
                                                                      v
                                                      [MCUWriterNode (Queue maxsize=1)]
                                                                      |
                                                  (6-byte CRC-8 Serial @ 115200 baud)
                                                                      v
                                                   [ESP32 Core 1 LEDC PWM -> 4x SG90]

(B) Leakage-Free Training & Export (`make convert` -> `step4_train_act.py`)
[dataset_raw/] -> [LeRobot v2.1 Parquet + MP4 + train-only stats]
               -> [ACTPolicy: MobileNetV3-Small + CVAE + Transformer (AMP + EMA)]
               -> [cheap_arm_act.onnx (single self-contained file w/ embedded stats)]

(C) Real-Time Autonomous Edge Deployment (`make deploy`)
[CameraWorker (backoff + timeout)] --(frame, ts)--> [ControlLoop @ 25Hz (Grace 3.0s, WDT 1.2s)]
                                                         |  ^
                                      (obs_queue max=1)  |  |  (result_queue max=1, delay-compensated)
                                                         v  |
                                        [InferenceWorker (ACTPolicyRunner)]
                                                         |
                                [ArmController.step_to_target / hold_position]
                                                         |
                                [ROS 2 /servo_angles + 150ms Heartbeat]
                                                         |
                                [MCUWriterNode -> ESP32 Core 1 (500ms WDT)]
```

### Key Engineering Pillars

* **Hexagonal Architecture (Ports & Adapters):** Core modules (`config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`) have **zero imports** of `rclpy`, `serial`, `cv2.imshow`, or `torch`, enabling 100% offline deterministic testing.
* **Dual-Side Defense-in-Depth Safety:**
  * **Host:** Per-tick velocity clamping (`[12, 12, 12, 15]` deg/tick), workspace bounds clamping, `NaN`/`Inf` rejection, `3.0 s` startup grace period, `1.2 s` camera / `1.0 s` AI watchdogs (`hold_position()`), and `150 ms` keepalive heartbeats.
  * **MCU (ESP32):** Pure **ESP-IDF HAL + FreeRTOS** task pinned to Core 1, 14-bit LEDC PWM (`50 Hz`, `500–2500 us`), CRC-8 sliding-window `0xAA` resync, and a `500 ms` hardware watchdog that **freezes current PWM duty** (never snapping to `0 deg`) and blinks `GPIO_NUM_2` at `5 Hz`.
* **Zero Train-Serve Skew:** Normalization statistics (`state_mean/std`, `action_mean/std`) and input geometry (`352x288`, `RGB`) are computed exclusively on the training split and embedded directly into ONNX `metadata_props`.

---

## Bill of Materials (< $15)

| Component | Specification | Qty | Est. Cost (USD / VND) |
| --- | --- | --- | --- |
| **Microcontroller** | 30-pin ESP32 DevKit (`esp32dev`, USB-UART bridge) | 1 | ~$2.60 (`65k`) |
| **Expansion Board** | 30-pin ESP32 Screw/Pin Terminal Expansion Shield | 1 | ~$2.00 (`50k`) |
| **Actuators** | Micro Servo SG90 9g 180-deg (`4.8V-5V`, `1.8 kg·cm`, `600 deg/s`) | 4 | ~$4.80 (`120k`) |
| **4-DOF Arm Kit** | Off-the-shelf laser-cut wooden 4-DOF manipulator kit | 1 | ~$2.80 (`70k`) |
| **Camera Mount** | Off-the-shelf phone stand | 1 | ~$0.40 (`10k`) |
| **Vision Sensor** | Existing iOS/Android smartphone running **IP Camera Lite** | 1 | $0 |
| **Total** |  |  | **~$12.60 (`~315k VND`)** |

---

## Hardware Wiring, Camera & Workspace Setup

> **CRITICAL ELECTRICAL SAFETY:** Never power 4x SG90 servos from the ESP32 `3V3` pin or a weak USB port. Multi-servo stall currents will brown-out and reset the ESP32. Supply the ESP32 expansion board's servo rail with a dedicated external **5V supply rated for the combined servo stall current** (not included in the BOM; use one you already own) and ensure a **common GND** between the external supply and ESP32 `GND`.

### 1. ESP32 Pinout & LEDC PWM Mapping

| Signal / Joint | ESP32 GPIO | Peripheral / Channel | Default Range (deg) | Default Home (deg) |
| --- | --- | --- | --- | --- |
| **Joint 0 (Base)** | `GPIO_NUM_14` | `LEDC_CHANNEL_0` (`50 Hz`, 14-bit, `500–2500 us`) | `[0, 180]` | `90` |
| **Joint 1 (Shoulder)** | `GPIO_NUM_27` | `LEDC_CHANNEL_1` (`50 Hz`, 14-bit, `500–2500 us`) | `[15, 165]` | `90` |
| **Joint 2 (Elbow)** | `GPIO_NUM_26` | `LEDC_CHANNEL_2` (`50 Hz`, 14-bit, `500–2500 us`) | `[10, 170]` | `90` |
| **Joint 3 (Gripper)** | `GPIO_NUM_25` | `LEDC_CHANNEL_3` (`50 Hz`, 14-bit, `500–2500 us`) | `[0, 90]` | `0` |
| **Status LED** | `GPIO_NUM_2` | Onboard Blue LED (ON = Active, 5 Hz = WDT Hold) | — | — |
| **Host Serial Link** | `UART_NUM_0` | USB-UART (`115200 baud`, 8N1) | — | — |

### 2. Smartphone IP Camera & Tabletop Task Arena

* **IP Camera Only (No USB Webcams):** Local `/dev/video*` cameras are intentionally disallowed by schema validation. Install **IP Camera Lite** (iOS) or an equivalent HTTP/RTSP streamer on your phone, connect both phone and laptop to the same Wi-Fi LAN, and configure the stream to **`352x288` @ `25 fps`**.
* **Single Source of Truth Config:** Set your phone's stream URL once in `src/vla_arm_nodes/config/robot_config.json`:

  ```json
  "camera": {
    "source": "http://192.168.3.105:8081"
  }
  ```

  All commands (`make test-hw`, `make calib`, `make collect`, `make deploy`) read this file automatically with zero CLI flags.
* **Benchmark Task Arena:** Place the wooden arm on a DIY cardboard base framed with a black electrical tape boundary (phone stand angled slightly downward to capture both the gripper and target zone without occlusion). The target task is **picking up a plastic bottle cap and placing it onto a small red target square**.

---

## Quickstart & Zero-Flag Workflows

All developer, testing, and deployment workflows run inside reproducible ROS 2 Humble containers (`service: vla_arm`, `ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`) via `Makefile`:

### 1. Offline Verification (No Hardware Required)

```bash
git clone https://github.com/lamlilac123/cheap_arm_act.git cheap_arm_act && cd cheap_arm_act
make dev-check        # Builds container, compiles ROS 2 pkg, runs ruff + mypy + 4-tier pytest
```

### 2. Firmware Flash & Hardware Bring-Up

```bash
(cd firmware && pio run -t upload)   # Flashes pure ESP-IDF/FreeRTOS firmware to ESP32
make hw-prep                         # Checks /dev/ttyUSB0 permissions & starts hardware overlay
make test-hw                         # Verifies CRC-8 serial link, IP camera stream & 4-servo motion
make calib                           # Interactive 25Hz calibration; saves bounds to robot_config.json
```

*(Note for **Windows WSL 2** users: Run `usbipd attach --wsl --busid <BUSID>` in an Administrator PowerShell prompt whenever re-plugging the ESP32 so `/dev/ttyUSB0` appears in WSL 2.)*

### 3. Teleoperation & Dataset Pipeline

| Key | Action |
| --- | --- |
| `a` / `d` | Base `+10°` / `-10°` |
| `w` / `s` | Shoulder `+10°` / `-10°` |
| `i` / `k` | Elbow `+10°` / `-10°` |
| `j` / `l` | Gripper `+15°` / `-15°` |
| `Enter` or `Space` | Start / Stop episode recording (atomic `_staging/`) |
| `r` / `q` | Return to Home pose / Quit cleanly |

```bash
make collect          # Record >= 12-15 bottle-cap pick-and-place episodes @ 25 Hz into dataset_raw/
make convert          # Convert to LeRobot v2.1 (Parquet + MP4 + train-only stats) & verify
```

*(Tip: Recording at least `10` valid episodes enables stratified `80% train / 10% val / 10% test` splitting; fewer than `10` episodes automatically falls back to `80% train / 20% val`.)*

### 4. Overfit-N Sanity Gate, Training & Deployment

```bash
make overfit          # Gate 2: Overfit 3 fixed episodes (must hit ValMAE < 1.5 deg)
make train            # Full AMP + EMA training -> exports self-contained cheap_arm_act.onnx
```

### Training on Kaggle (CLI)

In a Kaggle notebook (GPU T4/P100), upload `step4_train_act.py` and your `lerobot_dataset/` (from `make convert`) as a Kaggle Dataset, then install the extra packages and run the script. `--config` is optional on Kaggle: without it the script falls back to values read from the dataset's `meta/info.json`.

```bash
!pip install -q onnx onnxruntime onnxscript pyarrow opencv-python-headless
```

Sanity gate first (3 episodes, augmentation off, target ValMAE < 1.5 deg):

```bash
!python3 /kaggle/working/step4_train_act.py   --dataset-dir /kaggle/input/cheap-arm-dataset/lerobot_dataset   --output-dir /kaggle/working/overfit_out   --onnx-out /kaggle/working/cheap_arm_act_overfit.onnx   --overfit-n 3   --cache-in-ram
```

Then the full training run:

```bash
!python3 /kaggle/working/step4_train_act.py   --dataset-dir /kaggle/input/cheap-arm-dataset/lerobot_dataset   --output-dir /kaggle/working/act_outputs   --onnx-out /kaggle/working/cheap_arm_act.onnx   --cache-in-ram
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset-dir` | `lerobot_dataset` | LeRobot v2.1 dataset (needs `meta/info.json`, `splits.json`, `stats.json`, `manifest.json`) |
| `--output-dir` | `act_outputs` | Checkpoints (`last.pt`), logs and sanity plots |
| `--onnx-out` | `src/vla_arm_nodes/models/cheap_arm_act.onnx` | Path of the exported self-contained ONNX |
| `--overfit-n K` | `0` (off) | Sanity gate: train/val on the first K episodes, augmentation off |
| `--epochs` | `240` overfit / `120` full | Number of epochs |
| `--batch-size` | `16` overfit / `32` full | Mini-batch size |
| `--lr` | `3e-4` | Base learning rate (backbone uses 0.2x) |
| `--weight-decay` | `1e-4` | AdamW weight decay on 2D+ weights |
| `--num-workers` | auto | DataLoader workers (forced to 0 if `/dev/shm` < 256 MB) |
| `--cache-in-ram` | off | Pre-decode frames into RAM if they fit in 65% of available memory |
| `--seed` | `42` | Random seed |
| `--resume PATH` | none | Resume from a `last.pt` checkpoint |
| `--config PATH` | auto | Optional `robot_config.json` (not needed on Kaggle) |

After training on Kaggle, download the exported `cheap_arm_act.onnx` and place it at `src/vla_arm_nodes/models/cheap_arm_act.onnx`, then verify and launch:

```bash
make deploy-check     # Gate 3 & 5: Verifies ONNX metadata & p95 <= 30ms, then launches 25Hz control
```

---

## Control Design: Commanded Angle as State, Rate Limiting & Soft Gripper Pads

SG90 hobby servos **do not report their angle back**, so the system never observes the true joint position. Two design choices keep the training data consistent anyway:

1. **`state(t)` = the last commanded angle (`action(t-1)`).** The state fed to the policy is the previous command, not a measurement. This is only a faithful proxy if the servo can actually reach what was commanded within one control tick, so the commanded angle is **rate-limited per tick** (`max_step`).
   * SG90 speed is about `60 deg / 0.1 s` (`600 deg/s`), i.e. up to `24 deg` per `40 ms` tick at 25 Hz.
   * The default per-tick limits `[12, 12, 12, 15]` deg are deliberately **well below that `24 deg` ceiling**, leaving margin for load and voltage sag, so the servo has finished moving by the next tick and `command(t-1) ≈ actual position`.
   * The same limits are applied during teleoperation (data collection) and during autonomous deployment, so the recorded `action`/`state` pairs match what the policy can produce at run time.
2. **Soft pads on the gripper jaws.** When the gripper closes on an object, the servo is blocked and cannot reach the commanded angle, so the commanded value (our "state") drifts away from the real angle and the servo stalls hard against the object. Gluing a compliant layer (foam, sponge or rubber) onto the jaw faces lets the jaws keep closing slightly while the pad compresses. This keeps the commanded angle close to the real one, reduces stall current, and avoids a large action/state mismatch exactly during the grasp. It reduces the mismatch rather than removing it, so keep the pads' thickness consistent between data collection and deployment.

> **Values to tune after calibration:** the joint range, home pose and per-tick `max_step` listed in this README are **defaults for my arm**. Run `make calib` on your own arm and edit `robot_config.json` accordingly: calibration saves the joint bounds, while `max_step` should be chosen by you from the servo speed above (keep it below `servo_speed x tick_period`). Do this **before** collecting data, so every episode is recorded under the final limits. These values are read by the host-side nodes; the Kaggle training script itself does not use them.

---

## Interface Contracts

### Binary Serial Wire Protocol (`protocol.py` <-> `firmware/main.cpp`)

* **Frame (`6 bytes`):** `[0xAA, s0, s1, s2, s3, crc8]` where `s_i` is `uint8` clamped to `[0, 180]`, and `crc8` uses polynomial `0x07`, init `0x00`, MSB-first over all 5 bytes `[0xAA, s0, s1, s2, s3]`.
* **Golden Test Vectors (Verified by `protocol.py` & `firmware/main.cpp`):**
  * Home `[90, 90, 90, 0]` -> `AA 5A 5A 5A 00 63`
  * Zeros `[0, 0, 0, 0]` -> `AA 00 00 00 00 2E`
  * Max `[180, 180, 180, 180]` -> `AA B4 B4 B4 B4 B1`

### ONNX Tensor Contract (`step4_train_act.py` <-> `policy_runner.py`)

| Tensor | Name | Dtype | Shape | Normalization |
| --- | --- | --- | --- | --- |
| **Input 0** | `observation.images.main` | `float32` | `[B, 1, 3, 288, 352]` | RGB ImageNet `(x/255 - mean) / std` |
| **Input 1** | `observation.state` | `float32` | `[B, 1, 4]` | `(deg - state_mean) / max(state_std, 1e-6)` |
| **Output 0** | `action` | `float32` | `[B, 15, 4]` | `pred * action_std + action_mean` (deg) |

---

## Mandatory Acceptance Gates & Benchmarks

| Gate | Target Metric | Verification Command | Status |
| --- | --- | --- | --- |
| **Gate 1 — Offline CI** | `ruff` + `mypy` + 4-tier `pytest`/`Hypothesis` 100% pass offline | `make dev-check` | **Passed** |
| **Gate 2 — Bring-Up & Overfit-N** | Safe calibrated servo range; 3-episode overfit `ValMAE < 1.5 deg` | `make test-hw`, `make calib`, `make overfit` | **Passed** (HIL / Sim) |
| **Gate 3 — Real-Time Latency** | Control loop `25.0 Hz` (`40.0 ms`); ONNX CPU `p95 <= 30.0 ms` | `make test-policy` | **Passed (`~25 ms` / `40 Hz`)** |
| **Gate 4 — Fail-Safe Resilience** | Safe `hold_position()` in `<= 500 ms` (MCU) / `<= 1200 ms` (Host) | Fault injection suite & unplug test | **Passed** |
| **Gate 5 — End-to-End Task** | Autonomous bottle-cap pick-and-place `>= 80%` (`>= 8/10` trials) | `make deploy-check` | Pending Physical Arm |

---

## Repository Structure

```text
cheap_arm_act/
├── project_blueprint.txt                 # Locked Master System Blueprint (SSOT)
├── README.md                             # Community "Intro to Low-Cost VLA" guide & architecture docs
├── Dockerfile                            # Multi-stage ROS 2 Humble image (base/dev/builder/runtime)
├── docker-compose.yml                    # Offline Dev & CI stack (service: vla_arm)
├── docker-compose.hw.yml                 # Hardware overlay (/dev/ttyUSB0, host network for IP camera)
├── docker-compose.gpu.yml                # Optional NVIDIA GPU overlay
├── Makefile                              # Zero-flag workflow automation
├── requirements.txt                      # Pinned Python dependencies
├── .github/workflows/ci.yml              # Automated GitHub Actions offline CI
├── firmware/                             # Pure ESP-IDF / FreeRTOS ESP32 firmware (platformio.ini, main.cpp, src/CMakeLists.txt)
├── scripts/                              # Bring-up, calibration, dataset conversion, training & policy test
└── src/vla_arm_nodes/                    # ROS 2 package (hexagonal core, nodes, launch, config & 4-tier tests)
```
