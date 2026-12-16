<!-- File: README.md -->
# `cheap_arm_act` (`vla_arm_nodes`)

[![Offline CI](https://img.shields.io/badge/CI-Offline%20Ruff%20%7C%20Mypy%20%7C%204--Tier%20Pytest-brightgreen)](.github/workflows/ci.yml)
[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros)](https://docs.ros.org/en/humble/)
[![ESP-IDF FreeRTOS](https://img.shields.io/badge/ESP32-Pure%20ESP--IDF%20%2B%20FreeRTOS-E7352C?logo=espressif)](firmware/platformio.ini)
[![ONNX Runtime CPU](https://img.shields.io/badge/Edge%20Runtime-ONNX%20Runtime%20CPU%2025Hz-005CED?logo=onnx)](src/vla_arm_nodes/vla_arm_nodes/policy_runner.py)
[![BOM Budget](https://img.shields.io/badge/Hardware%20BOM-%3C%20%2430-orange)](#bill-of-materials--30)

**An ultra-low-cost (<$30), reproducible, production-engineered introduction to Vision-Language-Action (VLA) and Action Chunking with Transformers (ACT) robotics.**

Train an end-to-end visuomotor policy on a free Kaggle GPU and deploy it at **25.0 Hz** on a standard laptop CPU controlling a 4-DOF SG90 robot arm over a CRC-8 protected binary link to a pure **ESP-IDF / FreeRTOS** ESP32 controller.

---

## System Architecture

```text
(A) Teleop Data Collection (`make collect`)
  [CameraPort: USB/IP @ 25Hz] --(BGR 352x288 + ts)--> [DataCollectorNode]
  [KeyboardTeleop (Enter/Space=Rec)] --(key_str)----> [ArmController (vel + bounds clip)]
                                                           |
                    +--------------------------------------+
                    v                                      v
  [_staging/ -> dataset_raw/take_XXX]      [ROS 2 /servo_angles (Int32MultiArray)]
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
                                      (obs_queue max=1)    |  | (result_queue max=1, delay-compensated)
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
- **Hexagonal Architecture (Ports & Adapters):** Core modules (`config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`) have **zero imports** of `rclpy`, `serial`, `cv2.imshow`, or `torch`, enabling 100% offline deterministic testing.
- **Dual-Side Defense-in-Depth Safety:**
  - **Host:** Per-tick velocity clamping (`[12, 12, 12, 15]` deg/tick), workspace bounds clamping, `NaN`/`Inf` rejection, `3.0 s` startup grace period, `1.2 s` camera / `1.0 s` AI watchdogs (`hold_position()`), and `150 ms` keepalive heartbeats.
  - **MCU (ESP32):** Pure **ESP-IDF HAL + FreeRTOS** task pinned to Core 1, 14-bit LEDC PWM (`50 Hz`), CRC-8 sliding-window `0xAA` resync, and a `500 ms` hardware watchdog that **freezes current PWM duty** (never snapping to `0 deg`) and blinks `GPIO_NUM_2` at `5 Hz`.
- **Zero Train-Serve Skew:** Normalization statistics (`state_mean/std`, `action_mean/std`) and input geometry (`352x288`, `RGB`) are computed exclusively on the training split and embedded directly into ONNX `metadata_props`.

---

## Bill of Materials (< $30)

| Component | Specification | Qty | Est. Cost |
| :--- | :--- | :---: | :---: |
| **Microcontroller** | ESP32 DevKit (`esp32dev`, USB-UART bridge) | 1 | ~$5 |
| **Actuators** | Micro Servo SG90 9g 180-deg (`4.8V-5V`, `1.8 kg·cm`, `600 deg/s`) | 4 | ~$8 |
| **Servo Power Rail** | External `5V >= 3A` buck converter (or `5V 2.5A+` + `1000 uF` cap) | 1 | ~$4 |
| **Frame & Hardware** | Cardboard / laser-cut / 3D-printed 4-DOF links + jumper wires | 1 | ~$5 |
| **Vision Sensor** | Existing USB webcam **or** smartphone IP camera (HTTP/RTSP) | 1 | $0 |
| **Total** | | | **~$22** |

---

## Hardware Wiring & Power Safety

> **CRITICAL ELECTRICAL SAFETY:** Never power 4x SG90 servos from the ESP32 `3V3` pin or a weak USB port. Multi-servo stall currents will brown-out and reset the ESP32. Use a dedicated external **`5V >= 3A`** rail connected to the servo power bus with a **common GND** tied directly to the ESP32 `GND` pin.

| Signal / Joint | ESP32 GPIO | Peripheral / Channel | Default Range (deg) | Default Home (deg) |
| :--- | :--- | :--- | :---: | :---: |
| **Joint 0 (Base)** | `GPIO_NUM_14` | `LEDC_CHANNEL_0` (50 Hz, 14-bit) | `[0, 180]` | `90` |
| **Joint 1 (Shoulder)** | `GPIO_NUM_27` | `LEDC_CHANNEL_1` (50 Hz, 14-bit) | `[15, 165]` | `90` |
| **Joint 2 (Elbow)** | `GPIO_NUM_26` | `LEDC_CHANNEL_2` (50 Hz, 14-bit) | `[10, 170]` | `90` |
| **Joint 3 (Gripper)** | `GPIO_NUM_25` | `LEDC_CHANNEL_3` (50 Hz, 14-bit) | `[0, 90]` | `0` |
| **Status LED** | `GPIO_NUM_2` | Onboard Blue LED (ON = Active, 5 Hz = WDT Hold) | — | — |
| **Host Serial Link** | `UART_NUM_0` | USB-UART (`115200 baud`, 8N1) | — | — |

---

## Quickstart & Zero-Flag Workflows

All developer, testing, and deployment workflows run inside reproducible ROS 2 Humble containers (`service: vla_arm`, `ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`) via `Makefile`:

### 1. Offline Verification (No Hardware Required)
```bash
git clone <repo-url> cheap_arm_act && cd cheap_arm_act
make dev-check        # Builds container, compiles ROS 2 pkg, runs ruff + mypy + 4-tier pytest
```

### 2. Firmware Flash & Hardware Bring-Up
```bash
(cd firmware && pio run -t upload)   # Flashes pure ESP-IDF/FreeRTOS firmware to ESP32
make hw-prep                         # Checks /dev/ttyUSB0 permissions & starts hardware overlay
make test-hw                         # Verifies CRC-8 serial link and smooth 4-servo motion
make calib                           # Interactive 25Hz calibration; saves bounds to robot_config.json
```
*(Notes: On **Windows WSL 2**, run `usbipd attach --wsl --busid <BUSID>` in PowerShell whenever re-plugging the ESP32. If using a local USB webcam instead of a smartphone IP camera, uncomment `- "${VIDEO_DEVICE:-/dev/video0}:/dev/video0"` in `docker-compose.hw.yml` before `make hw-prep`.)*

### 3. Teleoperation & Dataset Pipeline
| Key | Action |
| :--- | :--- |
| `a` / `d` | Base `+10°` / `-10°` |
| `w` / `s` | Shoulder `+10°` / `-10°` |
| `i` / `k` | Elbow `+10°` / `-10°` |
| `j` / `l` | Gripper `+15°` / `-15°` |
| `Enter` or `Space` | Start / Stop episode recording (atomic `_staging/`) |
| `r` / `q` | Return to Home pose / Quit cleanly |

```bash
make collect          # Record demonstrations @ 25 Hz into dataset_raw/
make convert          # Convert to LeRobot v2.1 (Parquet + MP4 + train-only stats) & verify
```

### 4. Overfit-N Sanity Gate, Training & Deployment
```bash
make overfit          # Gate 2: Overfit 3 fixed episodes (must hit ValMAE < 1.5 deg)
make train            # Full AMP + EMA training -> exports self-contained cheap_arm_act.onnx
make deploy-check     # Gate 3 & 5: Verifies ONNX metadata/p95 <= 30ms, then launches 25Hz control
```

---

## Interface Contracts

### Binary Serial Wire Protocol (`protocol.py` <-> `firmware/main.cpp`)
- **Frame (`6 bytes`):** `[0xAA, s0, s1, s2, s3, crc8]` where `s_i` is `uint8` clamped to `[0, 180]`, and `crc8` uses polynomial `0x07`, init `0x00`, MSB-first over all 5 bytes `[0xAA, s0, s1, s2, s3]`.
- **Golden Test Vectors (Verified by `protocol.py` & `firmware/main.cpp`):**
  - Home `[90, 90, 90, 0]` -> `AA 5A 5A 5A 00 63`
  - Zeros `[0, 0, 0, 0]` -> `AA 00 00 00 00 2E`
  - Max `[180, 180, 180, 180]` -> `AA B4 B4 B4 B4 B1`

### ONNX Tensor Contract (`step4_train_act.py` <-> `policy_runner.py`)
| Tensor | Name | Dtype | Shape | Normalization |
| :--- | :--- | :---: | :--- | :--- |
| **Input 0** | `observation.images.main` | `float32` | `[B, 1, 3, 288, 352]` | RGB ImageNet `(x/255 - mean) / std` |
| **Input 1** | `observation.state` | `float32` | `[B, 1, 4]` | `(deg - state_mean) / max(state_std, 1e-6)` |
| **Output 0** | `action` | `float32` | `[B, 15, 4]` | `pred * action_std + action_mean` (deg) |

---

## Mandatory Acceptance Gates

| Gate | Target Metric | Verification Command |
| :--- | :--- | :--- |
| **Gate 1 — Offline CI** | `ruff` + `mypy` + 4-tier `pytest`/`Hypothesis` 100% pass offline | `make dev-check` |
| **Gate 2 — Bring-Up & Overfit-N** | Safe calibrated servo range; 3-episode overfit `ValMAE < 1.5 deg` | `make test-hw`, `make calib`, `make overfit` |
| **Gate 3 — Real-Time Latency** | Control loop `25.0 Hz` (`40.0 ms`); ONNX CPU `p95 <= 30.0 ms` | `make test-policy` |
| **Gate 4 — Fail-Safe Resilience** | Safe `hold_position()` in `<= 500 ms` (MCU) / `<= 1200 ms` (Host) | Fault injection suite & unplug test |
| **Gate 5 — End-to-End Task** | Autonomous tabletop pick-and-place `>= 80%` (`>= 8/10` trials) | `make deploy-check` |

---

## Repository Structure

```text
cheap_arm_act/
├── project_blueprint.txt                 # Locked Master System Blueprint (SSOT)
├── Dockerfile                            # Multi-stage ROS 2 Humble image (base/dev/builder/runtime)
├── docker-compose.yml                    # Offline Dev & CI stack (service: vla_arm)
├── docker-compose.hw.yml                 # Hardware overlay (/dev/ttyUSB0, host network)
├── docker-compose.gpu.yml                # Optional NVIDIA GPU overlay
├── Makefile                              # Zero-flag workflow automation
├── requirements.txt                      # Pinned Python dependencies
├── .github/workflows/ci.yml              # Automated GitHub Actions offline CI
├── firmware/                             # Pure ESP-IDF / FreeRTOS ESP32 firmware (platformio.ini, main.cpp, src/CMakeLists.txt)
├── scripts/                              # Bring-up, calibration, dataset conversion, training & policy test
└── src/vla_arm_nodes/                    # ROS 2 package (hexagonal core, nodes, launch, config & 4-tier tests)
```
