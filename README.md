<div align="center">

# 🦾 `cheap_arm_act`

### Learn Vision-Language-Action robotics for **under $15**

**An ultra-low-cost, reproducible, production-engineered introduction to<br>Vision-Language-Action (VLA) and Action Chunking with Transformers (ACT).**

<br>

[![Offline CI](https://github.com/lamlilac123/cheap_arm_act/actions/workflows/ci.yml/badge.svg)](https://github.com/lamlilac123/cheap_arm_act/actions/workflows/ci.yml)
![Cost](https://img.shields.io/badge/cost-%3C%2415%20(~315k%20VND)-2ea44f?style=flat-square)
![Control loop](https://img.shields.io/badge/control%20loop-25%20Hz-0a7ea4?style=flat-square)
![Inference](https://img.shields.io/badge/ONNX%20CPU-~25%20ms-orange?style=flat-square)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?style=flat-square&logo=ros&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32-ESP--IDF%20%2B%20FreeRTOS-E7352C?style=flat-square&logo=espressif&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)
![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)

<br>

[**Architecture**](#-system-architecture) ·
[**Bill of Materials**](#-bill-of-materials--15) ·
[**Wiring**](#-hardware-wiring-camera--workspace) ·
[**Lắp ráp**](#-lắp-ráp-cánh-tay) ·
[**Quickstart**](#-quickstart) ·
[**Make targets**](#-make-targets-reference) ·
[**Training**](#-training-on-kaggle-recommended) ·
[**Contracts**](#-interface-contracts) ·
[**Gates**](#-acceptance-gates--benchmarks)

</div>

<p align="center"><img src="docs/demo.gif" width="320"></p>

---

## ✨ Highlights

Train an end-to-end visuomotor policy on a **free Kaggle GPU**, then deploy it inside a deterministic **25 Hz** ROS 2 control loop on a **standard laptop CPU**.

| | |
| :-- | :-- |
| 🧠 **Policy** | ACT: MobileNetV3-Small + CVAE + Transformer, exported as one self-contained ONNX |
| ⏱️ **Real-time** | `25.0 Hz` loop (`40.0 ms` period) · async ONNX inference `~25 ms` on CPU (gate: p95 `<= 100 ms`) |
| 🦾 **Robot** | DIY laser-cut wooden 4-DOF arm with SG90 servos |
| 🔌 **Link** | CRC-8 protected binary serial to a pure **ESP-IDF / FreeRTOS** ESP32 controller |
| 👁️ **Vision** | A smartphone running **IP Camera Lite** is the only sensor |
| 🛡️ **Safety** | Dual-side defense-in-depth (host + MCU watchdogs) |

---

## 🏗️ System Architecture

The system has three pipelines: *(A)* collect data, *(B)* convert, train and export, *(C)* verify and run autonomously.

### (A) Teleop Data Collection · `make collect`

```mermaid
flowchart LR
    CAM["📱 IP Camera Lite<br/>iOS HTTP @ 25 fps"] -- "BGR 352x288 + ts" --> DC["DataCollectorNode<br/>@ 25 Hz"]
    KB["⌨️ KeyboardTeleop<br/>Enter / Space = Rec"] -- key_str --> AC["ArmController<br/>vel + bounds clip"]
    DC --> STG[("_staging/<br/>→ dataset_raw/take_XXX")]
    AC --> STG
    AC --> TOPIC["ROS 2 /servo_angles<br/>Int32MultiArray"]
    TOPIC --> MCU["MCUWriterNode<br/>Queue maxsize=1"]
    MCU -- "6-byte CRC-8<br/>Serial @ 115200 baud" --> ESP["🔧 ESP32 Core 1<br/>LEDC PWM → 4x SG90"]
```

### (B) Leakage-Free Training & Export · `make recommend` → `make convert-trim` → `step4_train_act.py`

```mermaid
flowchart LR
    A[(dataset_raw/)] --> B["make recommend<br/>(gợi ý chunk_size,<br/>max_idle_run, exec_chunk_steps)"]
    B --> C["Sửa<br/>robot_config.json"]
    C --> D["make convert-trim<br/>(LeRobot v2.1 Parquet + MP4<br/>train-only stats, trim idle)"]
    D --> E["ACTPolicy (step4_train_act.py)<br/>Local / Kaggle<br/>MobileNetV3-Small + CVAE +<br/>Transformer · AMP + EMA"]
    E --> F["📦 cheap_arm_act.onnx<br/>single file,<br/>embedded stats"]
```

## (C) Real-Time Autonomous Edge Deployment · `make deploy-check`

```mermaid
flowchart TB
    CW["CameraWorker<br/>backoff + timeout"] -- "frame, ts" --> CL["ControlLoop @ 25 Hz<br/>Grace 3.0 s · WDT 1.2 s"]
    CL -- "obs_queue (max=1)" --> IW["InferenceWorker<br/>ACTPolicyRunner"]
    IW -- "result_queue (max=1)<br/>delay-compensated" --> CL
    CL --> AC["ArmController<br/>step_to_target / hold_position"]
    AC --> TOPIC["ROS 2 /servo_angles<br/>+ 150 ms heartbeat"]
    TOPIC --> MCU["MCUWriterNode"]
    MCU --> ESP["🔧 ESP32 Core 1<br/>500 ms WDT"]
```

### 🧱 Key Engineering Pillars

<table>
<tr>
<td width="33%" valign="top">

**🔷 Hexagonal Architecture**<br>
*(Ports & Adapters)*

Core modules (`config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`) have **zero imports** of `rclpy`, `serial`, `cv2.imshow`, or `torch`, enabling 100% offline deterministic testing.

</td>
<td width="33%" valign="top">

**🛡️ Dual-Side Safety**<br>
*(Defense-in-depth)*

Host **and** MCU each enforce their own limits and watchdogs, so a failure on either side leaves the arm in a safe state. Details below.

</td>
<td width="33%" valign="top">

**🎯 Zero Train-Serve Skew**

Normalization statistics (`state_mean/std`, `action_mean/std`) and input geometry (`352x288`, `RGB`) are computed **only** on the training split and embedded into ONNX `metadata_props`.

</td>
</tr>
</table>

| Layer | Protections |
| :-- | :-- |
| 🖥️ **Host** | Per-tick velocity clamp (`[10, 10, 10, 10]` deg/tick) · workspace bounds clamp · `NaN`/`Inf` rejection · `3.0 s` startup grace · `1.2 s` camera / `1.0 s` AI watchdogs (`hold_position()`) · `150 ms` keepalive heartbeat |
| 🔧 **MCU (ESP32)** | Pure **ESP-IDF HAL + FreeRTOS** task pinned to Core 1 · 14-bit LEDC PWM (`50 Hz`, `500–2500 us`) · CRC-8 sliding-window `0xAA` resync · `500 ms` hardware watchdog that **freezes the current PWM duty** (never snaps to `0 deg`) and blinks `GPIO_NUM_2` at `5 Hz` |

---

## 🧾 Bill of Materials (< $15)

| Component | Specification | Qty | Est. Cost (USD / VND) |
| :-- | :-- | :-: | --: |
| **Microcontroller** | 30-pin ESP32 DevKit (`esp32dev`, USB-UART bridge) | 1 | ~$2.60 (`65k`) |
| **Expansion Board** | 30-pin ESP32 Screw/Pin Terminal Expansion Shield | 1 | ~$2.00 (`50k`) |
| **Actuators** | Micro Servo SG90 9g 180-deg (`4.8V-5V`, `1.8 kg·cm`, `600 deg/s`) | 4 | ~$4.80 (`120k`) |
| **4-DOF Arm Kit** | Off-the-shelf laser-cut wooden 4-DOF manipulator kit | 1 | ~$2.80 (`70k`) |
| **Camera Mount** | Off-the-shelf phone stand | 1 | ~$0.40 (`10k`) |
| **Vision Sensor** | Existing iOS/Android smartphone running **IP Camera Lite** | 1 | $0 |
| **Total** | | | **~$12.60 (`~315k VND`)** |

---

## 🔌 Hardware Wiring, Camera & Workspace

> [!CAUTION]
> **Electrical safety.** Never power the 4x SG90 servos from the ESP32 `3V3` pin or a weak USB port. Multi-servo stall currents will brown-out and reset the ESP32.
>
> Power the expansion board's servo rail from a dedicated external **5V supply rated for the combined servo stall current** (not in the Bill of Materials; use one you already own), and connect a **common GND** between that supply and the ESP32 `GND`.

### 1. ESP32 Pinout & LEDC PWM Mapping

All joints use `50 Hz`, 14-bit, **`500–2500 us`** LEDC PWM.

> [!TIP]
> Dải xung này **đổi được**. Nếu servo của bạn chỉ nhận dải hẹp hơn (rất nhiều SG90 clone chỉ ăn
> **`1000–2000 us`**), đừng cấp nguồn vội — xem mục **“Đổi dải xung PWM”** trong
> *Configuration Cheat-Sheet* ở cuối README trước.

| Signal / Joint | GPIO | LEDC Channel | Range (deg) | Home (deg) |
| :-- | :-- | :-- | :-: | :-: |
| **Joint 0 (Base)** | `GPIO_NUM_14` | `LEDC_CHANNEL_0` | `[0, 140]` | `70` |
| **Joint 1 (Shoulder)** | `GPIO_NUM_27` | `LEDC_CHANNEL_1` | `[40, 100]` | `40` |
| **Joint 2 (Elbow)** | `GPIO_NUM_26` | `LEDC_CHANNEL_2` | `[115, 165]` | `120` |
| **Joint 3 (Gripper)** | `GPIO_NUM_25` | `LEDC_CHANNEL_3` | `[5, 20]` | `5` |
| **Status LED** | `GPIO_NUM_2` | Onboard blue LED (ON = Active, 5 Hz = WDT Hold) | — | — |
| **Host Serial Link** | `UART_NUM_0` | USB-UART (`115200 baud`, 8N1) | — | — |

### 2. Smartphone IP Camera & Tabletop Arena

**📷 IP camera only (no USB webcams).**
Local `/dev/video*` cameras are intentionally rejected by schema validation. Install **IP Camera Lite** (iOS) or an equivalent HTTP/RTSP streamer, connect the phone and laptop to the same Wi-Fi LAN, and set the stream to **`352x288` @ `25 fps`**.

**⚙️ Single source of truth config.**
Set the stream URL once in `src/vla_arm_nodes/config/robot_config.json`:

```json
"camera": {
  "source": "http://192.168.3.102:8081"
}
```

> [!NOTE]
> `192.168.3.102` là **IP mẫu của tác giả**. Hãy thay bằng IP điện thoại của bạn
> (xem trong app IP Camera Lite). Không cần sửa `Makefile`, `Dockerfile` hay `docker-compose*.yml`
> — mọi lệnh `make` đều đọc lại file JSON này.

All commands (`make test-hw`, `make calib`, `make collect`, `make deploy`) read this file automatically, with zero CLI flags.

**🧪 Benchmark task arena.**
Place the wooden arm on a DIY cardboard base framed with black electrical tape. Angle the phone stand slightly downward so it sees both the gripper and the target zone without occlusion.

> 🎯 **Task:** pick up a plastic bottle cap and place it onto a small red target square.

---

## 🔧 Lắp ráp cánh tay

> [!IMPORTANT]
> **Đây là bước quan trọng nhất của cả dự án.** Gắn lệch góc thì khớp sẽ bị kẹt hoặc không đủ tầm với, servo SG90 dễ cháy hoặc gãy bánh răng, và dữ liệu thu sau đó không còn dùng được khi lắp lại.
>
> **Nguyên tắc:** cho servo quay tới góc yêu cầu **trước**, rồi mới gắn trục quay (horn) và phần gỗ vào. **Mọi bước trong mục này đều bắt buộc.**

### ✅ Chuẩn bị

1. Đã nạp firmware và chạy `make hw-prep`, `make test-hw` (xem [Quickstart](#-quickstart)).
2. Đã nối 4 servo đúng chân và cấp **nguồn 5V ngoài, chung GND** (xem [Wiring](#-hardware-wiring-camera--workspace)).
3. **Chưa** gắn horn hay thanh nối vào đầu trục servo.
4. Thực hiện các bước bên dưới trước khi lắp ráp cố định horn vào servo, thực hiện từng servo độc lập theo từng giai đoạn lắp
5. chú ý đúng khớp, đúng chiều, đúng chân GPIO trước khi thực hiện (quan trọng)
6. Chạy lệnh:

```bash
make calib
```

> [!CAUTION]
> * Nếu thấy `[WARN] Could not open serial port`, chương trình đang **chạy mô phỏng**, servo không quay thật. Thoát ra và sửa kết nối trước.
> * **Không bấm `[` `]` `H` `h` `v` `S` khi đang lắp.** Các phím này đổi giới hạn góc, vị trí Home hoặc lưu đè `robot_config.json`.
> * Bấm `r` sẽ đưa tay **về Home**. Chỉ thoát bằng `q` khi các khớp đã lắp chuẩn hình minh họa bên dưới.
> * Servo kêu rè, nóng lên hoặc khớp bị chặn: **ngắt nguồn servo ngay**.
> * Không dùng tay vặn ép trục servo.

### ⌨️ Phím điều khiển (mỗi lần bấm = 5°)

| Khớp | Tăng góc | Giảm góc | MIN | Home | MAX |
| :-- | :-: | :-: | :-: | :-: | :-: |
| **Base** | `a` | `d` | `0°` | `70°` | `140°` |
| **Shoulder** | `w` | `s` | `40°` | `40°` | `100°` |
| **Elbow** | `i` | `k` | `115°` | `120°` | `165°` |
| **Gripper** | `j` | `l` | `5°` | `5°` | `20°` |

Góc hiện tại hiển thị trên dòng trạng thái của terminal (chú ý đúng khớp và góc).

> Bấm `?` bất cứ lúc nào để in lại bảng phím đầy đủ.

<details>
<summary><b>👉 Ý nghĩa các phím khi dùng <code>make calib</code></b> (click to expand)</summary>
<br>

| Phím | Tác dụng | Ghi chú |
| :-: | :-- | :-- |
| `1` `2` `3` `4` | Chọn khớp đang làm việc | Mọi lệnh dưới đây chỉ tác động khớp đang chọn |
| `+` / `=` · `-` | Tăng / giảm `max_step_per_tick` của khớp (1°/tick) | Không vượt giới hạn vật lý `floor(600/fps)` |
| `[` · `]` | Ghi góc hiện tại làm `joint_min` · `joint_max` | Tự nới/kéo `home_pose` nếu nằm ngoài |
| `H` · `h` | Ghi góc hiện tại làm home **của một khớp** · **của cả 4 khớp** | |
| `c` | Benchmark FPS camera IP đang chạy (mặc định 3 s) | Xem `--benchmark-seconds` |
| `p` | In JSON config đang nháp (chưa lưu) | Kiểm tra trước khi ghi |
| `v` / `S` | **Validate + lưu** `robot_config.json` (atomic) | Hỏi xác nhận |
| `?` · `q` | In lại bảng phím · Thoát (không lưu) |

> [!WARNING]
> `[` `]` `H` `h` `+` `-` chỉ sửa **bản nháp**; bấm `v`/`S` mới ghi ra `robot_config.json`.
> Nếu bạn **nới rộng** `joint_min`/`joint_max` thì phải **re-flash firmware** (xem *Configuration Cheat-Sheet*).

</details>

**Chiều đúng khi tăng góc:**

* **Base:** xoay ngược chiều kim đồng hồ (nhìn từ trên xuống và từ sau ra trước).
* **Shoulder:** ngã ra trước, từ điểm giữa ra trước mũi.
* **Elbow:** ngã ra sau, từ giữa ra sau thân.
* **Gripper:** đóng lại (`5°` là mở, `20°` là đóng).

Nếu khớp chuyển động ngược với mô tả, khớp đó đang lắp sai hướng.

### 🔁 Quy trình cho mỗi khớp

1. Bấm phím để đưa servo tới **góc lắp** (ghi trên ảnh: "lắp tại đây").
2. Gắn horn sao cho tư thế cơ khí **giống ảnh nhất**, rồi mới vặn ốc cố định vào tâm servo.
3. Quay **từ từ** tới MIN và MAX, so với ảnh.
4. Lệch nhiều hoặc bị kẹt: đưa về góc lắp, tháo horn, căn chỉnh rồi gắn lại.

> [!NOTE]
> Horn chỉ ăn khớp theo từng răng nên có thể lệch vài độ. Hãy chọn răng gần đúng nhất.

Lắp theo thứ tự: **Base → Shoulder → Elbow → Gripper**.

---

### 1️⃣ Base: quan trọng nhất ⭐

**Lắp tại `70°` (MIDDLE)**, sau đó kiểm tra ở `0°` và `140°`. Base quyết định hướng của toàn bộ cánh tay.

<p align="center"><img src="docs/assembly/base.jpg" alt="Base ở 0, 70 và 140 độ" width="100%"></p>

- [ ] Ở `70°`, tay hướng đúng như ảnh giữa.
- [ ] Quay đủ `0° → 140°` mà không vướng, không căng dây.

### 2️⃣ Shoulder

**Lắp tại `40°` (MIN)**, kiểm tra tới `100°`.

<p align="center"><img src="docs/assembly/shoulder.jpg" alt="Shoulder ở 40 và 100 độ" width="100%"></p>

- [ ] Hai tư thế giống ảnh, không chạm đế.

### 3️⃣ Elbow

**Lắp tại `115°` (MIN)**, kiểm tra tới `165°`.

<p align="center"><img src="docs/assembly/elbow.jpg" alt="Elbow ở 115 và 165 độ" width="100%"></p>

- [ ] Hai tư thế giống ảnh, không chạm đế.

### 4️⃣ Gripper

**Lắp tại `5°` (MIN)**, kiểm tra tới `20°`.

<p align="center"><img src="docs/assembly/gripper.jpg" alt="Gripper ở 5 và 20 độ" width="100%"></p>

- [ ] Hàm kẹp giống ảnh ở cả hai góc, không cho kẹp đóng quá sát, chừa khoảng cách nhỏ hơn vật một tí (tránh gãy răng servo).

### 🏁 Kiểm tra cuối

- [ ] Lần lượt đưa từng khớp qua MIN và MAX khi đã lắp đủ: không kẹt, không rè.
- [ ] Thử cả khi các khớp khác ở MIN và MAX, vì có tư thế chỉ vướng khi kết hợp.
- [ ] Bấm `r` để về Home, rồi `q` để thoát.

---

## 🚀 Quickstart

All workflows run inside reproducible ROS 2 Humble containers (`service: vla_arm`, `ROS_DOMAIN_ID=42`, `ROS_LOCALHOST_ONLY=1`) through the `Makefile`.

```mermaid
flowchart LR
    S1["1️⃣ dev-check"] --> S2["2️⃣ flash + bring-up"] --> S3["3️⃣ collect + convert"] --> S4["4️⃣ overfit + train"] --> S5["5️⃣ deploy-check"]
```

### 1️⃣ Offline verification *(no hardware required)*

```bash
git clone https://github.com/lamlilac123/cheap_arm_act.git
cd cheap_arm_act

# Builds the container, compiles the ROS 2 pkg, runs ruff + mypy + 4-tier pytest
make dev-check
```

### 2️⃣ Firmware flash & hardware bring-up

> [!NOTE]
> **Cần PlatformIO** để flash — extension **PlatformIO IDE** của VS Code / Cursor đã kèm sẵn,
> không cần cài gì trên host.

```bash
# Flash the pure ESP-IDF/FreeRTOS firmware to the ESP32
(cd firmware && pio run -t upload)

# Check /dev/ttyUSB0 permissions and start the hardware overlay
make hw-prep

# Verify the CRC-8 serial link, IP camera stream and 4-servo motion
make test-hw

# Assembling the arm? Follow the "Lắp ráp cánh tay" section first

# Interactive 25 Hz calibration; saves joint bounds to robot_config.json
make calib
```

> [!NOTE]
> **Windows WSL 2 users:** run the command below in an **Administrator PowerShell** every time you re-plug the ESP32, so `/dev/ttyUSB0` appears in WSL 2.
>
> ```powershell
> usbipd attach --wsl --busid <BUSID>
> ```

### 3️⃣ Teleoperation & dataset pipeline

| Key | Action |
| :-: | :-- |
| `a` / `d` | Base `+5°` / `-5°` |
| `w` / `s` | Shoulder `+5°` / `-5°` |
| `i` / `k` | Elbow `+5°` / `-5°` |
| `j` / `l` | Gripper `+5°` / `-5°` |
| `Enter` / `Space` | Start / Stop episode recording (atomic `_staging/`) |
| `r` / `q` | Return to Home pose / Quit cleanly |

> [!IMPORTANT]
> **Luồng lưu episode** (2 prompt sau khi bấm dừng):
> 1. `Save this take to dataset_raw? [y/N]` → `y` mới chuyển từ `dataset_raw/_staging/` sang
>    `dataset_raw/take_XXX/`; `n` là **xoá sạch**.
> 2. `Type 1/2/3` → ghi vào `take_XXX/mode.txt`: `1 = standard` (làm đúng), `2 = recover`
>    (gỡ lỗi/cứu vật), `3 = dagger` (làm lại sau khi bị kẹt).
>
> `mode.txt` **quyết định stratified split** trong `make convert-trim`: mỗi mode được chia
> `80/10/10` riêng, nên hãy gán đúng — đừng để hết là `standard`.
> Phím `r` (homing) **bị vô hiệu khi đang ghi** để không làm hỏng episode.

```bash
# Record >= 12-15 bottle-cap pick-and-place episodes @ 25 Hz into dataset_raw/
make collect
```

<br>

Lấy gợi ý tự động **trước khi convert** (`max_idle_run`, `exec_chunk_steps`, `chunk_size`):

```bash
make recommend
```

Then open `src/vla_arm_nodes/config/robot_config.json` and set `control.chunk_size` and `control.max_idle_run` to the recommended values.

<br>
<br>

After adjusting `max_idle_run` and `chunk_size`, convert `dataset_raw/` into `lerobot_dataset/`:

```bash
# Convert to LeRobot v2.1 (Parquet + MP4 + train-only stats) and verify,
# cắt các đoạn đứng yên bên trong episode theo control.max_idle_run (JSON, hiện = 4 frame)
make convert-trim
```

> [!TIP]
> Recording at least `10` valid episodes enables a stratified `80% train / 10% val / 10% test` split. With fewer than `10` episodes it automatically falls back to `80% train / 20% val`.

### 4️⃣ Overfit sanity gate, training & deployment

## ☁️ Training on Kaggle (Recommended)

In a Kaggle notebook (**GPU T4/P100**):

1. Upload `step4_train_act.py` and your `lerobot_dataset/` (from `make convert-trim`) as a **Kaggle Dataset**.
2. Install the extra packages.
3. Run the sanity gate, then the full training run.

> `--config` is optional on Kaggle. Without it, the script falls back to values read from the dataset's `meta/info.json` (image size, joints, `fps`, `chunk_size`, `n_obs_steps`).

**Install extras** *(create a new cell and run the following command first)*:

```bash
!pip install onnxruntime onnxscript 
```
<br>

**Sanity gate first** (3 episodes; augmentation, dropout, weight decay, early stopping are turned off, target `ValMAE < 1.5`)
<details>
<summary><b>👉 Overfit-n training command (click to expand)</b></summary>
    
```bash
SCRIPT_PATH="/kaggle/input/step4_train_act.py"            # đổi thành đường dẫn đến script train của bạn
DATASET_DIR="/kaggle/input/datasets/lerobot_dataset"      # đổi thành đường dẫn đến lerobot_dataset của bạn
OVERFIT_N=3                                               # số episode dùng để test overfit (vd: 3)

python3 "$SCRIPT_PATH" \
  --dataset-dir "$DATASET_DIR" \
  --output-dir /kaggle/working/act_outputs_overfit \
  --visuals-dir /kaggle/working/runs/visuals_overfit \
  --onnx-out /kaggle/working/cheap_arm_act_overfit.onnx \
  --overfit-n "$OVERFIT_N" \
  --epochs 120 \
  --cache-in-ram
```
</details>

<br>

**Then the full training run**
<details>
<summary><b>👉 Full dataset training command (click to expand)</b></summary>
    
```bash
SCRIPT_PATH="/kaggle/input/step4_train_act.py"            # đổi thành đường dẫn đến script train của bạn
DATASET_DIR="/kaggle/input/datasets/lerobot_dataset"      # đổi thành đường dẫn đến lerobot_dataset của bạn
NEAR_K=11                                                 # đổi thành giá trị exec_chunk_steps được gợi ý

!python3 "$SCRIPT_PATH" \
  --dataset-dir "$DATASET_DIR" \
  --output-dir /kaggle/working/act_outputs \
  --onnx-out /kaggle/working/cheap_arm_act.onnx \
  --visuals-dir /kaggle/working/runs/visuals \
  --cache-in-ram \
  --epochs 55 \
  --batch-size 64 \
  --freeze-backbone-epochs 3 \
  --dropout 0.20 \
  --token-dropout 0.08 \
  --drop-path 0.08 \
  --weight-decay 0.03 \
  --state-noise-std 0.03 \
  --jitter-frac 0.01 \
  --cutout-prob 0.20 \
  --kl-weight 1.0 \
  --kl-warmup-epochs 12 \
  --kl-free-bits 0.02 \
  --horizon-decay 0.05 \
  --vel-weight 0.05 \
  --near-k "$NEAR_K" \
  --best-metric val_mae_near \
  --min-epochs 18 \
  --log-every 1 \
  --viz-every 5 \
  --save-every 5
```
  
</details>
<br>

<details>
<summary><b>📋 All training flags</b> (click to expand)</summary>
<br>

*Default* = giá trị thật trong `argparse`; `a` / `b` = khi `--overfit-n > 0` / khi train full.
*Current Run* = bộ tham số của model trong repo (`make train` dùng đúng bộ này).

**① I/O & lịch train**

| Flag | Default | Current Run | Meaning |
| :--- | :--- | :--- | :--- |
| `--config` | auto (`VLA_ARM_CONFIG_PATH` → repo JSON) | – | Path to `robot_config.json`; on Kaggle without it, falls back to `lerobot_dataset/meta/info.json` |
| `--dataset-dir` | `control.lerobot_dataset_dir` (`lerobot_dataset`) | `.../trim4-full/lerobot_dataset` | Path to converted LeRobot dataset directory |
| `--output-dir` | `act_outputs` | `/kaggle/working/act_outputs_trim4_34k` | Output folder for checkpoints, stats, and logs |
| `--onnx-out` | `control.model_path` (`src/vla_arm_nodes/models/cheap_arm_act.onnx`) | `/kaggle/working/cheap_arm_act_trim4_34k.onnx` | Output path for exported ONNX model |
| `--visuals-dir` | `runs/visuals` | `/kaggle/working/runs/visuals_trim4_34k` | Output folder for learning curves and trajectory plots |
| `--cache-in-ram` | off | on | Preload all frames into a single contiguous `uint8` RAM buffer |
| `--epochs` | `240` / `60` | `55` | Total number of training epochs |
| `--batch-size` | `16` / auto (`64` if VRAM ≥ 7.5 GB, else `32`; `32` on CPU) | `64` | Mini-batch size |
| `--lr` | `2e-4` | `2e-4` | Base learning rate for Transformer head |
| `--backbone-lr-scale` | `0.1` | `0.1` | LR multiplier for MobileNetV3-Small backbone |
| `--warmup-frac` | `0.05` | `0.05` | Fraction of total steps used for LR warmup |
| `--freeze-backbone-epochs` | `0` (always `0` in overfit) | `3` | Freeze entire backbone for the first N epochs |
| `--train-stride` | `1` | `1` | Frame sampling stride for training windows |
| `--overfit-n` | `0` (full run) | – | Overfit sanity gate on N fixed episodes (`make overfit` = `3`) |
| `--seed` | `42` | `42` | Random seed for reproducibility |

**② Regularization & augmentation**

| Flag | Default | Current Run | Meaning |
| :--- | :--- | :--- | :--- |
| `--dropout` | `0.0` / `0.25` | `0.20` | Transformer dropout probability |
| `--token-dropout` | `0.0` / `0.10` | `0.08` | Spatial visual token dropout during training |
| `--drop-path` | `0.0` / `0.10` | `0.08` | Stochastic depth drop probability |
| `--weight-decay` | `0.0` / `0.05` | `0.03` | AdamW weight decay (excludes bias/norm/embed/pos) |
| `--state-noise-std` | `0.02` (forced `0` in overfit) | `0.03` | Gaussian noise added to normalized `observation.state` |
| `--jitter-frac` | `0.02` | `0.01` | Color/visual jitter augmentation fraction |
| `--cutout-prob` | `0.25` | `0.20` | Probability of GPU micro-cutout augmentation |
| `--kl-weight` | `1.0` / `10.0` | `1.0` | Target CVAE KL divergence weight |
| `--kl-warmup-epochs` | `10` / `5` | `12` | Epochs to linearly warm up KL weight |
| `--kl-free-bits` | `0.0` | `0.02` | Minimum KL divergence per latent dimension (free bits) |
| `--horizon-decay` | `0.0` | `0.05` | Exponential decay weighting for L1 loss across action chunk |
| `--vel-weight` | `0.25` | `0.05` | Velocity L1 smoothness loss weight |
| `--freeze-backbone-stages` | `0` (always `0` in overfit) | – | Freeze the first N MobileNetV3 stages |
| `--cpu-aug` | off | – | Run augmentation on CPU instead of the GPU |
| `--no-bn-recalib` | off | – | Skip the post-training BatchNorm recalibration pass |

**③ Metrics, checkpoints & resume**

| Flag | Default | Current Run | Meaning |
| :--- | :--- | :--- | :--- |
| `--near-k` | `5` | `11` | Number of leading chunk steps used to compute `val_mae_near` |
| `--best-metric` | `val_mae` | `val_mae_near` | Metric used to select `best.pt` (`val_mae`, `val_mae_step0`, `val_mae_near`, `val_rmse`) |
| `--ema-decay` | `0.995` | `0.995` | Exponential moving average decay for shadow weights |
| `--eval-source` | `both` | `both` | Which weights to evaluate: `both`, `ema`, or `raw` |
| `--patience` | `15` (forced `0` in overfit) | `15` | Early stopping patience in epochs (`0` disables) |
| `--min-epochs` | `10` | `18` | Minimum epochs before early stopping can trigger |
| `--max-minutes` | `0.0` (no limit) | – | Wall-clock budget in minutes; `0` disables |
| `--val-every` | `1` | `1` | Run validation every N epochs |
| `--log-every` | `5` | `1` | Print training log line every N epochs |
| `--viz-every` | `10` | `5` | Save trajectory/curve plots every N epochs |
| `--viz-samples` | `2` | `2` | Number of validation episodes plotted per visual |
| `--viz-min-gap` | `3` | `3` | Minimum frame gap between plotted chunk steps |
| `--save-every` | `10` | `5` | Save resumable `last.pt` checkpoint every N epochs |
| `--num-workers` | auto (RAM-aware) | – | DataLoader worker count |
| `--compile` | off | – | `torch.compile` the policy (slower first epoch) |
| `--resume` | – | – | Resume from a `last.pt` / `best.pt` checkpoint |
| `--extra-epochs` | `0` | – | Add N more epochs on top of the checkpoint's schedule |
| `--reset-optimizer` / `--reset-lr` / `--reset-patience` | off | – | Resume controls: drop optimizer state / LR schedule / early-stop counter |

</details>
<br>
<br>

---

## 💻 Local Training 

> [!IMPORTANT]
> **Chạy `make install-train` trước**, nếu không sẽ báo `ModuleNotFoundError: torch`.
> Lệnh này cài PyTorch (CPU wheel) + `onnxscript` **trong container** (không đụng host), chỉ cần 1 lần.

```bash
# Cài PyTorch (CPU) + onnxscript trong container — chỉ cần 1 lần
make install-train

# Gate 2: overfit 3 fixed episodes (must reach ValMAE < 1.5 deg)
make overfit

# Full AMP + EMA training -> exports a self-contained cheap_arm_act.onnx
make train
```

> [!TIP]
> CPU train **rất chậm** (`make overfit` vài chục phút). Có GPU NVIDIA? Dùng `make up-gpu` rồi cài
> torch bản CUDA (sửa `requirements-local_train.txt` bỏ `--extra-index-url .../whl/cpu`) — hoặc nhanh nhất
> là train trên **Kaggle** như mục trên.

---

### 🚢 Deploy

After training, download `cheap_arm_act.onnx` from Kaggle, place it at `src/vla_arm_nodes/models/cheap_arm_act.onnx`

Then clean & build to make sure that .onnx file is available
```bash
make clean && make build
```

<br>
Finally, verify and deploy your model (making sure that your hardwares are attached)

```bash
# Gates 3 & 5: verify ONNX metadata and p95 <= 100 ms, then launch the 25 Hz control loop
make deploy-check
```

#### 🎥 Phím & ghi hình khi deploy

| Phím | Tác dụng |
| :-: | :-- |
| `r` | **Về Home an toàn**: hãm dần về `home_pose`, giữ `home_settle_s` (mặc định `1.0 s`) rồi mới quay lại policy. Bấm lại `r` để gia hạn. Debounce `0.35 s`. Kết quả inference đang bay sẽ **bị huỷ** để không giật tay. |
| `Ctrl+C` | Dừng node, đẩy nốt frame video còn trong hàng đợi rồi mới thoát (drain tối đa `0.45 s`). |

**Ghi hình tự động:** phiên chạy thật tự ghi ra `act_outputs/deploy_videos/deploy_<timestamp>.mp4`
+ sidecar `.json` (fps, dropped frames, số lần HOLD/home). Ghi **bất đồng bộ** nên không rớt nhịp 25 Hz.

<details>
<summary><b>👉 Tuỳ chỉnh ghi hình (ROS 2 param)</b> (click to expand)</summary>
<br>

| Param (node `vla_inference_node`) | Default | Ý nghĩa |
| :-- | :-- | :-- |
| `record_video` | `true` khi chạy thật | Bật/tắt ghi video |
| `video_dir` | `act_outputs/deploy_videos` | Thư mục đầu ra |
| `video_overlay` | `true` | Vẽ overlay (góc khớp, latency, mode) lên frame |

```bash
# Tắt ghi hình giữa phiên (ví dụ khi benchmark)
ros2 param set /vla_inference_node record_video false
```

> Ổ đĩa còn **< 50 MB trống** → ghi hình tự dừng.

</details>

---

## 🧰 Make Targets Reference

Toàn bộ workflow chạy qua `make` (không cần nhớ lệnh `docker compose` nào).
Gõ **`make help`** để xem danh sách target ngay trong terminal — bảng dưới đây chỉ để tra cứu.

<details>
<summary><b>👉 Danh sách 29 make target</b> (click to expand)</summary>
<br>

Cột **HW** = có cần ESP32 + camera thật không.

| Target | Việc nó làm | HW |
| :-- | :-- | :-: |
| `make help` | Liệt kê mọi target (mặc định) | – |
| `make up` · `make down` | Bật / tắt container dev offline | – |
| `make up-hw` · `make hw-prep` | Bật container **có ESP32 + host network** (kiểm tra `/dev/ttyUSB0`, quyền `dialout`) | 🔌 |
| `make up-gpu` | Bật container có NVIDIA GPU overlay (train local) | – |
| `make shell` | Bash trong container | – |
| `make build` · `make clean` | `colcon build` gói ROS 2 · xoá `build/ install/ log/` + cache test | – |
| `make compose-check` | Validate 3 file compose | – |
| `make lint` · `make format` | `ruff check` + `ruff format --check` · tự sửa format | – |
| `make typecheck` | `mypy` trên `src/` + `scripts/` | – |
| `make test` | 4-tier pytest + coverage ≥ 75 % | – |
| `make ci` | compose-check + lint + typecheck + test | – |
| `make dev-check` | **Gate 1**: up + build + ci (offline, không cần phần cứng) | – |
| `make ensure-hw` | Tự bật overlay phần cứng nếu chưa có | 🔌 |
| `make test-hw` | **Gate 2a**: CRC-8 serial + 4 servo + camera FPS | 🔌 |
| `make calib` | **Gate 2b**: calib 25 Hz tương tác, lưu `robot_config.json` | 🔌 |
| `make collect` | Teleop + thu episode vào `dataset_raw/` | 🔌 |
| `make recommend` | Phân tích `dataset_raw/`, gợi ý `chunk_size` / `exec_chunk_steps` / `max_idle_run` | – |
| `make convert-trim` | Raw → LeRobot v2.1 + trim idle + `--verify` | – |
| `make verify-data` | Chỉ chạy lại audit dataset (`--verify-only`) | – |
| `make install-train` | Cài torch (CPU) + onnxscript trong container | – |
| `make overfit` | **Gate 2c**: overfit 3 episode (`ValMAE < 1.5°`) | – |
| `make train` | Train full AMP + EMA → `cheap_arm_act.onnx` | – |
| `make test-policy` | **Gate 3**: ONNX metadata + zero-alloc + p95 ≤ 100 ms | – |
| `make deploy` | Chạy vòng điều khiển tự chủ 25 Hz | 🔌 |
| `make deploy-check` | **Gate 5**: `test-policy` rồi `deploy` | 🔌 |

</details>

> [!TIP]
> Port serial khác? `SERIAL_PORT=/dev/ttyACM0 make test-hw` — dùng **cùng giá trị** cho mọi lệnh trong phiên.

---

## 🛠️ Configuration Cheat-Sheet

Almost everything lives in **one file**: `src/vla_arm_nodes/config/robot_config.json`. Edit it, then simply re-run the `make` command. No CLI flags and no container restart are needed.

| I want to change... | Edit `robot_config.json` | Then |
| :-- | :-- | :-- |
| Smartphone IP camera URL | `camera.source` | `make test-hw` |
| Joint limits / home pose / step size / key map | `arm.joint_min`, `arm.joint_max`, `arm.home_pose`, `arm.max_step_per_tick`, `arm.key_map` (or run `make calib`) | `make test-hw` |
| ACT action horizon | `control.chunk_size` — **giá trị trong `robot_config.json` (hiện `18` = 0.72 s at 25 Hz)**; `make recommend` gợi ý số này | re-convert (`make convert-trim`), **retrain**, `make test-policy` |
| Actions executed per chunk (`n_action_steps`) | `control.exec_chunk_steps` — trong `robot_config.json` (hiện `11` = 0.44 s); bắt buộc `max_idle_run < exec_chunk_steps < chunk_size` | `make test-policy` (inference-time only, **no retrain**) |
| ONNX location / provider | `control.model_path`, `control.device` | `make test-policy` |
| ROS topic / dataset folders | `control.ros_topic`, `control.dataset_raw_dir`, `control.lerobot_dataset_dir` | `make collect` |

**Serial port:** the hardware overlay mounts exactly one device and exports it as `VLA_ARM_SERIAL_PORT`, which takes priority over `serial.port` in the JSON. Pick the device with `SERIAL_PORT`, for example `SERIAL_PORT=/dev/ttyACM0 make test-hw` (use the same value for every command in a session).

**Changing `chunk_size`:** the horizon is baked into the trained model, so after editing it you must rebuild the dataset and retrain:

```bash
make convert-trim                        # rebuild + audit (episodes shorter than chunk_size + n_obs_steps are skipped)
make overfit && make train && make test-policy
```

The value is stored in `lerobot_dataset/meta/info.json`, so a Kaggle run without `--config` trains with the same horizon automatically.

> [!NOTE]
> Default trong `config_schema.py` (vd. `chunk_size = 15`) chỉ là fallback generic; **SSOT luôn là
> `robot_config.json`** — mọi lệnh `make` đọc file này trước.

<details>
<summary><b>🔧 Tuỳ chỉnh <code>firmware/main.cpp</code></b> (mở khi phần cứng của bạn khác mặc định)</summary>
<br>

**Chỉ có `firmware/main.cpp` là cần sửa tay, và chỉ khi:**

1. **Wiring của bạn khác** bảng GPIO phía trên → sửa `SERVO_GPIOS` / `PWM_MIN_US` / `PWM_MAX_US`.
2. **Bạn nới rộng giới hạn khớp** → sửa `HOME_ANGLES` / `JOINT_MIN` / `JOINT_MAX` cho khớp `robot_config.json` (xem callout dưới).
3. **Servo của bạn nhận dải xung khác** (vd. `1000–2000 us` thay vì `500–2500 us`) → sửa `PWM_MIN_US` / `PWM_MAX_US` **và** `arm.pwm_min_us` / `arm.pwm_max_us` (xem callout dưới).

> [!IMPORTANT]
> **Firmware clamp cứng ở `HOME_ANGLES` / `JOINT_MIN` / `JOINT_MAX` (compile-time), không đọc JSON.**
> Hiện tại 3 mảng này **giống hệt** `robot_config.json` (`{70,40,120,5}` / `{0,40,115,5}` / `{140,100,165,20}`)
> và **tier-3 test assert hai bên bằng nhau** (`test_protocol_and_config_constants_match_firmware_main_cpp`).
>
> Vì vậy nếu bạn chạy `make calib` rồi lưu giới hạn **rộng hơn** envelope này:
> * Host vẫn gửi được góc mới, nhưng **MCU sẽ clamp về envelope cũ** → bạn mất phần vừa nới.
> * Muốn nới thật: sửa 3 mảng trong `firmware/main.cpp` → `(cd firmware && pio run -t upload)` → chạy lại test.
>
> Nếu chỉ **thu hẹp** giới hạn (an toàn hơn), host đã clamp đủ và **không cần** nạp lại firmware.

**Đổi dải xung PWM (servo của bạn khác chuẩn SG90).**

> [!CAUTION]
> **Đổi dải xung PWM khi servo không nhận `500–2500 us`** (ví dụ SG90 clone chỉ ăn `1000–2000 us`).
>
> Firmware map **tuyến tính** góc lệnh `0–180°` → xung `[PWM_MIN_US, PWM_MAX_US]`. Nếu servo thật chỉ
> nhận `1000–2000 us` mà bạn vẫn để `500–2500 us`, lệnh `0°` / `180°` sẽ phát xung **ngoài dải servo chịu
> được** → servo kêu rè, nóng, kẹt cứng hoặc gãy bánh răng ngay từ lần `make test-hw` đầu tiên.
>
> **Cách sửa** (làm khi **chưa gắn horn / chưa lắp tay**):
> 1. `firmware/main.cpp`: `constexpr uint32_t PWM_MIN_US = 1000;` và `PWM_MAX_US = 2000;`
> 2. Sửa **cùng giá trị** trong `src/vla_arm_nodes/config/robot_config.json` → `arm.pwm_min_us`,
>    `arm.pwm_max_us` (schema bắt `400 ≤ min < max ≤ 2600`, sai là host báo lỗi ngay).
> 3. `(cd firmware && pio run -t upload)` → chạy lại `make test-hw`, rồi `make calib`.
>
> Không chắc dải xung của servo? Xem datasheet, hoặc thử **an toàn nhất là `1000–2000 us`** trước.
> Nếu servo thật **rộng hơn** dải bạn chọn, tay sẽ không đi hết tầm vật lý → chạy lại `make calib`
> để đặt lại `joint_min` / `joint_max`.

> [!NOTE]
> `arm.pwm_min_us`, `arm.pwm_max_us`, `arm.pwm_freq_hz` and `serial.mcu_watchdog_timeout_ms` are validated on the host but are **not sent to the ESP32**: the firmware has its own compile-time constants.
> ⇒ Dải xung phải sửa **ở cả hai nơi** cho khớp nhau: **firmware quyết định xung thật**, còn JSON để host
> validate và để `make calib` / tài liệu của bạn nhất quán.

</details>

---

## 🎛️ Control Design

> **Commanded angle as state · rate limiting · soft gripper pads**

SG90 hobby servos **do not report their angle back**, so the system never observes the true joint position. Two design choices keep the training data consistent anyway.

### 1. `state(t)` = the last commanded angle (`action(t-1)`)

The state fed to the policy is the previous command, not a measurement. This is only a faithful proxy if the servo can reach what was commanded within one control tick, so the command is **rate-limited per tick** (`max_step`).

```mermaid
flowchart LR
    A["SG90 speed<br/>600 deg/s"] --> B["Max motion per 40 ms tick<br/>= 24 deg (ceiling)"]
    B --> C["Default max_step<br/>[10, 10, 10, 10] deg<br/>= 24 x safety factor 0.41666"]
    C --> D["Servo finishes before next tick<br/>command(t-1) ≈ actual position ✅"]
```

* SG90 speed is about `60 deg / 0.1 s` (`600 deg/s`), i.e. up to `24 deg` per `40 ms` tick at 25 Hz.
* The default per-tick limits `[10, 10, 10, 10]` deg equal `24 deg x velocity_safety_factor` (`0.41666`), i.e. deliberately **well below the `24 deg` ceiling**, leaving margin for load and voltage sag.
* The **same limits** apply during teleoperation (data collection) and autonomous deployment, so recorded `action`/`state` pairs match what the policy can produce at run time.

### 2. Soft pads on the gripper jaws

When the gripper closes on an object, the servo is blocked and cannot reach the commanded angle. The commanded value (our "state") then drifts away from the real angle and the servo stalls hard against the object.

Gluing a compliant layer (foam, sponge or rubber) onto the jaw faces lets the jaws keep closing slightly while the pad compresses. This:

* keeps the commanded angle close to the real one,
* reduces stall current,
* avoids a large action/state mismatch exactly during the grasp.

It reduces the mismatch rather than removing it, so **keep the pads' thickness consistent between data collection and deployment**.

> [!IMPORTANT]
> **Values to tune after calibration.** The joint range, home pose and per-tick `max_step` in this README are **defaults for my arm**.
>
> Run `make calib` on your own arm and edit `robot_config.json` accordingly. Calibration saves the joint bounds, while `max_step` is yours to choose from the servo speed above (keep it below `servo_speed x tick_period x velocity_safety_factor`).
>
> Do this **before** collecting data, so every episode is recorded under the final limits. These values are read by the host-side nodes; the Kaggle training script does not use them.

---

## 📜 Interface Contracts

### Binary Serial Wire Protocol

`protocol.py` ⇄ `firmware/main.cpp`

**Frame (6 bytes)**

| Byte 0 | Byte 1 | Byte 2 | Byte 3 | Byte 4 | Byte 5 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `0xAA` | `s0` | `s1` | `s2` | `s3` | `crc8` |
| header | joint 0 | joint 1 | joint 2 | joint 3 | checksum |

* `s_i` is a `uint8` clamped to `[0, 180]`.
* `crc8`: polynomial `0x07`, init `0x00`, MSB-first, computed over all 5 preceding bytes `[0xAA, s0, s1, s2, s3]`.

**Golden test vectors** (verified by `protocol.py` and `firmware/main.cpp`)

| Pose | Angles | Frame |
| :-- | :-- | :-- |
| Home | `[90, 90, 90, 0]` | `AA 5A 5A 5A 00 63` |
| Zeros | `[0, 0, 0, 0]` | `AA 00 00 00 00 2E` |
| Max | `[180, 180, 180, 180]` | `AA B4 B4 B4 B4 B1` |

### ONNX Tensor Contract

`step4_train_act.py` ⇄ `policy_runner.py`

| Tensor | Name | Dtype | Shape | Normalization |
| :-- | :-- | :-- | :-- | :-- |
| **Input 0** | `observation.images.main` | `float32` | `[B, 1, 3, 288, 352]` | RGB ImageNet `(x/255 - mean) / std` |
| **Input 1** | `observation.state` | `float32` | `[B, 1, 4]` | `(deg - state_mean) / max(state_std, 1e-6)` |
| **Output 0** | `action` | `float32` | `[B, chunk_size, 4]` — `chunk_size = 18` với config hiện tại | `pred * action_std + action_mean` (deg) |

---

## ✅ Acceptance Gates & Benchmarks

| Gate | Target Metric | Verification | Status |
| :-- | :-- | :-- | :-: |
| **1 · Offline CI** | `ruff` + `mypy` + 4-tier `pytest`/`Hypothesis` 100% pass offline | `make dev-check` | ✅ **Passed** |
| **2 · Bring-Up & Overfit-N** | Safe calibrated servo range; 3-episode overfit `ValMAE < 1.5 deg` | `make test-hw` · `make calib` · `make overfit` | ✅ **Passed** *(HIL / Sim)* |
| **3 · Real-Time Latency** | Control loop `25.0 Hz` (`40.0 ms`); ONNX CPU `p95 <= 100.0 ms` (async, delay-compensated) | `make test-policy` | ✅ **Passed** *(`~25 ms`)* |
| **4 · Fail-Safe Resilience** | Safe `hold_position()` in `<= 500 ms` (MCU) / `<= 1200 ms` (Host) | Fault-injection suite & unplug test | ✅ **Passed** |
| **5 · End-to-End Task** | Autonomous bottle-cap pick-and-place `>= 80%` (`>= 8/10` trials) | `make deploy-check` | ✅ **Passed** |

---

## 🗂️ Repository Structure

```text
cheap_arm_act/
├── README.md                    # Hướng dẫn cộng đồng + kiến trúc (bilingual EN/VI)
├── Makefile                     # Zero-flag workflow automation (29 target, xem `make help`)
├── Dockerfile                   # Multi-stage ROS 2 Humble (base → dev / builder → runtime)
├── docker-compose.yml           # Offline dev & CI stack (service: vla_arm)
├── docker-compose.hw.yml        # Hardware overlay (/dev/ttyUSB0, host network cho IP camera)
├── docker-compose.gpu.yml       # Optional NVIDIA GPU overlay
├── requirements.txt             # Deps runtime + test (pinned)
├── requirements-local_train.txt # Thêm torch CPU + onnxscript cho train local
├── pyproject.toml               # pytest/coverage/ruff config
├── project_blueprint.txt        # SSOT thiết kế — chỉ dành cho maintainer
├── .github/workflows/ci.yml     # GitHub Actions: compose-check + ruff + mypy + 4-tier pytest
│
├── docs/                        # Ảnh/GIF cho README
│   ├── demo.gif                 #   demo chạy thật
│   └── assembly/*.jpg           #   ảnh minh họa lắp ráp (base/shoulder/elbow/gripper)
│
├── firmware/                    # Pure ESP-IDF / FreeRTOS ESP32 firmware
│   ├── platformio.ini           #   board esp32dev, framework espidf
│   ├── sdkconfig.esp32dev       #   ESP-IDF config được track để tái lập build
│   ├── main.cpp                 #   LEDC PWM + CRC-8 parser + watchdog
│   └── CMakeLists.txt, src/
│
├── scripts/                     # Toàn bộ pipeline (chạy trong container)
│   ├── step1_test_hardware.py   #   Gate 2a: serial + servo + camera
│   ├── step2_calib_hardware.py  #   Gate 2b: calib tương tác 25 Hz
│   ├── step3_0_analyze_raw_data.py #  `make recommend`
│   ├── step3_convert_lerobot.py #   LeRobot v2.1 + train-only stats + audit
│   ├── step4_train_act.py       #   ACT training + export ONNX
│   └── step5_test_policy.py     #   Gate 3: ONNX promotion gate
│
└── src/vla_arm_nodes/           # ROS 2 package (ament_python)
    ├── config/robot_config.json #   ⭐ Single Source of Truth
    ├── models/                  #   đặt cheap_arm_act.onnx ở đây (không commit)
    ├── launch/                  #   collect.launch.py, deploy.launch.py
    ├── vla_arm_nodes/           #   hexagonal core + 3 node ROS 2
    │   ├── config_schema.py     #     Pydantic schema (zero rclpy)
    │   ├── protocol.py          #     CRC-8 wire protocol
    │   ├── arm_controller.py    #     velocity/bounds clamp
    │   ├── policy_runner.py     #     ONNX Runtime zero-alloc
    │   ├── ports.py, adapters.py#     hexagonal ports & adapters
    │   └── *_node.py            #     data_collector / mcu_writer / vla_inference
    └── test/                    #   4-tier offline tests (tier1-4)
```

> [!NOTE]
> Thư mục **không** có trong git (đã `.gitignore`): `dataset_raw/`, `lerobot_dataset/`,
> `act_outputs/`, `runs/`, `build/`, `install/`, `log/`, `*.onnx`, `*.pt`.

---

## 🩺 Troubleshooting / FAQ

| Triệu chứng | Nguyên nhân & cách sửa |
| :-- | :-- |
| `[WARN] Could not open serial port` | Đang chạy **mô phỏng**, servo không quay thật. Kiểm tra `make hw-prep`, đúng port (`SERIAL_PORT=/dev/ttyACM0 make test-hw`), quyền: `sudo usermod -aG dialout $USER` rồi logout/login |
| WSL 2 không thấy `/dev/ttyUSB0` | Mỗi lần cắm lại ESP32, chạy trong **PowerShell Administrator**: `usbipd attach --wsl --busid <BUSID>` |
| Camera không mở / frame quá cũ | Sai URL trong **IP Camera Lite**, khác LAN, hoặc không đúng `352x288 @ 25 fps`. Schema **từ chối** `/dev/video*` — chỉ dùng IP camera |
| `pytest` báo coverage < 75 % | Bạn đang chạy pytest **trên host** (thiếu `rclpy` nên 13 test ROS bị skip). Chạy trong container: `make test` / `make dev-check` |
| `make test-policy` fail Gate 4 (p95) | Tăng `control.intra_op_num_threads`, đóng app nặng, đặt `control.device = "cpu"`. Ngưỡng là **100 ms** |
| `ONNX model not found` | Chưa đặt model: copy `cheap_arm_act.onnx` vào `src/vla_arm_nodes/models/` rồi `make clean && make build` |
| `ModuleNotFoundError: torch` | Train local cần `make install-train` (cài **trong container**) |
| `make overfit` không đạt `ValMAE < 1.5°` | Dataset quá ít/trùng lặp, hoặc `chunk_size` quá lớn so với episode ngắn. Thu thêm episode, chạy `make recommend` |
| Servo rè / nóng / gãy răng | Sai **dải xung PWM** (thử `1000–2000 us`), thiếu **nguồn 5V ngoài + GND chung**, hoặc `max_step_per_tick` quá cao |
| `externally-managed-environment` khi `pip install` | Ubuntu 24.04 chặn pip hệ thống (PEP 668) — dùng `python3 -m venv` hoặc `pipx`, đừng `--break-system-packages` |

---

## 📚 Citation

Dùng dự án này cho bài báo / đồ án? Bấm **“Cite this repository”** ở sidebar GitHub (đọc từ `CITATION.cff`).
Phương pháp ACT là của [Zhao, Kumar & Levine — RSS 2023](https://arxiv.org/abs/2304.13705), hãy cite kèm bài gốc.

---

## 📄 License

Phát hành theo **Apache License 2.0** — xem [`LICENSE`](LICENSE).

**Bạn được tự do**: dùng cho mục đích cá nhân, học tập, nghiên cứu, **thương mại**; sửa, phân phối lại,
chia sẻ nguyên bản hoặc đã chỉnh sửa. **Điều kiện duy nhất**: giữ phần copyright + bản license,
ghi rõ nếu bạn đã sửa đổi (kèm bảo vệ patent cho người dùng). **Không có bất kỳ hạn chế nào** kiểu
“phi thương mại” hay “phải xin phép”.

> [!WARNING]
> **An toàn là trách nhiệm của bạn.** Đây là dự án giáo dục cho cánh tay servo tự chế;
> luôn cấp nguồn servo bằng nguồn 5 V riêng đủ dòng, giữ GND chung, và không để cánh tay
> chạy không giám sát gần người/vật dễ vỡ.

---

<div align="center">

**Built to make VLA robotics affordable and reproducible. ⭐ Star the repo if it helps you!**

</div>
