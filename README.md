<div align="center">

# 🦾 `cheap_arm_act`

### Học Vision-Language-Action (VLA) với chi phí **dưới 15 USD**

**Dự án nhập môn Vision-Language-Action và Action Chunking with Transformers (ACT)<br>
chi phí thấp, chất lượng kỹ thuật chuẩn production.**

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

[**Kiến trúc**](#-kiến-trúc-hệ-thống) ·
[**Linh kiện**](#-danh-mục-linh-kiện-dưới-15-usd) ·
[**Sơ đồ nối dây**](#-sơ-đồ-nối-dây-camera-và-khu-vực-làm-việc) ·
[**Lắp ráp**](#-lắp-ráp-cánh-tay) ·
[**Bắt đầu nhanh**](#-bắt-đầu-nhanh) ·
[**Makefile**](#-makefile) ·
[**Huấn luyện**](#-huấn-luyện-trên-kaggle-khuyến-nghị) ·
[**Giao tiếp & đặc tả**](#-giao-tiếp--đặc-tả) ·
[**Kiểm chứng & kết quả**](#-kiểm-chứng--kết-quả-acceptance-gates)

</div>

<p align="center"><img src="docs/demo.gif" alt="Video demo: cánh tay 4-DOF gắp và đặt vật tự hành bằng policy ACT" width="320"></p>

---

## ✨ Điểm nổi bật

Huấn luyện một policy visuomotor (từ ảnh ra hành động) end-to-end trên **GPU Kaggle miễn phí**, sau đó
triển khai trong vòng điều khiển ROS 2 ổn định ở **25 Hz** trên **CPU laptop thông thường**.

| | |
| :-- | :-- |
| 🧠 **Policy** | ACT: MobileNetV3-Small + CVAE + Transformer, xuất ra một file ONNX duy nhất, nhúng sẵn thống kê chuẩn hoá |
| ⏱️ **Thời gian thực** | Vòng lặp `25.0 Hz` (chu kỳ `40.0 ms`) · suy luận ONNX bất đồng bộ `~25 ms` trên CPU (ngưỡng: p95 `<= 100 ms`) |
| 🦾 **Robot** | Cánh tay 4 bậc tự do bằng gỗ cắt laser, servo SG90 |
| 🔌 **Đường truyền** | Giao thức nhị phân có CRC-8 tới vi điều khiển ESP32 thuần **ESP-IDF / FreeRTOS** |
| 👁️ **Thị giác** | Điện thoại chạy **IP Camera Lite** |
| 🛡️ **An toàn** | Bảo vệ hai lớp: host + watchdog trên MCU |

---

## 🏗️ Kiến trúc hệ thống

Hệ thống gồm ba pipeline: *(A)* thu thập dữ liệu, *(B)* chuyển đổi – huấn luyện – xuất model, *(C)* kiểm chứng và chạy tự hành.

### (A) Thu thập dữ liệu teleop · `make collect`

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

### (B) Chuyển đổi, huấn luyện và xuất model · `make recommend` → `make convert-trim` → `step4_train_act.py`

```mermaid
flowchart LR
    A[(dataset_raw/)] --> B["make recommend<br/>(gợi ý chunk_size,<br/>max_idle_run, exec_chunk_steps)"]
    B --> C["Sửa<br/>robot_config.json"]
    C --> D["make convert-trim<br/>(LeRobot v2.1 Parquet + MP4<br/>train-only stats, trim idle)"]
    D --> E["ACTPolicy (step4_train_act.py)<br/>Local / Kaggle<br/>MobileNetV3-Small + CVAE +<br/>Transformer · AMP + EMA"]
    E --> F["📦 cheap_arm_act.onnx<br/>single file,<br/>embedded stats"]
```

### (C) Triển khai thời gian thực trên thiết bị biên · `make deploy-check`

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

### 🧱 Nguyên tắc thiết kế

<table>
<tr>
<td width="33%" valign="top">

**🔷 Kiến trúc lục giác (hexagonal)**<br>
*(Ports & Adapters)*

Các module lõi (`config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`) **không import** `rclpy`, `serial`, `cv2.imshow` hay `torch`, nhờ đó kiểm thử hoàn toàn offline và cho kết quả **reproducible**.

</td>
<td width="33%" valign="top">

**🛡️ Bảo vệ hai lớp (Host & MCU)**<br>
*(Defense-in-depth)*

Host **và** MCU đều tự áp giới hạn và watchdog riêng, nên khi một phía gặp sự cố thì cánh tay vẫn ở trạng thái an toàn.

</td>
<td width="33%" valign="top">

**🎯 Đồng nhất giữa train và inference**

Thống kê chuẩn hoá (`state_mean/std`, `action_mean/std`) cùng kích thước và hệ màu ảnh đầu vào (`352x288`, `RGB`) chỉ tính trên tập train và được nhúng vào `metadata_props` của ONNX.

</td>
</tr>
</table>

| Lớp | Cơ chế bảo vệ |
| :-- | :-- |
| 🖥️ **Host** | Giới hạn tốc độ mỗi tick (`[10, 10, 10, 10]` deg/tick) · clamp theo không gian làm việc · loại bỏ `NaN`/`Inf` · thời gian chờ khởi động `3.0 s` · watchdog camera `1.2 s` / AI `1.0 s` (`hold_position()`) · heartbeat `150 ms` |
| 🔧 **MCU (ESP32)** | HAL thuần **ESP-IDF + FreeRTOS**, task được gắn cố định vào Core 1 · LEDC 14-bit (`50 Hz`, `500–2500 us`) · tự đồng bộ lại bằng cách trượt tìm header `0xAA` và kiểm tra CRC-8 · watchdog phần cứng `500 ms` **giữ nguyên duty cycle PWM hiện tại** (không nhảy về `0°`) và nháy `GPIO_NUM_2` ở `5 Hz` |

---

## 🧾 Danh mục linh kiện (dưới 15 USD)

| Linh kiện | Thông số | SL | Chi phí dự kiến (USD / VND) |
| :-- | :-- | :-: | --: |
| **Vi điều khiển** | ESP32 DevKit 30 chân (giao tiếp USB-UART) | 1 | ~$2.60 (`65k`) |
| **Board mở rộng** | Shield 30 chân cho ESP32 | 1 | ~$2.00 (`50k`) |
| **Servo** | Micro servo SG90 9g 180° (`4.8V-5V`, `1.8 kg·cm`, `600 deg/s`) | 4 | ~$4.80 (`120k`) |
| **Kit tay gắp** | Kit tay gắp gỗ cắt laser 4 bậc tự do bán sẵn | 1 | ~$2.80 (`70k`) |
| **Giá đỡ camera** | Giá đỡ điện thoại cố định | 1 | ~$0.40 (`10k`) |
| **Cảm biến thị giác** | Điện thoại iOS sẵn có, chạy **IP Camera Lite** | 1 | $0 |
| **Tổng** | | | **~$12.60 (`~315k VND`)** |

---

## 🔌 Sơ đồ nối dây, camera và khu vực làm việc

> [!CAUTION]
> **An toàn điện.** Không cấp nguồn cho 4 servo SG90 từ chân `3V3` của ESP32 hoặc từ cổng USB yếu.
> Dòng khởi động đồng thời của nhiều servo sẽ gây sụt áp và reset ESP32.
>
> Cấp nguồn cho rail servo của board mở rộng bằng **nguồn 5V ngoài riêng**, đủ dòng theo tổng dòng
> khởi động của các servo (không nằm trong danh mục linh kiện; dùng nguồn sẵn có), và nối **GND chung**
> giữa nguồn đó với `GND` của ESP32.

### 1. Sơ đồ chân ESP32 và mapping LEDC PWM

Tất cả khớp dùng LEDC PWM `50 Hz`, 14-bit, **`500–2500 us`**.

> [!TIP]
> Dải xung này **có thể thay đổi**. Nếu servo chỉ nhận dải hẹp hơn (nhiều mẫu SG90 clone chỉ nhận
> **`1000–2000 us`**), không nên cấp nguồn ngay — xem mục **“Đổi dải xung PWM”** trong
> *Bảng giải đáp cấu hình* ở cuối tài liệu.

| Tín hiệu / Khớp | GPIO | Kênh LEDC | Dải góc (deg) | Home (deg) |
| :-- | :-- | :-- | :-: | :-: |
| **Khớp 0 (Base)** | `GPIO_NUM_14` | `LEDC_CHANNEL_0` | `[0, 140]` | `70` |
| **Khớp 1 (Shoulder)** | `GPIO_NUM_27` | `LEDC_CHANNEL_1` | `[40, 100]` | `40` |
| **Khớp 2 (Elbow)** | `GPIO_NUM_26` | `LEDC_CHANNEL_2` | `[115, 165]` | `120` |
| **Khớp 3 (Gripper)** | `GPIO_NUM_25` | `LEDC_CHANNEL_3` | `[5, 20]` | `5` |
| **LED trạng thái** | `GPIO_NUM_2` | LED xanh trên board (SÁNG = hoạt động, `5 Hz` = watchdog giữ vị trí) | — | — |
| **Liên kết serial** | `UART_NUM_0` | USB-UART (`115200 baud`, 8N1) | — | — |

### 2. Board mở rộng: cắm servo và chọn 5V cho hàng `V`

Cắm ESP32 lên board mở rộng (đúng chiều, nhãn chân trên ESP32 khớp với nhãn trên board). Mỗi servo cắm gọn
vào **một cột `G-V-S`** ứng với GPIO của khớp (`D14`, `D27`, `D26`, `D25`):

| Hàng | Dây SG90 | Chức năng |
| :-: | :-- | :-- |
| `G` | Nâu | GND |
| `V` | Đỏ | Nguồn servo |
| `S` | Cam / vàng | Tín hiệu PWM |

<p align="center"><img src="docs/wiring/esp32_servo_jumper.jpg" alt="ESP32 trên board mở rộng, một servo cắm theo cột G-V-S, mũi tên đỏ chỉ vào jumper chọn điện áp" width="420"></p>

**Chuyển jumper sang 5V.** Jumper màu vàng (mũi tên đỏ) chọn điện áp cho **toàn bộ hàng `V`**, nằm ở cụm
3 chân `5V - V - 3V3`. Mặc định jumper nối cặp `V - 3V3`, không phù hợp để nuôi servo (SG90 cần `4.8-5V`).

<p align="center"><img src="docs/wiring/jumper_cap.jpg" alt="Jumper màu vàng tháo rời" width="160"></p>

1. **Ngắt toàn bộ nguồn** (USB và nguồn ngoài), tháo servo.
2. Rút jumper khỏi cặp `V - 3V3`.
3. Cắm jumper vào cặp `5V - V`. Đối chiếu chữ in trên board, vì mỗi loại board có thể xếp chân khác nhau.
4. Cấp nguồn lại và đo giữa hàng `V` và `G` bằng đồng hồ: khoảng **`5V`** là đúng.
5. Ngắt nguồn, cắm servo, rồi cấp nguồn lại.

> [!WARNING]
> * Jumper chỉ **chọn đường điện áp**, không làm nguồn khoẻ hơn. Khi chạy 4 servo vẫn cần nguồn `5V` ngoài
>   đủ dòng (khuyến nghị từ `2A`), không trông vào cổng USB của laptop.
> * Sau khi chuyển, mọi chân `V` đều là `5V`: không cắm module chỉ chịu `3V3` vào hàng này.

### 3. Camera IP từ điện thoại và khu vực làm việc

**📷 Chỉ dùng camera IP (không dùng webcam USB).**
Camera cục bộ `/dev/video*` bị schema từ chối có chủ đích. Cài **IP Camera Lite** (iOS) hoặc ứng dụng
stream HTTP/RTSP tương đương, cho điện thoại và laptop cùng một mạng Wi-Fi, đặt luồng ở **`352x288` @ `25 fps`**.

**⚙️ Nguồn cấu hình duy nhất (SSOT).**
Khai báo URL luồng một lần trong `src/vla_arm_nodes/config/robot_config.json`:

```json
"camera": {
  "source": "http://192.168.3.102:8081"
}
```

> [!NOTE]
> `192.168.3.102` là **IP mẫu của tác giả**; cần thay bằng IP điện thoại đang dùng (xem trong ứng dụng IP Camera Lite).

Mọi target trong Makefile (`make test-hw`, `make calib`, `make collect`, `make deploy`) đều đọc cấu hình này —
không cần tham số dòng lệnh và không cần sửa `Makefile`, `Dockerfile` hay `docker-compose*.yml`.

**🧪 Khu vực làm việc chuẩn.**
Đặt cánh tay lên khu vực ít vật cản trở và không thay đổi ánh sáng theo thời tiết. Nghiêng giá đỡ điện thoại xuống một góc để
quan sát được cả tay gắp và mục tiêu mà không bị che khuất.

> 🎯 **Nhiệm vụ:** gắp vật và đặt vào vị trí mục tiêu.

---

## 🔧 Lắp ráp cánh tay

> [!IMPORTANT]
> **Đây là bước quan trọng nhất của toàn bộ dự án.** Gắn lệch góc sẽ khiến khớp bị kẹt hoặc không đủ
> tầm với; servo SG90 dễ cháy hoặc gãy bánh răng; và dữ liệu đã thu sẽ bị lệch, không dùng lại được khi lắp lại.
>
> **Nguyên tắc:** đưa servo tới góc yêu cầu **trước**, sau đó mới gắn trục quay (horn) và phần gỗ.
> **Mọi bước trong mục này đều bắt buộc.**

### ✅ Chuẩn bị

1. Đã nạp firmware và chạy `make hw-prep`, `make test-hw` (xem [Bắt đầu nhanh](#-bắt-đầu-nhanh)).
2. Đã nối 4 servo đúng chân và cấp **nguồn 5V ngoài, chung GND** (xem [Sơ đồ nối dây](#-sơ-đồ-nối-dây-camera-và-khu-vực-làm-việc)).
3. **Chưa** gắn horn hoặc thanh nối vào đầu trục servo.
4. Thực hiện tuần tự từng servo, theo đúng giai đoạn lắp, trước khi cố định horn.
5. Kiểm tra lại đúng khớp, đúng chiều quay và đúng chân GPIO trước khi thực hiện.
6. Chạy lệnh:

```bash
make calib
```

> [!CAUTION]
> * Nếu xuất hiện `[WARN] Could not open serial port`, chương trình đang **chạy mô phỏng** và servo
>   không quay thật. Cần thoát ra và kiểm tra kết nối trước khi tiếp tục.
> * **Không nhấn `[` `]` `H` `h` `v` `S` trong khi lắp.** Các phím này thay đổi giới hạn góc, vị trí
>   Home hoặc ghi đè `robot_config.json`.
> * Nhấn `r` đưa tay **về Home**. Chỉ thoát bằng `q` khi các khớp đã lắp đúng theo hình minh họa.
> * Servo phát tiếng rè, nóng lên hoặc khớp bị chặn: **ngắt nguồn servo ngay**.
> * Không dùng tay vặn ép trục servo.

### ⌨️ Ý nghĩa các phím (mỗi lần nhấn = 5°)

| Khớp | Tăng góc | Giảm góc | MIN | Home | MAX |
| :-- | :-: | :-: | :-: | :-: | :-: |
| **Base** | `a` | `d` | `0°` | `70°` | `140°` |
| **Shoulder** | `w` | `s` | `40°` | `40°` | `100°` |
| **Elbow** | `i` | `k` | `115°` | `120°` | `165°` |
| **Gripper** | `j` | `l` | `5°` | `5°` | `20°` |

Góc hiện tại được hiển thị trên dòng trạng thái của terminal (cần đối chiếu đúng khớp và đúng góc).

> Nhấn `?` bất cứ lúc nào để in lại bảng phím đầy đủ.

<details>
<summary><b>👉 Ý nghĩa các phím khi dùng <code>make calib</code></b> (click to expand)</summary>
<br>

| Phím | Tác dụng | Ghi chú |
| :-: | :-- | :-- |
| `1` `2` `3` `4` | Chọn khớp đang làm việc | Mọi lệnh dưới đây chỉ tác động khớp đang chọn |
| `+` / `=` · `-` | Tăng / giảm `max_step_per_tick` của khớp (1°/tick) | Không vượt giới hạn vật lý `floor(600/fps)` |
| `[` · `]` | Ghi góc hiện tại làm `joint_min` · `joint_max` | Tự điều chỉnh `home_pose` nếu nằm ngoài dải |
| `H` · `h` | Ghi góc hiện tại làm home **của một khớp** · **của cả 4 khớp** | |
| `c` | Đo FPS camera IP đang chạy (mặc định 3 s) | Xem `--benchmark-seconds` |
| `p` | In JSON cấu hình đang nháp (chưa lưu) | Kiểm tra trước khi ghi |
| `v` / `S` | **Validate và lưu** `robot_config.json` (atomic) | Có bước xác nhận |
| `?` · `q` | In lại bảng phím · Thoát (không lưu) | |

> **Cảnh báo:**
> `[` `]` `H` `h` `+` `-` chỉ sửa **bản nháp**; chỉ khi nhấn `v`/`S` mới ghi ra `robot_config.json`.
> Nếu **nới rộng** `joint_min`/`joint_max` thì phải **nạp lại firmware** (xem *Bảng giải đáp cấu hình*).

</details>

**Chiều quay đúng khi tăng góc:**

* **Base:** xoay ngược chiều kim đồng hồ (nhìn từ trên xuống và từ sau ra trước).
* **Shoulder:** ngả ra trước, từ điểm giữa về phía mũi tay.
* **Elbow:** ngả ra sau, từ điểm giữa về phía thân.
* **Gripper:** đóng lại (`5°` là mở, `20°` là đóng).

Nếu khớp chuyển động ngược với mô tả trên, khớp đó đang được lắp sai hướng.

### 🔁 Quy trình cho mỗi khớp

1. Nhấn phím đưa servo tới **góc lắp** (ghi trên ảnh minh họa).
2. Gắn horn sao cho tư thế cơ khí **giống ảnh nhất**, sau đó vặn ốc cố định vào tâm servo.
3. Quay **từ từ** tới MIN và MAX, đối chiếu với ảnh.
4. Nếu lệch nhiều hoặc bị kẹt: đưa về góc lắp, tháo horn, căn chỉnh rồi gắn lại.

> [!NOTE]
> Horn chỉ ăn khớp theo từng răng nên có thể lệch vài độ. Chọn răng gần đúng nhất.

Thứ tự lắp: **Base → Shoulder → Elbow → Gripper**.

---

### 1️⃣ Base: khớp quan trọng nhất ⭐

**Lắp tại `70°` (MIDDLE)**, sau đó kiểm tra ở `0°` và `140°`. Base quyết định hướng của toàn bộ cánh tay.

<p align="center"><img src="docs/assembly/base.jpg" alt="Base ở 0, 70 và 140 độ" width="100%"></p>

- [ ] Ở `70°`, tay hướng đúng như ảnh giữa.
- [ ] Quay đủ `0° → 140°` không vướng, không căng dây.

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

- [ ] Hàm kẹp giống ảnh ở cả hai góc; chừa khe nhỏ hơn vật một chút để tránh gãy răng servo.

### 🏁 Kiểm tra cuối

- [ ] Lần lượt đưa từng khớp qua MIN và MAX khi đã lắp đủ: không kẹt, không rè.
- [ ] Kiểm tra cả khi các khớp khác ở MIN và MAX, vì có tư thế chỉ vướng khi kết hợp.
- [ ] Nhấn `r` để về Home, sau đó `q` để thoát.

---

## 🚀 Bắt đầu nhanh

Toàn bộ quy trình chạy trong container ROS 2 Humble **reproducible** (`service: vla_arm`, `ROS_DOMAIN_ID=42`,
`ROS_LOCALHOST_ONLY=1`) thông qua `Makefile`.

```mermaid
flowchart LR
    S1["1️⃣ dev-check"] --> S2["2️⃣ flash + bring-up"] --> S3["3️⃣ collect + convert"] --> S4["4️⃣ overfit + train"] --> S5["5️⃣ deploy-check"]
```

### 1️⃣ CI / test offline *(không cần phần cứng)*

```bash
git clone https://github.com/lamlilac123/cheap_arm_act.git
cd cheap_arm_act

# Build container, biên dịch package ROS 2, chạy ruff + mypy + 4 tier pytest
make dev-check
```

### 2️⃣ Nạp firmware và kiểm tra phần cứng

> [!NOTE]
> **Cần PlatformIO** để nạp firmware — extension **PlatformIO IDE** của VS Code đã kèm sẵn và chỉ cần tải thêm,
> không cần cài đặt gì trên host.

```bash
# Nạp firmware ESP-IDF/FreeRTOS thuần sang ESP32
(cd firmware && pio run -t upload)

# Kiểm tra quyền truy cập /dev/ttyUSB0 và khởi động overlay phần cứng
make hw-prep

# Kiểm chứng liên kết serial CRC-8, luồng camera IP và chuyển động 4 servo
make test-hw

# Nếu đang lắp ráp cánh tay, thực hiện mục "Lắp ráp cánh tay" trước

# Hiệu chuẩn tương tác ở 25 Hz; lưu giới hạn khớp vào robot_config.json
make calib
```

> [!NOTE]
> **Người dùng Windows WSL 2:** mỗi lần cắm lại ESP32, cần chạy lệnh dưới trong **PowerShell có quyền
> Administrator** để `/dev/ttyUSB0` xuất hiện trong WSL 2.
>
> ```powershell
> usbipd attach --wsl --busid <BUSID>
> ```

### 3️⃣ Teleop và pipeline dữ liệu

| Phím | Tác dụng |
| :-: | :-- |
| `a` / `d` | Base `+5°` / `-5°` |
| `w` / `s` | Shoulder `+5°` / `-5°` |
| `i` / `k` | Elbow `+5°` / `-5°` |
| `j` / `l` | Gripper `+5°` / `-5°` |
| `Enter` / `Space` | Bắt đầu / kết thúc ghi một episode (atomic qua `_staging/`) |
| `r` / `q` | Về tư thế Home / Thoát an toàn |

> [!IMPORTANT]
> **Quy trình lưu episode** (hai bước hỏi sau khi kết thúc ghi):
> 1. `Save this take to dataset_raw? [y/N]` — chỉ khi chọn `y`, dữ liệu mới được chuyển từ
>    `dataset_raw/_staging/` sang `dataset_raw/<category>/take_XXX/`; chọn `n` sẽ **xoá hoàn toàn**.
> 2. `Type 1/2/3` — ghi vào `take_XXX/mode.txt`: `1 = standard` (thao tác chuẩn), `2 = recover`
>    (xử lý lỗi / gắp lại), `3 = dagger` (sửa sai khi bị kẹt — DAgger).
>
> `mode.txt` **quyết định cách chia stratified split** trong `make convert-trim`: mỗi nhóm được chia
> `80/10/10` riêng, nên cần gán đúng nhóm thay vì để tất cả là `standard`.
> Phím `r` (homing) **bị vô hiệu trong khi đang ghi** để không làm hỏng episode.

```bash
# Ghi tối thiểu 12-15 episode gắp-đặt vật @ 25 Hz vào dataset_raw/
make collect
```

<br>

Lấy gợi ý tự động **trước khi convert** (`max_idle_run`, `exec_chunk_steps`, `chunk_size`):

```bash
make recommend
```

Sau đó mở `src/vla_arm_nodes/config/robot_config.json` và đặt `control.chunk_size`, `control.max_idle_run`
theo giá trị được khuyến nghị.

<br>
<br>

Sau khi đã điều chỉnh `max_idle_run` và `chunk_size`, chuyển `dataset_raw/` sang `lerobot_dataset/`:

```bash
# Chuyển sang LeRobot v2.1 (Parquet + MP4 + train-only stats) và kiểm chứng,
# cắt bớt frame đứng yên (trim idle) theo control.max_idle_run (JSON, hiện = 4 frame)
make convert-trim
```

> [!TIP]
> Cần tối thiểu `10` episode hợp lệ để có split stratified `80% train / 10% val / 10% test`.
> Nếu ít hơn `10`, hệ thống tự động chuyển sang `80% train / 20% val`.
>
> **Chất lượng dữ liệu quyết định `make overfit`**: thu đủ đa dạng (vị trí vật, hướng kẹp) nhưng giữ
> **nguyên bố cục camera, ánh sáng và nền bàn** giữa các episode; tránh nhiều episode gần như trùng nhau.

### 4️⃣ Bước kiểm tra overfit, huấn luyện và triển khai

Chọn một trong hai hướng huấn luyện dưới đây (khuyến nghị Kaggle), sau đó triển khai model đã xuất.

## ☁️ Huấn luyện trên Kaggle (khuyến nghị)

Trong một notebook Kaggle (**GPU T4/P100**):

1. Tải `step4_train_act.py` và thư mục `lerobot_dataset/` (tạo bởi `make convert-trim`) lên dưới dạng **Kaggle Dataset**.
2. Cài các gói bổ sung.
3. Chạy sanity check, sau đó chạy huấn luyện đầy đủ.

> `--config` không bắt buộc (optional) trên Kaggle. Nếu không truyền, script đọc giá trị từ `meta/info.json` của dataset
> (kích thước ảnh, số khớp, `fps`, `chunk_size`, `n_obs_steps`).

**Cài gói bổ sung** *(tạo cell mới và chạy lệnh sau trước tiên)*:

```bash
!pip install onnxruntime onnxscript 
```
<br>

**Chạy sanity check trước** augmentation, dropout, weight decay và early stopping được tắt; mục tiêu `ValMAE < 1.5`
Train trên 3 epidsode gần giống nhau đến khi overfit và deploy thử để test pipeline ổn chưa trước khi thu nhiều episode hơn (có thể bỏ qua bước này)
<details>
<summary><b>👉 Lệnh overfit-n (click to expand)</b></summary>
    
```bash
SCRIPT_PATH="/kaggle/input/step4_train_act.py"            # đường dẫn tới script huấn luyện
DATASET_DIR="/kaggle/input/datasets/lerobot_dataset"      # đường dẫn tới lerobot_dataset
OVERFIT_N=3                                               # số episode dùng cho overfit (vd: 3)
NEAR_K=11                                                 # = exec_chunk_steps được khuyến nghị

!python3 "$SCRIPT_PATH" \
  --dataset-dir "$DATASET_DIR" \
  --output-dir /kaggle/working/act_outputs_overfit \
  --visuals-dir /kaggle/working/runs/visuals_overfit \
  --onnx-out /kaggle/working/cheap_arm_act_overfit.onnx \
  --overfit-n "$OVERFIT_N" \
  --near-k "$NEAR_K" \
  --epochs 120 \
  --cache-in-ram
```
</details>

<br>

**Sau đó chạy huấn luyện trên toàn bộ dataset**
<details>
<summary><b>👉 Lệnh huấn luyện đầy đủ (click to expand)</b></summary>
    
```bash
SCRIPT_PATH="/kaggle/input/step4_train_act.py"            # đường dẫn tới script huấn luyện
DATASET_DIR="/kaggle/input/datasets/lerobot_dataset"      # đường dẫn tới lerobot_dataset
NEAR_K=11                                                 # đặt bằng giá trị exec_chunk_steps được khuyến nghị

!python3 "$SCRIPT_PATH" \
  --dataset-dir "$DATASET_DIR" \
  --output-dir /kaggle/working/act_outputs \
  --onnx-out /kaggle/working/cheap_arm_act.onnx \
  --visuals-dir /kaggle/working/runs/visuals \
  --cache-in-ram \
  --epochs 31 \
  --batch-size 64 \
  --lr 2e-4 \
  --backbone-lr-scale 0.1 \
  --warmup-frac 0.05 \
  --freeze-backbone-epochs 3 \
  --dropout 0.20 \
  --token-dropout 0.08 \
  --drop-path 0.08 \
  --weight-decay 0.03 \
  --state-noise-std 0.02 \
  --jitter-frac 0.02 \
  --cutout-prob 0.20 \
  --kl-weight 3.0 \
  --kl-warmup-epochs 10 \
  --kl-free-bits 0.02 \
  --horizon-decay 0.05 \
  --vel-weight 0.08 \
  --near-k "$NEAR_K" \
  --best-metric val_mae_near \
  --ema-decay 0.997 \
  --eval-source both \
  --min-epochs 19 \
  --patience 12 \
  --min-delta 0.005 \
  --max-minutes 90 \
  --val-every 1 \
  --log-every 1 \
  --viz-every 5 \
  --save-every 5 \
  --seed 42
```

> **Vì sao dùng đúng bộ này**
> - `--near-k` **phải bằng** `exec_chunk_steps` (số bước thực thi mỗi chunk) và chỉ chọn model bằng
>   `--best-metric val_mae_near`: chỉ `near_k` bước đầu của chunk là được robot chạy thật, các bước sau
>   (tới `chunk_size=100`) hầu như không ảnh hưởng hành vi.
> - `--ema-decay 0.997` (`≈ 1/(1−0.997) = 333` bước ≈ 0.85 epoch khi `steps/ep ≈ 390`): ONNX xuất ra
>   **luôn là trọng số EMA**, nên cửa sổ EMA phải xấp xỉ **một epoch** — `decay ≈ 1 − 1/steps_per_epoch`,
>   kẹp trong `[0.995, 0.999]`. Lấy `steps/ep` ở dòng `[REGULARIZATION]` đầu tiên rồi tra bảng dưới.
>   Script tự in `[EMA HINT]` nếu giá trị bạn truyền lệch quá 0.002 so với mức khuyến nghị.
> - `--min-epochs 19` + `--patience 12` (= 0.6 và 0.4 của `--epochs 31`): early stopping sớm nhất ở
>   epoch 31, tức lịch cosine đã gần đáy → tránh dừng ở LR còn cao. Nếu nó vẫn dừng sớm ở LR > 20% base,
>   script in `[EARLY-STOP HINT]` để bạn giảm `--epochs` hoặc tăng `--patience`.
> - `--min-delta 0.005`: chỉ tính là best mới khi metric tốt hơn **≥ 0.5%**. Không có nó, nhiễu val
>   (~0.5% với 26 episode) liên tục reset `--patience` và có thể export nhầm checkpoint may mắn.
>   Với val < 10 episode, nâng lên `0.01`.
> - `--max-minutes 90`: chặn trần session Kaggle; script dừng **êm**, vẫn lưu `last.pt` và vẫn xuất ONNX
>   (khác với bị Kaggle kill giữa chừng).
> - `--kl-weight 3.0` + `--kl-free-bits 0.02`: nếu log in `[KL INERT]` (tức `kl_clamped == latent_dim ×
>   free_bits`, clamp bão hoà ⇒ gradient KL = 0) thì `--kl-weight`/`--kl-warmup-epochs` **mất tác dụng** —
>   tăng `kl_weight` không giúp gì. Muốn KL có tác dụng thì **giảm** `--kl-free-bits` (0.005 hoặc 0.0).
>   Lưu ý: inference hard-code `z = 0`, nên latent CVAE là tùy chọn — để nguyên 0.02 là lựa chọn an toàn.
> - `--state-noise-std 0.02`: sau khi chuẩn hoá state/action **dùng chung** một bộ `mean/std`, nhiễu state nên
>   để mức mặc định (~0.6° ở std≈30°) thay vì 0.03 để không làm lệch cảm biến góc khớp vốn rất giàu thông tin.
> - `--vel-weight 0.08` + `--horizon-decay 0.05`: làm mượt chunk đầu (11 bước) mà không hy sinh độ chính xác.
> - **Chọn `--epochs` theo `steps_per_epoch`, không theo cảm giác**: mục tiêu **~12k optimizer step** ở
>   `--batch-size 64` (đo trên dataset 206 episode: val phẳng từ ~5.4k step, best ở ~10.3k step).
>   `steps/ep ≈ train_frames / 64` ⇒ `epochs ≈ 12000 / steps/ep`. Lệnh trên (31 epoch) ứng với ~25k frame.
>
> | train frames | `steps/ep` @bs64 | `--epochs` (≈12k step) | `--min-epochs` | `--patience` | `--ema-decay` |
> | :--- | ---: | ---: | ---: | ---: | ---: |
> | ~35k | 550 | 22 | 13 | 9 | 0.998 |
> | ~25k | 390 | **31** | **19** | **12** | **0.997** |
> | ~15k | 234 | 52 | 31 | 21 | 0.996 |
> | ~8k | 125 | 96 | 58 | 38 | 0.995 |
> | ~3k (dùng `--batch-size 32`) | 94 | 128 | 77 | 51 | 0.995 |
>
> Khi `--epochs > 60`, thêm `--val-every 2 --viz-every 20 --save-every 20`: validation tốn ~3.2 s mỗi
> epoch, tức 15–20% thời gian khi epoch train chỉ ~15 s. Với dataset < 30 episode train, tăng
> `--dropout 0.30 --token-dropout 0.12 --drop-path 0.12` và **giữ `--eval-source both`** (đừng đổi sang
> `ema`) — chính nhánh `both` là thứ chọn đúng trọng số raw/EMA ở epoch quan trọng.

</details>
<br>

<details>
<summary><b>📋 Toàn bộ tham số huấn luyện</b> (click to expand)</summary>
<br>

*Default* = giá trị thực tế trong `argparse`; `a` / `b` = khi `--overfit-n > 0` / khi huấn luyện đầy đủ.
*Current Run* = bộ tham số của model trong repo (`make train` dùng đúng bộ này).

**① Đầu vào/đầu ra và lịch huấn luyện**

| Tham số | Mặc định | Lần chạy hiện tại | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `--config` | tự động (`VLA_ARM_CONFIG_PATH` → JSON trong repo) | – | Đường dẫn `robot_config.json`; nếu không có trên Kaggle, đọc từ `lerobot_dataset/meta/info.json` |
| `--dataset-dir` | `control.lerobot_dataset_dir` (`lerobot_dataset`) | `.../trim4-full/lerobot_dataset` | Thư mục dataset LeRobot đã chuyển đổi |
| `--output-dir` | `act_outputs` | `/kaggle/working/act_outputs_trim4_34k` | Thư mục lưu checkpoint, thống kê và log |
| `--onnx-out` | `control.model_path` (`src/vla_arm_nodes/models/cheap_arm_act.onnx`) | `/kaggle/working/cheap_arm_act_trim4_34k.onnx` | Đường dẫn xuất model ONNX |
| `--visuals-dir` | `runs/visuals` | `/kaggle/working/runs/visuals_trim4_34k` | Thư mục lưu đường cong huấn luyện và biểu đồ quỹ đạo |
| `--cache-in-ram` | tắt | bật | Nạp toàn bộ frame vào một buffer `uint8` liên tục trong RAM |
| `--epochs` | `240` / `60` | `31` | Tổng số epoch huấn luyện — chọn theo `steps/ep` để đạt ~12k optimizer step, xem bảng ở mục *Lệnh huấn luyện đầy đủ* |
| `--batch-size` | `16` / tự động (`64` nếu VRAM ≥ 7.5 GB, ngược lại `32`; `32` trên CPU) | `64` | Kích thước mini-batch |
| `--lr` | `2e-4` | `2e-4` | Learning rate gốc cho Transformer head |
| `--backbone-lr-scale` | `0.1` | `0.1` | Hệ số nhân learning rate cho backbone MobileNetV3-Small |
| `--warmup-frac` | `0.05` | `0.05` | Tỉ lệ tổng số bước dành cho learning rate warmup |
| `--freeze-backbone-epochs` | `0` (luôn `0` khi overfit) | `3` | Đóng băng toàn bộ backbone trong N epoch đầu |
| `--train-stride` | `1` | `1` | Bước lấy mẫu frame cho cửa sổ huấn luyện |
| `--overfit-n` | `0` (huấn luyện đầy đủ) | – | Bước kiểm tra overfit trên N episode cố định (`make overfit` = `3`) |
| `--seed` | `42` | `42` | Seed ngẫu nhiên để đảm bảo tính lặp lại |

**② Chống overfit và data augmentation**

| Tham số | Mặc định | Lần chạy hiện tại | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `--dropout` | `0.0` / `0.25` | `0.20` | Xác suất dropout của Transformer |
| `--token-dropout` | `0.0` / `0.10` | `0.08` | Dropout token thị giác theo không gian khi huấn luyện |
| `--drop-path` | `0.0` / `0.10` | `0.08` | Xác suất stochastic depth (drop-path) |
| `--weight-decay` | `0.0` / `0.05` | `0.03` | AdamW weight decay (bỏ qua bias/norm/embed/pos) |
| `--state-noise-std` | `0.02` (`0` khi overfit) | `0.02` | Độ lệch chuẩn Gaussian noise thêm vào `observation.state` đã chuẩn hoá |
| `--jitter-frac` | `0.02` | `0.02` | Mức biến đổi màu/độ sáng khi data augmentation |
| `--cutout-prob` | `0.25` | `0.20` | Xác suất micro-cutout trên GPU |
| `--kl-weight` | `1.0` / `10.0` | `3.0` | Trọng số KL divergence của CVAE. **Vô hiệu khi clamp free-bits bão hoà** (log in `[KL INERT]`, gradient KL = 0) |
| `--kl-warmup-epochs` | `10` / `5` | `10` | Số epoch warmup tuyến tính cho trọng số KL |
| `--kl-free-bits` | `0.0` | `0.02` | KL tối thiểu mỗi chiều latent (free bits). Nếu `kl_clamped == latent_dim × free_bits` thì clamp bão hoà → KL không có gradient; giảm giá trị này nếu muốn KL có tác dụng |
| `--horizon-decay` | `0.0` | `0.05` | Exponential decay cho trọng số L1 theo từng bước trong action chunk |
| `--vel-weight` | `0.25` | `0.08` | Trọng số L1 loss cho velocity smoothing |
| `--freeze-backbone-stages` | `0` (luôn `0` khi overfit) | – | Đóng băng N stage đầu của MobileNetV3 |
| `--cpu-aug` | tắt | – | Chạy data augmentation trên CPU thay vì GPU |
| `--no-bn-recalib` | tắt | – | Bỏ qua bước recalibrate BatchNorm sau huấn luyện |

**③ Chỉ số, checkpoint và resume**

| Tham số | Mặc định | Lần chạy hiện tại | Ý nghĩa |
| :--- | :--- | :--- | :--- |
| `--near-k` | `5` | `11` | Số bước đầu của chunk dùng để tính `val_mae_near` |
| `--best-metric` | `val_mae` | `val_mae_near` | Chỉ số chọn `best.pt` (`val_mae`, `val_mae_step0`, `val_mae_near`, `val_rmse`) |
| `--ema-decay` | `0.995` | `0.997` | Hệ số suy giảm EMA — ONNX xuất ra chính trọng số EMA; chọn sao cho cửa sổ EMA ≈ 1 epoch: `decay ≈ 1 − 1/steps_per_epoch` (`steps/ep ≈ 390` → `0.997`). Script in `[EMA HINT]` nếu lệch > 0.002 |
| `--eval-source` | `both` | `both` | Bộ trọng số dùng để đánh giá: `both`, `ema` hoặc `raw` |
| `--patience` | `15` (`0` khi overfit) | `12` | patience cho early stopping — số epoch chờ trước khi dừng sớm; `0` là tắt. Đặt ≈ 0.4 × `--epochs` để không dừng khi lịch cosine còn cao |
| `--min-delta` | `0.0` | `0.005` | Cải thiện **tương đối** tối thiểu để tính là best mới (`0.005` = 0.5%). Chặn nhiễu val reset patience và export nhầm checkpoint may mắn; `0` = hành vi cũ (`<` tuyệt đối) |
| `--min-epochs` | `10` | `19` | Số epoch tối thiểu trước khi early stopping có thể kích hoạt (≈ 0.6 × `--epochs`) |
| `--max-minutes` | `0.0` (không giới hạn) | `90` | Giới hạn thời gian chạy (phút) để dừng êm trước trần session Kaggle; `0` là tắt |
| `--val-every` | `1` | `1` | Chạy validation mỗi N epoch |
| `--log-every` | `5` | `1` | In dòng log huấn luyện mỗi N epoch |
| `--viz-every` | `10` | `5` | Lưu biểu đồ quỹ đạo/đường cong mỗi N epoch |
| `--viz-samples` | `2` | `2` | Số episode validation được vẽ trong mỗi hình |
| `--viz-min-gap` | `3` | `3` | Khoảng cách frame tối thiểu giữa các bước được vẽ |
| `--save-every` | `10` | `5` | Lưu checkpoint `last.pt` (có thể resume) mỗi N epoch |
| `--num-workers` | tự động (theo RAM) | – | Số worker của DataLoader |
| `--compile` | tắt | – | Bọc policy bằng `torch.compile` (epoch đầu chậm hơn) |
| `--resume` | – | – | Tiếp tục huấn luyện từ checkpoint `last.pt` / `best.pt` |
| `--extra-epochs` | `0` | – | Cộng thêm N epoch so với lịch của checkpoint |
| `--reset-optimizer` / `--reset-lr` / `--reset-patience` | tắt | – | Điều khiển resume: bỏ trạng thái optimizer / lịch LR / bộ đếm early stopping |

</details>
<br>
<br>

## 💻 Huấn luyện cục bộ

> [!IMPORTANT]
> Huấn luyện trên máy cá nhân **khó hơn Kaggle**: CPU có thể mất vài giờ, VRAM nhỏ dễ OOM, và mọi bước
> dưới đây chạy **trong container** chứ không phải trên host. Chỉ chọn hướng này khi không dùng được Kaggle.
>
> Trước khi train, **bắt buộc** cài PyTorch một lần — nếu không sẽ gặp `ModuleNotFoundError: torch`:
>
> * Máy chỉ có CPU: `make install-train` (torch bản CPU).
> * Có GPU NVIDIA (đã cài driver): `make install-train-gpu` — tự bật GPU overlay và cài torch CUDA 12.1.

**Bước 1 — Cài PyTorch (chọn đúng một trong hai lệnh).**

CPU:

```bash
make install-train
```

GPU NVIDIA:

```bash
make install-train-gpu
```

**Bước 2 — Overfit kiểm tra nhanh (Gate 2c) trên 3 episode, mục tiêu `ValMAE < 1.5 deg`.**

Yêu cầu: đã có `lerobot_dataset/` từ `make convert-trim`.

```bash
make overfit
```

**Bước 3 — Huấn luyện đầy đủ (AMP + EMA), xuất `cheap_arm_act.onnx` tự chứa.**

Chỉ chạy sau khi Bước 1 xong; nên chạy Bước 2 trước để chắc dữ liệu ổn.

```bash
make train
```

> [!NOTE]
> `make overfit` không đạt `ValMAE < 1.5`? Trước tiên kiểm tra lại dữ liệu đã thu — 3 episode dùng cho
> overfit phải là mẫu sạch, không trùng lặp và giữ nguyên bố cục camera/ánh sáng. Nếu vẫn không đạt thì
> thu thêm dữ liệu và chạy thẳng `make train` (overfit chỉ là bước kiểm tra nhanh, không chặn train full).
>
> Với GPU, `make install-train-gpu` tự dùng `--extra-index-url https://download.pytorch.org/whl/cu121`;
> với CPU, `make install-train` dùng `.../whl/cpu`. Không cần sửa `requirements-local_train.txt`.

---

## 🚢 Triển khai

Sau khi huấn luyện, tải `cheap_arm_act.onnx` từ Kaggle và đặt vào `src/vla_arm_nodes/models/cheap_arm_act.onnx`.

Sau đó clean và build lại để chắc chắn file `.onnx` đã có trong workspace:

```bash
make clean && make build
```

Cuối cùng, kiểm chứng và triển khai model (đảm bảo phần cứng đã được kết nối):

```bash
# Gate 3 và 5: verify metadata ONNX, p95 <= 100 ms, sau đó chạy vòng điều khiển 25 Hz
make deploy-check
```

### 🎥 Phím điều khiển và ghi hình khi triển khai

| Phím | Tác dụng |
| :-: | :-- |
| `r` | **Về Home an toàn:** quay về trạng thái `home_pose`, giữ `home_settle_s` (mặc định `1.0 s`) rồi mới trở lại chạy tự hành. Nhấn lại `r` để gia hạn. Debounce `0.35 s`. Kết quả suy luận đang xử lý sẽ **bị huỷ** để tránh giật tay. |
| `Ctrl+C` | Dừng node, ghi nốt các frame video còn trong hàng đợi (tối đa `0.45 s`) rồi mới thoát. |

**Ghi hình tự động:** mỗi phiên chạy thật được ghi ra `act_outputs/deploy_videos/deploy_<timestamp>.mp4`
kèm file JSON đi kèm (sidecar: fps, số frame bị bỏ, số lần HOLD/home). Quá trình ghi diễn ra **bất đồng bộ** nên không
làm giảm nhịp 25 Hz.

<details>
<summary><b>👉 Tuỳ chỉnh ghi hình (ROS 2 param)</b> (click to expand)</summary>
<br>

| Param (node `vla_inference_node`) | Mặc định | Ý nghĩa |
| :-- | :-- | :-- |
| `record_video` | `true` khi chạy thật | Bật/tắt ghi video |
| `video_dir` | `act_outputs/deploy_videos` | Thư mục đầu ra |
| `video_overlay` | `true` | Vẽ overlay (góc khớp, latency, mode) lên frame |

```bash
# Tắt ghi hình giữa phiên (ví dụ khi benchmark)
ros2 param set /vla_inference_node record_video false
```

> Nếu ổ đĩa còn **dưới 50 MB trống**, chức năng ghi hình tự dừng.

</details>

---

## 🧰 Makefile

Toàn bộ quy trình được thực hiện qua `make` (không cần nhớ lệnh `docker compose`).
Gõ **`make help`** để xem danh sách target ngay trong terminal — bảng dưới đây dùng để tra cứu.

<details>
<summary><b>👉 30 target trong Makefile</b> (click to expand)</summary>
<br>

Cột **HW** = có cần ESP32 và camera thật hay không.

| Target | Chức năng | HW |
| :-- | :-- | :-: |
| `make help` | Liệt kê mọi lệnh (mặc định) | – |
| `make up` · `make down` | Khởi động / dừng container phát triển offline | – |
| `make up-hw` · `make hw-prep` | Khởi động container **có ESP32 và host network** (kiểm tra `/dev/ttyUSB0`, quyền `dialout`) | 🔌 |
| `make up-gpu` | Khởi động container có NVIDIA GPU overlay (huấn luyện cục bộ) | – |
| `make shell` | Mở bash trong container | – |
| `make build` · `make clean` | `colcon build` package ROS 2 · xoá `build/ install/ log/` và cache kiểm thử | – |
| `make compose-check` | Validate 3 file compose | – |
| `make lint` · `make format` | `ruff check` + `ruff format --check` · tự động sửa định dạng | – |
| `make typecheck` | `mypy` trên `src/` và `scripts/` | – |
| `make test` | 4 tier pytest + coverage ≥ 75 % | – |
| `make ci` | compose-check + lint + typecheck + test | – |
| `make dev-check` | **Gate 1**: up + build + ci (offline, không cần phần cứng) | – |
| `make ensure-hw` | Tự khởi động overlay phần cứng nếu chưa có | 🔌 |
| `make test-hw` | **Gate 2a**: CRC-8 serial + 4 servo + FPS camera | 🔌 |
| `make calib` | **Gate 2b**: hiệu chuẩn tương tác ở 25 Hz, lưu `robot_config.json` | 🔌 |
| `make collect` | Teleop và thu episode vào `dataset_raw/` | 🔌 |
| `make recommend` | Phân tích `dataset_raw/`, gợi ý `chunk_size` / `exec_chunk_steps` / `max_idle_run` | – |
| `make convert-trim` | Chuyển raw sang LeRobot v2.1, trim idle, kèm `--verify` | – |
| `make verify-data` | Chỉ chạy lại bước audit dataset (`--verify-only`) | – |
| `make install-train` · `make install-train-gpu` | Cài torch (CPU / CUDA 12.1) và onnxscript trong container | – |
| `make overfit` | **Gate 2c**: overfit 3 episode (`ValMAE < 1.5°`) | – |
| `make train` | Huấn luyện đầy đủ AMP + EMA, xuất `cheap_arm_act.onnx` | – |
| `make test-policy` | **Gate 3**: metadata ONNX + zero-alloc + p95 ≤ 100 ms | – |
| `make deploy` | Chạy vòng điều khiển tự hành 25 Hz | 🔌 |
| `make deploy-check` | **Gate 5**: `test-policy` rồi `deploy` | 🔌 |

</details>

> [!TIP]
> Cổng serial khác? Dùng `SERIAL_PORT=/dev/ttyACM0 make test-hw` — giữ **cùng giá trị** cho mọi target trong một phiên.

---

## 🛠️ Bảng giải đáp cấu hình

Hầu như mọi câu hỏi về cấu hình đều nằm trong **một file**: `src/vla_arm_nodes/config/robot_config.json`.
Chỉnh file này, sau đó chạy lại target tương ứng trong Makefile. Không cần tham số dòng lệnh, không cần khởi động lại container.

| Muốn thay đổi | Sửa trong `robot_config.json` | Sau đó chạy |
| :-- | :-- | :-- |
| URL camera IP | `camera.source` | `make test-hw` |
| Giới hạn khớp / tư thế Home / giới hạn góc mỗi tick / phím điều khiển | `arm.joint_min`, `arm.joint_max`, `arm.home_pose`, `arm.max_step_per_tick`, `arm.key_map` (hoặc chạy `make calib`) | `make test-hw` |
| Horizon hành động của ACT | `control.chunk_size` — **giá trị trong `robot_config.json` (hiện `18` = 0.72 s ở 25 Hz)**; `make recommend` gợi ý giá trị này | chuyển đổi lại (`make convert-trim`), **huấn luyện lại**, `make test-policy` |
| Số bước thực thi mỗi chunk (`n_action_steps`) | `control.exec_chunk_steps` — trong `robot_config.json` (hiện `11` = 0.44 s); bắt buộc `max_idle_run < exec_chunk_steps < chunk_size` | `make test-policy` (chỉ áp dụng khi suy luận, **không cần huấn luyện lại**) |
| Vị trí và provider của ONNX | `control.model_path`, `control.device` | `make test-policy` |
| Topic ROS và thư mục dataset | `control.ros_topic`, `control.dataset_raw_dir`, `control.lerobot_dataset_dir` | `make collect` |

**Cổng serial:** overlay phần cứng chỉ gắn đúng một thiết bị và xuất biến `VLA_ARM_SERIAL_PORT`, biến này
được ưu tiên hơn `serial.port` trong JSON. Chọn thiết bị bằng `SERIAL_PORT`, ví dụ
`SERIAL_PORT=/dev/ttyACM0 make test-hw` (dùng cùng giá trị cho mọi target trong phiên).

**Khi thay đổi `chunk_size`:** horizon đã được cố định trong model, nên sau khi sửa cần convert lại dataset rồi huấn luyện lại:

```bash
make convert-trim      # luôn chạy --overwrite --verify: xoá và dựng lại dataset
                       # (episode ngắn hơn chunk_size + n_obs_steps sẽ bị bỏ)
make overfit && make train && make test-policy
```

Giá trị được lưu trong `lerobot_dataset/meta/info.json`, nên một lần chạy trên Kaggle không truyền `--config`
vẫn huấn luyện đúng horizon.

> [!NOTE]
> Giá trị mặc định trong `config_schema.py` (ví dụ `chunk_size = 15`) chỉ là fallback chung; **nguồn chuẩn luôn là
> `robot_config.json`** — mọi target trong Makefile đọc file này trước.

<details>
<summary><b>🔧 Tuỳ chỉnh <code>firmware/main.cpp</code></b> (mở khi phần cứng khác mặc định)</summary>
<br>

**Chỉ file `firmware/main.cpp` cần sửa tay, và chỉ trong các trường hợp sau:**

1. **Sơ đồ nối dây khác** bảng GPIO phía trên → sửa `SERVO_GPIOS` / `PWM_MIN_US` / `PWM_MAX_US`.
2. **Nới rộng giới hạn khớp** → sửa `HOME_ANGLES` / `JOINT_MIN` / `JOINT_MAX` cho khớp `robot_config.json` (xem cảnh báo dưới).
3. **Servo nhận dải xung khác** (ví dụ `1000–2000 us` thay vì `500–2500 us`) → sửa `PWM_MIN_US` / `PWM_MAX_US`
   **và** `arm.pwm_min_us` / `arm.pwm_max_us` (xem cảnh báo dưới).

> **Quan trọng:**
> **Firmware áp giới hạn cứng tại `HOME_ANGLES` / `JOINT_MIN` / `JOINT_MAX` (compile-time), không đọc JSON.**
> Hiện tại ba mảng này **giống hệt** `robot_config.json` (`{70,40,120,5}` / `{0,40,115,5}` / `{140,100,165,20}`)
> và **test tier 3 kiểm tra hai bên bằng nhau** (`test_protocol_and_config_constants_match_firmware_main_cpp`).
>
> Vì vậy, nếu chạy `make calib` và lưu giới hạn **rộng hơn** dải này:
> * Host vẫn gửi được góc mới, nhưng **MCU sẽ clamp về dải cũ** → phần vừa nới bị mất tác dụng.
> * Muốn nới thực sự: sửa ba mảng trong `firmware/main.cpp` → `(cd firmware && pio run -t upload)` → chạy lại test.
>
> Nếu chỉ **thu hẹp** giới hạn (an toàn hơn), phía host đã clamp đủ và **không cần** nạp lại firmware.

**Đổi dải xung PWM (servo khác chuẩn SG90).**

> **Thận trọng:**
> **Chỉ đổi dải xung PWM khi servo không nhận `500–2500 us`** (ví dụ SG90 clone chỉ nhận `1000–2000 us`).
>
> Firmware ánh xạ **tuyến tính** góc lệnh `0–180°` sang xung `[PWM_MIN_US, PWM_MAX_US]`. Nếu servo thực tế chỉ nhận
> `1000–2000 us` mà cấu hình vẫn để `500–2500 us`, lệnh `0°` / `180°` sẽ phát xung **ngoài dải servo chịu được**
> → servo rè, nóng, kẹt cứng hoặc gãy bánh răng ngay từ lần `make test-hw` đầu tiên.
>
> **Cách thực hiện** (khi **chưa gắn horn / chưa lắp tay**):
> 1. Trong `firmware/main.cpp`: `constexpr uint32_t PWM_MIN_US = 1000;` và `PWM_MAX_US = 2000;`
> 2. Sửa **cùng giá trị** trong `src/vla_arm_nodes/config/robot_config.json` → `arm.pwm_min_us`,
>    `arm.pwm_max_us` (schema yêu cầu `400 ≤ min < max ≤ 2600`; sai sẽ báo lỗi ngay).
> 3. `(cd firmware && pio run -t upload)` → chạy lại `make test-hw`, rồi `make calib`.
>
> Nếu không chắc dải xung của servo: xem datasheet, hoặc thử **`1000–2000 us`** trước vì đây là dải an toàn nhất.
> Nếu servo thực tế **rộng hơn** dải đã chọn, tay sẽ không đi hết tầm vật lý → chạy lại `make calib`
> để đặt lại `joint_min` / `joint_max`.

> **Lưu ý:**
> `arm.pwm_min_us`, `arm.pwm_max_us`, `arm.pwm_freq_hz` và `serial.mcu_watchdog_timeout_ms` được validate trên host
> nhưng **không được gửi xuống ESP32**: firmware có hằng số compile-time riêng.
> Do đó dải xung cần sửa **ở cả hai nơi**: **firmware quyết định xung thực tế**, JSON dùng để host validate
> và để `make calib` cùng tài liệu luôn nhất quán.

</details>

---

## 🎛️ Thiết kế điều khiển

> **Góc lệnh làm trạng thái · giới hạn tốc độ · đệm mềm cho hàm kẹp**

Servo SG90 **không phản hồi góc thực tế**, nên hệ thống không bao giờ quan sát được vị trí khớp thật.
Hai lựa chọn thiết kế dưới đây giữ cho dữ liệu huấn luyện vẫn nhất quán.

### 1. `state(t)` = góc lệnh cuối cùng (`action(t-1)`)

Trạng thái đưa vào policy là lệnh trước đó, không phải giá trị đo. Điều này chỉ phản ánh đúng nếu servo
có thể đạt tới lệnh trong một tick điều khiển, vì vậy lệnh được **giới hạn tốc độ theo từng tick** (`max_step`).

```mermaid
flowchart LR
    A["Tốc độ SG90<br/>600 deg/s"] --> B["Chuyển động tối đa mỗi tick 40 ms<br/>= 24 deg (giới hạn trên)"]
    B --> C["max_step mặc định<br/>[10, 10, 10, 10] deg<br/>= 24 x hệ số an toàn 0.41666"]
    C --> D["Servo hoàn thành trước tick kế tiếp<br/>command(t-1) ≈ vị trí thực ✅"]
```

* Tốc độ SG90 khoảng `60 deg / 0.1 s` (`600 deg/s`), tức tối đa `24 deg` mỗi tick `40 ms` ở 25 Hz.
* Giới hạn mặc định `[10, 10, 10, 10]` deg bằng `24 deg x velocity_safety_factor` (`0.41666`), tức **thấp hơn
  đáng kể** giới hạn `24 deg` để dự phòng tải và sụt áp.
* **Cùng giới hạn** được áp dụng khi teleop (thu dữ liệu) và khi triển khai tự hành, nên các cặp
  `action`/`state` ghi được luôn khớp với những gì policy có thể tạo ra khi chạy.

### 2. Đệm mềm trên hàm kẹp

Khi kẹp vào vật, servo bị chặn và không đạt được góc đã lệnh. Giá trị lệnh (đóng vai trò "trạng thái")
sẽ lệch dần khỏi góc thật trong khi servo vẫn ép mạnh vào vật.

Dán một lớp đàn hồi (xốp, mút hoặc cao su) lên mặt hàm kẹp cho phép hàm tiếp tục tiến thêm một chút khi
lớp đệm nén lại. Điều này:

* giữ góc lệnh gần với góc thực,
* giảm nguy cơ quá tải / stall current,
* tránh sai lệch lớn giữa `action` và `state` ngay tại thời điểm kẹp.

Cách này làm giảm chứ không loại bỏ hoàn toàn sai lệch, nên **cần giữ độ dày lớp đệm nhất quán giữa
lúc thu dữ liệu và lúc triển khai**.

> [!IMPORTANT]
> **Các giá trị cần hiệu chỉnh sau khi calib.** Dải khớp, tư thế Home và `max_step` mỗi tick trong tài liệu này là
> **giá trị mặc định cho cánh tay của tác giả**, có thể bỏ qua điều chỉnh thông số nếu đã lắp robot đúng quy trình hướng dẫn.
>
> Cần chạy `make calib` trên cánh tay thực tế và cập nhật `robot_config.json` tương ứng. Calib lưu giới hạn khớp,
> còn `max_step` do người dùng chọn dựa trên tốc độ servo ở trên (giữ dưới
> `servo_speed x tick_period x velocity_safety_factor`).
>
> Thực hiện việc này **trước khi** thu dữ liệu để mọi episode đều được ghi trong giới hạn cuối cùng.
> Các giá trị này được các node phía host đọc; script huấn luyện trên Kaggle không sử dụng chúng.

---

## 📜 Giao tiếp & đặc tả

### Giao thức nhị phân trên đường serial

`protocol.py` ⇄ `firmware/main.cpp`

**Khung truyền (6 byte)**

| Byte 0 | Byte 1 | Byte 2 | Byte 3 | Byte 4 | Byte 5 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `0xAA` | `s0` | `s1` | `s2` | `s3` | `crc8` |
| header | khớp 0 | khớp 1 | khớp 2 | khớp 3 | checksum |

* `s_i` là `uint8`, được clamp trong `[0, 180]`.
* `crc8`: đa thức `0x07`, giá trị khởi tạo `0x00`, MSB-first, tính trên toàn bộ 5 byte trước đó `[0xAA, s0, s1, s2, s3]`.

**Khung mẫu để kiểm tra (test vector)** (được `protocol.py` và `firmware/main.cpp` cùng xác nhận)

| Tư thế | Góc | Khung truyền |
| :-- | :-- | :-- |
| Home | `[90, 90, 90, 0]` | `AA 5A 5A 5A 00 63` |
| Zeros | `[0, 0, 0, 0]` | `AA 00 00 00 00 2E` |
| Max | `[180, 180, 180, 180]` | `AA B4 B4 B4 B4 B1` |

### Đặc tả tensor ONNX

`step4_train_act.py` ⇄ `policy_runner.py`

| Tensor | Tên | Dtype | Shape | Chuẩn hoá |
| :-- | :-- | :-- | :-- | :-- |
| **Input 0** | `observation.images.main` | `float32` | `[B, 1, 3, 288, 352]` | RGB ImageNet `(x/255 - mean) / std` |
| **Input 1** | `observation.state` | `float32` | `[B, 1, 4]` | `(deg - state_mean) / max(state_std, 1e-6)` |
| **Output 0** | `action` | `float32` | `[B, chunk_size, 4]` — `chunk_size = 18` với cấu hình hiện tại | `pred * action_std + action_mean` (deg) |

---

## ✅ Kiểm chứng & kết quả (Acceptance Gates)

| Gate | Chỉ số mục tiêu | Cách kiểm chứng | Trạng thái |
| :-- | :-- | :-- | :-: |
| **1 · CI offline** | `ruff` + `mypy` + 4 tier `pytest`/`Hypothesis` đạt 100 % khi không có phần cứng | `make dev-check` | ✅ **Đạt** |
| **2 · Bring-up và overfit-N** | Dải servo an toàn sau calib; overfit 3 episode `ValMAE < 1.5 deg` | `make test-hw` · `make calib` · `make overfit` | ✅ **Đạt** *(HIL / Sim)* |
| **3 · Độ trễ thời gian thực** | Vòng điều khiển `25.0 Hz` (`40.0 ms`); ONNX CPU `p95 <= 100.0 ms` (bất đồng bộ, có bù trễ) | `make test-policy` | ✅ **Đạt** *(`~25 ms`)* |
| **4 · Xử lý lỗi an toàn** | `hold_position()` trong `<= 500 ms` (MCU) / `<= 1200 ms` (host) | Bộ test fault-injection và thử rút cáp | ✅ **Đạt** |
| **5 · Nhiệm vụ hoàn chỉnh (end-to-end)** | Gắp-đặt vật tự hành `>= 80%` (`>= 8/10` lần) | `make deploy-check` | ✅ **Đạt** |

---

## 🗂️ Cấu trúc repo

```text
cheap_arm_act/
├── README.md                    # Tài liệu cộng đồng và kiến trúc
├── Makefile                     # Zero-flag workflow automation (30 target, xem `make help`)
├── Dockerfile                   # Multi-stage ROS 2 Humble (base → dev / builder → runtime)
├── docker-compose.yml           # Stack dev & CI offline (service: vla_arm)
├── docker-compose.hw.yml        # Overlay phần cứng (/dev/ttyUSB0, host network cho IP camera)
├── docker-compose.gpu.yml       # Overlay NVIDIA GPU (tuỳ chọn)
├── requirements.txt             # Phụ thuộc runtime + test (pinned)
├── requirements-local_train.txt # Bổ sung torch CPU + onnxscript cho huấn luyện cục bộ
├── pyproject.toml               # Cấu hình pytest/coverage/ruff
├── project_blueprint.txt        # SSOT thiết kế — chỉ dành cho maintainer
├── .github/workflows/ci.yml     # GitHub Actions: compose-check + ruff + mypy + 4 tier pytest
│
├── docs/                        # Ảnh/GIF cho README
│   ├── demo.gif                 #   video demo chạy thật
│   ├── assembly/*.jpg           #   ảnh minh hoạ lắp ráp (base/shoulder/elbow/gripper)
│   └── wiring/*.jpg             #   ảnh nối servo và jumper trên board mở rộng
│
├── firmware/                    # Firmware ESP32 thuần ESP-IDF / FreeRTOS
│   ├── platformio.ini           #   board esp32dev, framework espidf
│   ├── sdkconfig.esp32dev       #   cấu hình ESP-IDF được lưu để build reproducible
│   ├── main.cpp                 #   LEDC PWM + parser CRC-8 + watchdog
│   └── CMakeLists.txt, src/
│
├── scripts/                     # Toàn bộ pipeline (chạy trong container)
│   ├── step1_test_hardware.py   #   Gate 2a: serial + servo + camera
│   ├── step2_calib_hardware.py  #   Gate 2b: hiệu chuẩn tương tác 25 Hz
│   ├── step3_0_analyze_raw_data.py # `make recommend`
│   ├── step3_convert_lerobot.py #   LeRobot v2.1 + train-only stats + audit
│   ├── step4_train_act.py       #   Huấn luyện ACT + xuất ONNX
│   └── step5_test_policy.py     #   Gate 3: ONNX promotion gate
│
└── src/vla_arm_nodes/           # Package ROS 2 (ament_python)
    ├── config/robot_config.json #   ⭐ Nguồn cấu hình duy nhất
    ├── models/                  #   đặt cheap_arm_act.onnx tại đây (không commit)
    ├── launch/                  #   collect.launch.py, deploy.launch.py
    ├── vla_arm_nodes/           #   lõi lục giác + 3 node ROS 2
    │   ├── config_schema.py     #     schema Pydantic (không import rclpy)
    │   ├── protocol.py          #     giao thức CRC-8
    │   ├── arm_controller.py    #     giới hạn tốc độ và không gian làm việc
    │   ├── policy_runner.py     #     ONNX Runtime zero-alloc
    │   ├── ports.py, adapters.py#     ports & adapters
    │   └── *_node.py            #     data_collector / mcu_writer / vla_inference
    └── test/                    #   4 tier kiểm thử offline (tier 1-4)
```

> [!NOTE]
> Các thư mục **không** được đưa vào git (đã có trong `.gitignore`): `dataset_raw/`, `lerobot_dataset/`,
> `act_outputs/`, `runs/`, `build/`, `install/`, `log/`, `*.onnx`, `*.pt`.

---

## 🩺 Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách khắc phục |
| :-- | :-- |
| WSL 2 không thấy `/dev/ttyUSB0` | Mỗi lần cắm lại ESP32, chạy trong **PowerShell có quyền Administrator**: `usbipd attach --wsl --busid <BUSID>` |
| Camera không mở hoặc frame quá cũ | Sai URL trong **IP Camera Lite**, khác mạng LAN, hoặc không đúng `352x288 @ 25 fps`. Schema **từ chối** `/dev/video*` — chỉ dùng camera IP |
| `ONNX model not found` | Chưa có model: sao chép `cheap_arm_act.onnx` vào `src/vla_arm_nodes/models/` rồi chạy `make clean && make build` |
| `ModuleNotFoundError: torch` | Huấn luyện cục bộ cần `make install-train` (cài **trong container**) |
| Servo rè / nóng / gãy răng | Sai **dải xung PWM** (thử `1000–2000 us`), thiếu **nguồn 5V ngoài và GND chung**, hoặc `max_step_per_tick` quá cao |

---

## 📚 Trích dẫn

Nếu dự án được áp dụng và tham khảo trong đồ án hoặc công trình nghiên cứu, có thể trích dẫn theo metadata
trong `CITATION.cff` (GitHub hiển thị nút **“Cite this repository”** ở thanh bên).

---

## 📄 Giấy phép

Phát hành theo **Apache License 2.0** — xem [`LICENSE`](LICENSE).

Người dùng được phép sử dụng cho mục đích cá nhân, học tập, nghiên cứu và thương mại; được sửa đổi,
phân phối lại, chia sẻ nguyên bản hoặc bản đã chỉnh sửa. Điều kiện áp dụng gồm việc giữ nguyên phần
copyright và bản giấy phép, ghi rõ các thay đổi đã thực hiện, cùng điều khoản bảo vệ patent dành cho
người dùng.

> [!WARNING]
> **An toàn là trách nhiệm của người vận hành.** Đây là dự án giáo dục cho cánh tay servo tự chế;
> cần cấp nguồn servo bằng nguồn 5V riêng đủ dòng, giữ GND chung, và không vận hành cánh tay
> không giám sát gần người hoặc vật dễ vỡ.

---

<div align="center">

**Dự án mã nguồn mở giúp tiếp cận robot VLA với chi phí thấp và dễ dàng làm lại. ⭐ Star repo nếu hữu ích!**

</div>
