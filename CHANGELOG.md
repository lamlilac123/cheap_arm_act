# Changelog

Mọi thay đổi đáng chú ý của dự án được ghi ở đây.
Định dạng theo [Keep a Changelog](https://keepachangelog.com/vi/1.1.0/),
phiên bản theo [Semantic Versioning](https://semver.org/lang/vi/).

---

## [Unreleased]

### Thêm mới

- **`AGENTS.md`** — bản tóm tắt facts cho coding agent: lệnh `make`, layout, contracts (wire / ONNX /
  dataset), các số liệu đã đối chiếu `robot_config.json` + `firmware/main.cpp`, quyết định và bẫy đã
  trả giá, cùng danh sách **Open DEFERRED_CALIB** (mục chưa đo được + hành động bị chặn). Chỉ là tài
  liệu, không thay đổi hành vi runtime.

### Thay đổi

- **Mặc định train full chọn theo tổng optimizer step thay vì epoch**: `--epochs 31`, `--min-epochs 19`,
  `--patience 12`, `--ema-decay 0.997`, `--max-minutes 90` (README + `make train`). `steps/ep` phụ thuộc
  số frame nên một con số epoch cố định cho ra lượng cập nhật rất khác nhau giữa các dataset.
- **Thêm `--min-delta`** (mặc định `0.0` = hành vi cũ): chỉ tính best mới khi metric tốt hơn ≥ delta
  tương đối. Trước đây `is_best = curr < best` tuyệt đối nên nhiễu val (~0.5%) reset `--patience` và có
  thể export nhầm checkpoint may mắn.
- **Bốn cảnh báo chẩn đoán mới** cho các trường hợp tham số mất tác dụng:
  `[KL INERT]` (clamp free-bits bão hoà ⇒ gradient KL = 0 ⇒ `--kl-weight`/`--kl-warmup-epochs` vô hiệu),
  `[AUG HINT]` (`--cutout-prob` không tồn tại trên đường CPU augmentation),
  `[EMA HINT]` (`--ema-decay` lệch quá 0.002 so với `1 − 1/steps_per_epoch`), và
  `[EARLY-STOP HINT]` (dừng sớm khi LR còn > 20% base).
- **Log train gọn lại**: thay 4 dòng tag (`[CONFIG]`/`[DEVICE]`/`[REGULARIZATION]`/`[LR SCHEDULE]`) bằng
  panel `🦾 ACT TRAIN` 7 dòng; bảng epoch chỉ còn `ep/time/trL1/KL c/r/val°/near/best@ep src` (bỏ breakdown
  `d/g/v/io`, `ValL1`, chi tiết ema/raw); panel `🏁 TRAIN DONE` thay dòng `[DONE]`; thêm `[PARAMS]` chỉ in
  các cờ khác default. Layout cố định 79 cột để không wrap trong `docker compose exec` (non-TTY).

- **EMA decay mặc định cho train full: `0.999` → `0.997`** (áp dụng cho cả lệnh Kaggle trong README và
  `make train`). ONNX xuất ra chính trọng số EMA, nên cửa sổ EMA phải xấp xỉ **một epoch**:
  `decay ≈ 1 − 1/steps_per_epoch` (`steps/ep ≈ 390` → `0.997`; `steps/ep ≈ 200` → `0.995`; `steps/ep ≥ 1000`
  → `0.999`). Giá trị cũ `0.999` (~1000 bước) làm trọng số EMA bị trễ trên dataset nhỏ và model xuất ra kém hơn.
  Script in `[EMA HINT]` khi giá trị truyền lệch quá `0.002` so với công thức trên — xem `steps/ep` ở panel
  `🦾 ACT TRAIN` để chọn.

---

## [1.0.0] — 2026-12-21

**Bản phát hành công khai đầu tiên** — hệ thống VLA/ACT 4-DOF hoàn chỉnh, tái lập được,
chi phí **< $15**, đã qua đủ 5 cổng kiểm thử.

### Thêm mới

- **Kiến trúc hexagonal** cho package ROS 2 `vla_arm_nodes`: 4 module lõi
  (`config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`) không import
  `rclpy`/`serial`/`torch` ⇒ test offline 100 %.
- **Thu thập dữ liệu teleop 25 Hz** (`data_collector_node`): ghi vào `dataset_raw/_staging/`
  rồi promote atomic, prompt lưu `y/n` và gán mode `1/2/3` (standard/recover/dagger).
- **Wire protocol CRC-8** (`0xAA` header, poly `0x07`, sliding resync) giữa host và ESP32,
  kèm 3 golden vector và test fuzz/property (Hypothesis).
- **Firmware thuần ESP-IDF + FreeRTOS** cho ESP32: 14-bit LEDC 50 Hz, clamp cứng theo joint limit,
  watchdog 500 ms **giữ nguyên PWM** (không snap về 0°), LED báo trạng thái 5 Hz.
- **Pipeline dữ liệu**: `make recommend` (gợi ý `chunk_size`/`exec_chunk_steps`/`max_idle_run`),
  `make convert-trim` (LeRobot v2.1 + MP4 + train-only stats + audit chống leakage + trim idle).
- **Train ACT** (`step4_train_act.py`): MobileNetV3-Small + CVAE + Transformer, AMP + EMA,
  augmentation GPU, early stopping, resume an toàn, xuất **một file ONNX self-contained**
  (16 `metadata_props`, không sidecar `.onnx.data`).
- **Suy luận biên** (`vla_inference_node`): vòng điều khiển 25 Hz, `InferenceWorker` bất đồng bộ
  có bù trễ, zero-allocation hot path, watchdog camera `1.2 s` / AI `1.0 s`, grace `3.0 s`.
- **An toàn hai phía**: host clamp tốc độ + workspace + từ chối `NaN/Inf`; MCU tự clamp và
  watchdog riêng ⇒ mất một bên vẫn về trạng thái an toàn.
- **Về Home bằng phím `r`** khi deploy (debounce `0.35 s`, settle `1.0 s`, huỷ inference đang bay).
- **Ghi hình tự động** khi deploy: `act_outputs/deploy_videos/*.mp4` + sidecar `.json`
  (fps thực, dropped frames, số lần HOLD/home), ghi bất đồng bộ không rớt nhịp.
- **5 cổng nghiệm thu**: offline CI, bring-up + overfit (`ValMAE < 1.5°`), latency
  (`p95 ≤ 100 ms`), fail-safe (`≤ 500 ms` MCU / `≤ 1200 ms` host), task end-to-end (`≥ 80 %`).
- **Hạ tầng**: Docker Compose (base/hw/gpu), 29 target `make`, GitHub Actions CI,
  4-tier test (`tier1` schema · `tier2` Hypothesis · `tier3` ONNX parity · `tier4` fault injection).
- **Tài liệu**: README bilingual, hướng dẫn lắp ráp có ảnh từng khớp, hướng dẫn đổi dải xung PWM,
  `CONTRIBUTING.md`, `LICENSE` (Apache-2.0), `CITATION.cff`.

### Đã sửa

- Đồng bộ ngưỡng Gate 3 trong `Makefile`/docstring về đúng `p95 ≤ 100 ms` (trước ghi `30 ms`).
- Log khởi động firmware in đúng `HOME_ANGLES` thay vì giá trị cũ `[90, 90, 90, 0]`.
- README: `chunk_size`/`exec_chunk_steps` lấy theo `robot_config.json` (18/11) thay vì hard-code `20`/`11`.
- README: mô tả đúng việc firmware clamp compile-time và **phải khớp** `robot_config.json`.
- README: sửa anchor hỏng `#-training-on-kaggle`, `make convert` → `make convert-trim`,
  bảng 50 training flag khớp `argparse`.
- `data_collector_node`: comment tiếng Việt → tiếng Anh cho đồng nhất codebase.

### Ghi chú

- Model `.onnx`, dataset, checkpoint **không** nằm trong git — xem README mục *Deploy*.
- Giá trị joint limit/home/max-step trong repo là của cánh tay tác giả; hãy chạy `make calib`
  cho cánh tay của bạn.

---

[1.0.0]: https://github.com/lamlilac123/cheap_arm_act/releases/tag/v1.0.0
