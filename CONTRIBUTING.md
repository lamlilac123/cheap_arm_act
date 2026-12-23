# Contributing to `cheap_arm_act`

Cảm ơn bạn đã quan tâm! Dự án này hướng tới việc giữ **VLA robotics ở mức chi phí thấp nhất có thể
và tái lập được 100 %**, nên mọi đóng góp đều phải giữ được 4 tính chất:

1. **Offline-first** — `make dev-check` phải chạy xanh khi **không cắm phần cứng nào**.
2. **Hexagonal core** — `config_schema.py`, `protocol.py`, `arm_controller.py`, `policy_runner.py`
   **không** được import `rclpy`, `serial`, `torch`, và không gọi `cv2.imshow`.
3. **Single Source of Truth** — mọi tham số runtime đọc từ `src/vla_arm_nodes/config/robot_config.json`,
   không hard-code trong node/script.
4. **An toàn trước tiên** — mọi thay đổi liên quan chuyển động phải giữ watchdog, clamp tốc độ
   và clamp workspace.

---

## 🛠️ Môi trường phát triển

Mọi thứ chạy trong container ROS 2 Humble (không cần cài ROS trên host):

```bash
make dev-check     # build container + colcon + ruff + mypy + 4-tier pytest
make shell         # bash trong container
```

> Trước khi sửa code (nhất là khi dùng coding agent), đọc `AGENTS.md`: file đó ghim lệnh, contracts,
> số liệu đã kiểm chứng và danh sách `Open DEFERRED_CALIB` — những mục chưa đo được và hành động bị chặn
> cho tới khi hiệu chuẩn xong.

| Lệnh | Dùng để |
| :-- | :-- |
| `make lint` · `make format` | `ruff check` · tự sửa format |
| `make typecheck` | `mypy src/ scripts/` |
| `make test` | pytest + coverage (gate **75 %**) |
| `make ci` | lint + typecheck + test |

> Trên Windows, dùng **WSL 2**. Cần phần cứng: `make hw-prep` (ESP32) — xem README.

---

## 🔀 Quy trình gửi PR

1. **Mở issue trước** với thay đổi lớn (kiến trúc, protocol, format dataset, hyperparameter).
2. Fork → tạo branch: `feat/<mô-tả>`, `fix/<mô-tả>`, `docs/<mô-tả>`.
3. Code + test. **Bắt buộc** `make ci` xanh trước khi mở PR.
4. PR mô tả rõ: **vấn đề → cách sửa → cách kiểm chứng** (kèm log/lệnh đã chạy).

### Checklist trước khi mở PR

- [ ] `make ci` xanh (ruff + mypy + pytest ≥ 75 % coverage)
- [ ] Test mới cho logic mới (đặt trong `src/vla_arm_nodes/test/test_tier*.py`)
- [ ] Không có import `rclpy`/`serial`/`torch` trong 4 module lõi
- [ ] Không hard-code tham số runtime (đọc từ `robot_config.json`)
- [ ] Nếu sửa **wire protocol** hoặc hằng số firmware → cập nhật **cả**
      `protocol.py` ↔ `firmware/main.cpp` và 3 golden vector trong README
- [ ] Nếu sửa **hợp đồng ONNX** → cập nhật `step4_train_act.py`, `policy_runner.py`,
      `test_tier3_policy_parity.py` và bảng "ONNX Tensor Contract" trong README
- [ ] Commit message theo dạng `[Feat|Fix|Docs|Test|Refactor] mô tả ngắn`

---

## 🎯 Những đóng góp được hoan nghênh nhất

- **Báo lỗi tái lập được** (kèm `make ci` output, log node, phiên bản OS/ESP32)
- **Cải thiện độ ổn định**: reconnect camera, jitter serial, mất gói CRC
- **Chất lượng dữ liệu**: augmentation, trim idle, chiến lược split
- **Tài liệu**: ảnh lắp ráp rõ hơn, video demo, bản dịch
- **Phần cứng thay thế**: servo khác (nhớ ghi rõ dải xung PWM), ESP32-S3/C3
- **Hiệu năng**: giảm p95 latency, giảm RAM khi train

## 🚫 Những gì sẽ bị từ chối

- Thêm dependency nặng không cần thiết, hoặc phá tính "chạy được trên laptop CPU"
- Bỏ qua test/coverage, hoặc sửa test để pass thay vì sửa code
- Đưa dữ liệu cá nhân, model `.onnx`, dataset, file build vào git
- Thay đổi làm mất tính tất định (seed cố định, thứ tự episode, thứ tự split)

---

## 📜 License

Khi đóng góp, bạn đồng ý phần đóng góp của mình được phát hành theo **Apache-2.0** (xem `LICENSE`).
