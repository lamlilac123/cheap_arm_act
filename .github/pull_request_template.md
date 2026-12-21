## Vấn đề là gì?

<!-- Mô tả ngắn: lỗi gì / thiếu gì / muốn cải thiện gì. Link tới issue nếu có. -->

## Đã thay đổi gì?

<!-- Tóm tắt thay đổi theo file/khu vực. Nêu rõ nếu có thay đổi hợp đồng (protocol, ONNX, dataset). -->

## Kiểm chứng thế nào?

<!-- Dán lệnh + kết quả thật, ví dụ:
- `make ci` → ruff/mypy OK, pytest 69 passed, coverage 81 %
- `make test-hw` → serial OK, 4 servo OK, camera 25 fps
- `make overfit` → ValMAE 0.9°
-->

## Checklist

- [ ] `make ci` xanh (ruff + mypy + pytest, coverage ≥ 75 %)
- [ ] Có test mới cho logic mới (nếu áp dụng)
- [ ] Không import `rclpy`/`serial`/`torch` trong 4 module lõi
- [ ] Không hard-code tham số runtime (đọc từ `robot_config.json`)
- [ ] Nếu đổi wire protocol: cập nhật `protocol.py` + `firmware/main.cpp` + golden vector
- [ ] Nếu đổi hợp đồng ONNX: cập nhật `step4_train_act.py` + `policy_runner.py` + test tier 3
- [ ] Đã cập nhật README/CHANGELOG nếu hành vi người dùng thay đổi
