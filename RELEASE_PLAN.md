# 🚀 RELEASE_PLAN — Đưa `cheap_arm_act` ra public (community-ready)

> File làm việc nội bộ. **Không commit file này** (hoặc đổi tên thành `ROADMAP.md` nếu muốn giữ).
> Mọi thay đổi trong kế hoạch này **KHÔNG** đụng vào logic robot, `robot_config.json`, firmware
> runtime, wire protocol, hay hợp đồng ONNX.

| | |
| :-- | :-- |
| Ngày lập kế hoạch | 2025-12-21 |
| Repo | `git@github.com:lamlilac123/cheap_arm_act.git` (nhánh `main`, đã sync `origin/main`) |
| Trạng thái working tree | clean (`git status` rỗng) |
| Số file tracked | 52 · tổng ~9.7 MB (lớn nhất: `docs/demo.gif` 8.4 MB) |

---

## 0. Trạng thái xác minh hiện tại (bằng chứng thực tế)

Máy này **không** cài ROS 2 / rclpy, và Docker Desktop **chưa bật WSL integration**
(`docker` → "could not be found in this WSL 2 distro"). Vì vậy tôi đã tạo một venv tạm
`/tmp/.vla_venv` cài đúng `requirements.txt` để chạy được 3/4 cổng offline:

| Kiểm tra | Lệnh | Kết quả |
| :-- | :-- | :-- |
| Lint | `ruff check .` | ✅ `All checks passed!` |
| Format | `ruff format --check .` | ✅ `23 files already formatted` |
| Typecheck | `mypy --ignore-missing-imports --explicit-package-bases src/.../vla_arm_nodes scripts` | ✅ `Success: no issues found in 16 source files` |
| Tests | `pytest src/vla_arm_nodes/test` | ✅ `56 passed, 15 skipped` (skip: 13 test cần `rclpy`, 2 cần `torch`) |
| Coverage ≥ 75 % | (trong container) | ⚠️ **chưa xác minh được ở đây** — 3 node ROS (`data_collector`, `mcu_writer`, `vla_inference`) chỉ được cover khi có `rclpy`, nên local chỉ đạt 34.8 %. Trong container `make dev-check` mới là nơi cổng này thật sự chạy. |
| `docker compose config -q` | `make compose-check` | ✅ 3/3 overlay hợp lệ (Docker đã bật) |
| 4-tier tests **trong container** (có rclpy) | `make ci` | ✅ **69 passed, 2 skipped**, coverage **81.13 %** ≥ 75 % |
| Firmware build | `cd firmware && pio run` | ✅ SUCCESS (RAM 3.5 %, Flash 20.1 %) |

👉 **Docker đã bật → baseline XANH đã có** (`make ci` 69 passed / coverage 81.13 %). Từ giờ mỗi batch
tôi sẽ chạy lại **trong container** (`ruff` + `mypy` + `pytest` có rclpy) và `pio run` nếu có sửa firmware.
**Không cần cài rclpy trên host** — xem §7.0.

> Ghi chú: file `.coverage` ở root đã bị lần chạy local của tôi ghi đè (file này nằm trong
> `.gitignore`, không ảnh hưởng repo).

---

## 1. Nguyên tắc thực hiện (đúng như bạn yêu cầu)

1. **Không sửa**: `robot_config.json`, `protocol.py` (giá trị), `arm_controller.py`, `policy_runner.py`,
   `adapters.py`, `vla_inference_node.py`, `data_collector_node.py`, `mcu_writer_node.py`,
   `firmware/main.cpp` (trừ **1 dòng log**), `scripts/step1/2/3/4/5` (trừ **docstring/comment**),
   `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose*.yml`.
2. Chỉ sửa **tài liệu, comment, docstring, siêu dữ liệu repo** (LICENSE/CONTRIBUTING/…), `.gitignore`/`.dockerignore`.
3. **Mỗi batch = 1 nhóm file liên quan** → dừng lại, tôi giải thích + tóm tắt diff → bạn OK → tôi commit → batch tiếp.
4. Mỗi batch đều chạy lại `ruff` / `ruff format --check` / `mypy` / `pytest` (venv tạm) trước khi commit.
5. Không bao giờ `push` khi chưa được bạn cho phép. Không xoá branch/remote khi chưa xác nhận.

---

## 2. Bảng tổng hợp phát hiện (ưu tiên)

Mức độ: 🔴 sai sự thật (người đọc làm theo sẽ lỗi) · 🟠 thiếu/không nhất quán · 🟢 polish.

### 2.1 README lệch so với code/config

| ID | Vị trí | Vấn đề | Mức | Batch |
| -- | :-- | :-- | :-: | :-: |
| R1 | `README.md:22` | Anchor `#-bill-of-materials--15` gần như chắc chắn **hỏng** (tiêu đề `## 🧾 Bill of Materials (< $15)` → slug sinh ra `bill-of-materials---15`, 3 gạch) | 🟠 | B2 |
| R2 | `README.md:68` | `### (B) Leakage-Free Training & Export · make recommend → make convert-trim → …` thiếu backtick, chữ không đồng nhất style các heading khác | 🟢 | B2 |
| R3 | `README.md:72-73` | Mermaid có tiếng Việt trong sơ đồ — **GIỮ NGUYÊN** (Q5: phần quan trọng ưu tiên tiếng Việt) | ✅ | — |
| R4 | `README.md:538, 635` | `chunk_size (default 20)` và ONNX output `[B, 20, 4]` — **sai**: schema default `15` (`config_schema.py:398`), JSON SSOT = `18`, blueprint ghi `20`. Sẽ gây train/deploy lệch horizon | 🔴 | B2 |
| R5 | `README.md:539` | `exec_chunk_steps (default 11)` — schema default là `None` → tự bằng `chunk_size`; `11` chỉ là giá trị trong JSON hiện tại | 🟠 | B2 |
| R6 | `README.md:554` | Cam kết **sai**: "`HOME_ANGLES`, `JOINT_MIN`, `JOINT_MAX` … là full safe SG90 envelope và được so với Python defaults". Thực tế firmware `main.cpp:41-43` = `{70,40,120,5}` / `{0,40,115,5}` / `{140,100,165,20}` = **đúng bằng `robot_config.json`**, và `test_tier3:...test_protocol_and_config_constants_match_firmware_main_cpp` assert bằng nhau ⇒ người dùng đổi config mà không sửa firmware sẽ hiểu sai | 🔴 | B2 |
| R7 | `README.md:364` | `make convert-trim` mô tả "remove same frames (**max 3** same frame)" nhưng `robot_config.json` đặt `max_idle_run = 4` và Makefile đọc từ JSON | 🟠 | B2 |
| R8 | `README.md:375-381` | Phần **Local Training** thiếu bước `make install-train` (torch CPU + onnxscript). Ai làm theo sẽ `ModuleNotFoundError: torch` | 🔴 | B3 |
| R9 | `README.md:465-500` | Bảng "All training flags": cột *Default* sai so với `argparse` (`--dataset-dir/--output-dir/--onnx-out/--epochs` không "Required"; `--jitter-frac 0.02`; `--kl-free-bits 0.0`; `--vel-weight 0.25`; `--near-k 5`; `--state-noise-std 0.02`) và **thiếu 14 flag** (`--config`, `--overfit-n`, `--resume`, `--extra-epochs`, `--reset-*`, `--freeze-backbone-stages`, `--max-minutes`, `--no-bn-recalib`, `--cpu-aug`, `--viz-samples`, `--viz-min-gap`, `--num-workers`, `--compile`) | 🟠 | B3 |
| R10 | `README.md:428-431` | Comment tiếng Việt trong block lệnh Kaggle — **GIỮ NGUYÊN** (Q5) | ✅ | — |
| R11 | `README.md:314` (Wiring→assembly) | README không nhắc `pio` (**PlatformIO**) là điều kiện tiên quyết để flash firmware | 🟠 | B3 |
| R12 | `README.md` (toàn bộ) | **Thiếu mục "Make targets"**: `up`, `up-hw`, `up-gpu`, `down`, `shell`, `lint`, `format`, `typecheck`, `test`, `ci`, `compose-check`, `ensure-hw`, `verify-data`, `install-train`, `deploy` — 15/32 target chưa được nhắc | 🟠 | B4 |
| R13 | `README.md` | **Thiếu** tính năng deploy: phím `r` homing (debounce 0.35 s, settle 1.0 s), ghi video async vào `act_outputs/deploy_videos/*.mp4` + sidecar `.json`, các param ROS `record_video` / `video_dir` / `video_overlay` / `video_codec` / `enable_home_hotkey` / `home_settle_s` (node khai báo ở `vla_inference_node.py:817-845` nhưng launch chưa expose) | 🟠 | B4 |
| R14 | `README.md` | **Thiếu** luồng sau khi thu episode: prompt `Save? y/n`, prompt chọn `1/2/3` (standard/recover/dagger) → ghi `mode.txt` — chính là input cho stratified split ở `step3_convert.compute_stratified_episode_splits` | 🟠 | B4 |
| R15 | `README.md` (calib) | Bảng phím `make calib` thiếu `?` (help), `1..4` (chọn khớp), `+`/`-` (đổi `max_step_per_tick`), `c` (benchmark camera FPS), `p` (preview JSON) — có trong `step2_calib_hardware.py:350-455` | 🟠 | B4 |
| R16 | `README.md:651` | Repo structure thiếu `docs/`, `requirements-local_train.txt`, `src/vla_arm_nodes/{models,test}`, và ghi `project_blueprint.txt` là SSOT (nên nói rõ chỉ dành cho maintainer) | 🟢 | B4 |
| R17 | `README.md` | **Thiếu** License section + `LICENSE` file, References/citation (ACT paper, LeRobot, ONNX Runtime), Troubleshooting/FAQ, Acknowledgements | 🟠 | B5 |
| R20 | `README.md:152` + cheat-sheet | **Thiếu hướng dẫn đổi dải xung PWM** khi servo không nhận `500–2500 us` (rất nhiều SG90 clone chỉ ăn `1000–2000 us`) → sai dải làm servo rè/nóng/gãy răng ngay ở `make test-hw` | 🔴 | B2 |
| R19 | `README.md:26` | **Anchor hỏng**: `[**Training**](#-training-on-kaggle)` nhưng heading là `## ☁️ Training on Kaggle (Recommended)` → slug `-training-on-kaggle-recommended`. (Phát hiện khi tôi viết slugger kiểm tra — 1/10 link nội bộ bị hỏng) | 🟠 | B2 |
| R18 | `README.md:540-548` | Cheat-sheet dùng `python3 scripts/step3_convert_lerobot.py --verify --overwrite` thay vì `make convert-trim` (không nhất quán với phần Quickstart) | 🟢 | B2 |

### 2.2 Code: comment/docstring lệch (không đổi logic)

| ID | Vị trí | Vấn đề | Mức | Batch |
| -- | :-- | :-- | :-: | :-: |
| C1 | `Makefile:187` | `test-policy: ## Gate 3: … CPU p95 <= 30ms latency` — **sai**, ngưỡng thật là **100.0 ms** (`step5_test_policy.py:76-81`) và blueprint Gate 3 ghi `<= 100.0 ms` | 🔴 | B1 |
| C2 | `scripts/step5_test_policy.py:404` | Docstring `_gate4… (…) enforce p95 <= 30.0 ms` — sai, default arg `100.0` | 🟠 | B1 |
| C3 | `scripts/step4_train_act.py:1` | `# File: scripts/step4_train_act_v2.py` — tên file sai (`step4_train_act.py`) | 🟢 | B1 |
| C4 | `src/vla_arm_nodes/test/test_tier3_policy_parity.py:71` | "all **13** metadata_props" — export thật ghi **16** key (13 bắt buộc + `train_mode`, `overfit_episodes`, `stats_source`) | 🟢 | B1 |
| C5 | `firmware/main.cpp:216` | Log khởi động in `(HOME=[90,90,90,0], WDT=500ms)` — giá trị cũ, thật là `{70,40,120,5}` | 🟠 | B1 |
| C6 | `src/vla_arm_nodes/vla_arm_nodes/data_collector_node.py:393` | Comment tiếng Việt `# Hủy lệnh về home nếu đang chạy dở` – lệch ngôn ngữ codebase | 🟢 | B1 |
| C7 | `scripts/step3_0_analyze_raw_data.py` | File duy nhất **không có** `# File:` header + module docstring; 25 dòng tiếng Việt; hard-code `CONFIG_PATH`/`RAW_DATASET_DIR_OVERRIDE`, **không** dùng `resolve_default_config_path()` + `load_config()` (pydantic) như 4 script còn lại; không có `--config` ⇒ không chạy được ngoài cwd repo | 🟠 | B6 (cần bạn duyệt) |

### 2.3 Repo hygiene / public-readiness

| ID | Vấn đề | Mức | Batch |
| -- | :-- | :-: | :-: |
| H1 | **Không có `LICENSE`** dù `package.xml` + `setup.py` ghi `Apache-2.0`. Repo public mà không có license = mặc định "all rights reserved", cộng đồng không dám dùng/fork | 🔴 | B5 |
| H2 | `.gitignore` thiếu `runs/` (thư mục learning-curve của `step4`) — hiện chỉ bị ignore *gián tiếp* qua `aug_sanity_grid.png`; lần train tới sinh `*.png` khác là bị commit nhầm | 🟠 | B7 |
| H3 | `.dockerignore` không loại `docs/` (8.4 MB gif) và `project_blueprint.txt` → build context nặng vô ích | 🟢 | B7 |
| H4 | Không có `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE`, `PULL_REQUEST_TEMPLATE` | 🟢 | B5 |
| H5 | Branch `README_revise` đã merge vào `main` nhưng còn tồn tại (local + remote) | 🟢 | B7 (cần xác nhận) |
| H6 | Lịch sử git còn blob `docs/final_product.gif` 42 MB (đã xoá khỏi HEAD) → `.git` 54 MB. Không chặn release (GitHub cho <100 MB/file) | 🟢 | không làm |
| H7 | `firmware/sdkconfig.esp32dev` (59 KB) đang được track: **giữ** (tốt cho reproducibility) nhưng nên ghi 1 dòng trong README/`firmware/README` | 🟢 | B4 |
| H8 | `robot_config.json` chứa IP LAN riêng `192.168.3.102`: vô hại, nhưng README nên nói "đây là IP mẫu của tác giả, hãy thay" | 🟢 | B2 |

### 2.4 Kết luận "đồng bộ" (sau khi đối chiếu từng con số)

**ĐÃ đồng bộ tốt** (không cần sửa): tốc độ 25 Hz/40 ms · `max_step_per_tick [10,10,10,10]` &
`velocity_safety_factor 0.41666` · watchdog host `1.2 s` camera / `1.0 s` AI / `3.0 s` grace ·
heartbeat `150 ms` · MCU watchdog `500 ms` · PWM `50 Hz 500–2500 us` · GPIO map (`14/27/26/25`, LED `2`) ·
frame 6 byte CRC-8 + 3 golden vector · split 80/10/10 vs 80/20 · `n_obs_steps 1` · ảnh `352x288 RGB` ·
`state(t)=action(t-1)` · key map `a/d/w/s/i/k/j/l` (5°/lần) · ngưỡng gate 1/2/4/5 · tên service/compose ·
biến env `VLA_ARM_*` · 16 key `metadata_props` · cấu trúc thư mục 4 tier test.

---

## 3. Quyết định đã chốt (2025-12-21)

| # | Quyết định | Ảnh hưởng tới |
| :-: | :-- | :-- |
| Q1 | ✅ README ghi `chunk_size` **theo `robot_config.json`** (hiện `18`), bỏ hẳn "default 20" | B2 |
| Q2 | ✅ **KHÔNG** đụng `config_schema.py` — default trong code chỉ là fallback generic cho SG90; README ghi 1 dòng giải thích | B2 |
| Q3 | ✅ Sửa `project_blueprint.txt` cho khớp dự án hiện tại (blueprint đã lâu không cập nhật) | B8 |
| Q4 | ✅ Hiện đại hoá **vỏ** `step3_0_analyze_raw_data.py` (giữ nguyên 100 % thuật toán) | B6 |
| Q5 | ✅ **Giữ bilingual**, và phần **quan trọng ghi bằng tiếng Việt** → **KHÔNG** dịch các đoạn VI sẵn có sang EN (R3, R10 bị huỷ); mọi mục mới (B4) viết giải thích tiếng Việt + thuật ngữ/lệnh tiếng Anh | B2, B4 |
| Q6 | ⏳ Chờ chốt giấy phép: `Apache-2.0` (khớp `package.xml`/`setup.py`) — chi tiết giải thích ở §3.1 | B5 |
| Q7 | ✅ Xoá branch `README_revise` (local + `origin`) | B7 |
| Q8 | ⏳ Chờ chốt: thêm `CITATION.cff` + `CHANGELOG.md` — chi tiết ở §3.2 | B5 |

### 3.1 Về license (Q6) — trả lời câu hỏi của bạn

Đúng, đây là chuyện **license**, và nó ảnh hưởng trực tiếp tới mong muốn "mọi người tự do dùng" của bạn:

- Repo **không có file `LICENSE`** ⇒ theo luật bản quyền (mặc định), tác giả giữ **toàn bộ quyền**.
  Người khác về mặt kỹ thuật vẫn fork được (GitHub cho phép), nhưng **về pháp lý họ không có
  quyền dùng/sửa/phân phối lại** code của bạn. Nhiều công ty/trường học **không dám** dùng repo
  không license. Đây là lý do repo 20 ⭐ mà chưa ai dùng lại nghiêm túc.
- Thêm license = trao quyền rõ ràng, **bạn vẫn giữ bản quyền**, không mất gì.

| | MIT | Apache-2.0 |
| :-- | :-- | :-- |
| Tự do dùng/sửa/bán | ✅ | ✅ |
| Phải giữ copyright + license | ✅ | ✅ |
| Bảo vệ patent cho người dùng | ❌ | ✅ |
| Độ dài / dễ hiểu | Ngắn nhất (~20 dòng) | Dài hơn (~200 dòng) |
| Khớp metadata hiện có | ❌ | ✅ (`package.xml`, `setup.py` đã ghi `Apache-2.0`) |

👉 **Đề xuất: `Apache-2.0`** (đúng như metadata đã khai, có bảo vệ patent, vẫn hoàn toàn tự do).
Nếu bạn thích ngắn gọn tối đa thì chọn MIT — tôi sửa `package.xml`/`setup.py` cho khớp.

### 3.2 CITATION.cff & CHANGELOG.md (Q8) là gì, có nên không?

- **`CITATION.cff`** = file text nhỏ nói "nếu dùng dự án này trong bài báo/đồ án, hãy cite như sau".
  GitHub tự hiện nút **"Cite this repository"** ở sidebar. Hữu ích cho repo giáo dục/robotics
  vì sinh viên hay phải trích dẫn. **Nên có** (5 phút, không ảnh hưởng code).
- **`CHANGELOG.md`** = danh sách thay đổi theo phiên bản (`v1.0.0 — 2025-12-21: initial public release…`).
  Giúp người dùng biết bản mình tải có gì mới, và giúp bạn viết GitHub Release notes.
  **Nên có** (ngắn, tôi tự tổng hợp từ git log).

Cả hai đều **không ảnh hưởng** code/cấu hình. Mặc định tôi sẽ làm ở B5 trừ khi bạn nói bỏ.

---

## 4. Kế hoạch theo batch (mỗi batch dừng để bạn review)

> Mỗi batch: tôi show **danh sách file + diff tóm tắt + lý do**, chạy verify, bạn OK thì tôi
> `git commit` (conventional commit, message song ngữ ngắn) rồi mới sang batch sau.
> Thứ tự được sắp sao cho batch sau không mâu thuẫn batch trước.

### B1 — Comment/docstring lệch sự thật (6 file, sửa ≤ 13 dòng) — ✅ **ĐÃ LÀM, chờ bạn duyệt commit**
**Files**: `Makefile`, `scripts/step5_test_policy.py`, `scripts/step4_train_act.py`,
`src/vla_arm_nodes/test/test_tier3_policy_parity.py`, `firmware/main.cpp`, `vla_arm_nodes/data_collector_node.py`

| ID | Sửa |
| -- | :-- |
| C1 | `Makefile:187` `p95 <= 30ms` → `p95 <= 100ms` |
| C2 | `step5_test_policy.py:404` `<= 30.0 ms` → `<= 100.0 ms (default)` |
| C3 | `step4_train_act.py:1` → `# File: scripts/step4_train_act.py` |
| C4 | `test_tier3:71` → "all 13 required metadata_props (+3 provenance keys)" |
| C5 | `firmware/main.cpp:216` → log dùng đúng `HOME_ANGLES` (xoá hard-code `[90,90,90,0]`) |
| C6 | `data_collector_node.py:393` → comment tiếng Anh |

**Rủi ro**: cực thấp — chỉ comment/string log. **Không** đổi byte nào của protocol/PWM.

**Đã verify (Docker đã bật)**:

| Cổng | Kết quả |
| :-- | :-- |
| `make compose-check` | ✅ 3/3 overlay hợp lệ |
| `ruff check` + `ruff format --check` | ✅ |
| `mypy` (src + scripts) | ✅ 16 files |
| `pytest` 4-tier **trong container** (có rclpy) | ✅ **69 passed, 2 skipped** (skip chỉ vì thiếu `torch`), coverage **81.13 %** ≥ 75 % |
| Firmware `pio run` (esp32dev) | ✅ **SUCCESS** — RAM 3.5 %, Flash 20.1 % ⇒ dòng log mới (`pdTICKS_TO_MS` + `static_cast`) biên dịch đúng |


### B2 — README: sửa các khẳng định SAI (R2, R4, R5, R6, R7, R18, R19, R20, H8) — ✅ **ĐÃ LÀM, chờ duyệt commit**
**Files**: `README.md`
- Anchor BOM: đổi tiêu đề `## 🧾 Bill of Materials (< $15)` → `## 🧾 Bill of Materials (Under $15)` + link `#-bill-of-materials-under-15` (slug chắc chắn đúng, không còn `<`/`$`).
- `(B)` heading: thêm backtick cho `make recommend`, `make convert-trim`, `step4_train_act.py`.
- `chunk_size`: bỏ "default 20", ghi "= `control.chunk_size` trong `robot_config.json` (hiện `18`); đây là giá trị **bắt buộc** phải khớp dataset + ONNX".
- ONNX table: `[B, 20, 4]` → `[B, chunk_size, 4]` (= `18` với config hiện tại).
- `exec_chunk_steps`: "default `11`" → "`robot_config.json` hiện `11` (in-code default = `chunk_size`)".
- `[!NOTE]` firmware: viết lại cho đúng: *"firmware hard-code `HOME_ANGLES/JOINT_MIN/JOINT_MAX` **trùng** `robot_config.json`; tier-3 test assert 2 bên bằng nhau. Nếu `make calib` đổi bounds, phải sửa `main.cpp` + re-flash, hoặc chấp nhận MCU clamp ở envelope cũ."*
- `convert-trim`: "max 3 same frame" → "`control.max_idle_run` trong `robot_config.json` (hiện `4`)".
- `robot_config.json` camera IP: thêm 1 dòng "(IP mẫu của tác giả — hãy thay bằng IP camera của bạn)".

**Verify**: (đã chạy) 50/50 flag argparse ↔ README, 29/29 make target ↔ Makefile, 11/11 anchor, fence cân bằng.
**Verify gốc**: script nhỏ tính GitHub slug cho mọi heading → assert mọi link nội bộ resolve; soát lại
không còn `20`/`max 3`/`full safe SG90 envelope`.

### B3 — README: bổ sung thiếu (R8, R9, R11) — ✅ **đã commit `4095624`**
**Files**: `README.md`
- Local Training: thêm `make install-train` (torch CPU) trước `make overfit`/`make train`.
- Bảng "All training flags": cột Default = đúng `argparse`, thêm 14 flag còn thiếu (mục "Advanced/Provenance"), ghi rõ `--config` optional + fallback `meta/info.json`.
- Firmware flash: thêm "cần PlatformIO (`pip install platformio` hoặc extension VSCode)".

**Verify**: đối chiếu tự động 2 chiều bằng script: parse `add_argument` trong `step4_train_act.py`
→ assert mọi flag xuất hiện trong README, và mọi flag trong README tồn tại trong script.

### B4 — README: bổ sung tính năng chưa tài liệu hoá (R12–R16, H7) — ✅ **đã commit `f660ea0`**
**Files**: `README.md`
- Mục mới `## 🧰 Make Targets` (bảng 32 target, cột "Cần phần cứng?").
- Mục mới `## 🎥 Deploy: hotkeys & video recording`: `r` homing (0.35 s debounce, 1 s settle), video `act_outputs/deploy_videos/`, param `record_video/video_dir/video_overlay/video_codec/enable_home_hotkey/home_settle_s`, sidecar `.json` (fps thực, angles, latency).
- Mục thu data: bảng phím đầy đủ + luồng prompt `y/n` và `1/2/3` (standard/recover/dagger) → `mode.txt` → ảnh hưởng stratified split.
- Bảng phím `make calib`: thêm `?`, `1..4`, `+`/`-`, `c`, `p`.
- Repo structure: thêm `docs/`, `models/`, `test/`, `requirements-local_train.txt`; ghi rõ `project_blueprint.txt` = maintainer-only.
- Ghi chú `firmware/sdkconfig.esp32dev` được track có chủ đích.

**Verify**: đối chiếu chéo với code — `grep` từng param ROS & từng phím để bảo đảm README không bịa.

### B5 — Hồ sơ cộng đồng (H1, H4, R17, Q6, Q8) — ✅ **đã commit `72745e7` + `47602a0`**
**Files mới**: `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`,
`.github/ISSUE_TEMPLATE/{bug_report,feature_request}.yml`, `.github/pull_request_template.md`
**Files sửa**: `README.md` (badge License, mục `## 📄 License`, `## 📚 References & Citation`,
`## 🩺 Troubleshooting / FAQ` ~10 lỗi thường gặp: `Could not open serial port`, quyền `dialout`,
ttyUSB0 không xuất hiện trong WSL (`usbipd`), camera không mở, `p95` fail, thiếu `.onnx`,
`ValMAE` không xuống, servo rè, `onnxruntime` provider).

**Verify**: license text đúng chuẩn Apache-2.0; mọi link nội bộ trong README resolve; YAML issue-template hợp lệ.

### B6 — `scripts/step3_0_analyze_raw_data.py` (C7) — ✅ **đã commit `b3933dc`**
**Files**: `scripts/step3_0_analyze_raw_data.py` (+ nếu cần: 1 dòng trong `Makefile`).
- Thêm `# File:` header + module docstring.
- Dịch 25 dòng tiếng Việt → tiếng Anh (print + comment), **giữ nguyên toàn bộ công thức/gợi ý**.
- Thêm `argparse`: `--config`, `--raw-dir`, `--idle-eps` (default y như hiện tại: `EPS=0.5`, `dataset_raw`).
- Dùng `resolve_default_config_path()` + `load_config()` từ package (đường dẫn SSOT), fallback vẫn chạy `make recommend` y như cũ.
**Ràng buộc**: `make recommend` (không tham số) phải cho **cùng kết quả** trước/sau — tôi sẽ so sánh output trên `dataset_raw/` hiện có để chứng minh.

### B7 — Hygiene (H2, H3, H5)
**Files**: `.gitignore` (+`runs/`, `*.jsonl`), `.dockerignore` (+`docs/`, `project_blueprint.txt`, `RELEASE_PLAN.md`).
**Tuỳ chọn**: xoá branch `README_revise` (local + remote) — chỉ khi bạn đồng ý.
**Verify**: `git status --short` vẫn sạch; `git check-ignore -v` đúng từng path.

### B8 — (tuỳ chọn, cần bạn duyệt) Đồng bộ blueprint & mở param cho launch
- Q3: bump `project_blueprint.txt` → `Version: 3.5` + sửa 3 dòng lệch.
- Thêm `DeclareLaunchArgument` cho `record_video`, `video_dir`, `enable_home_hotkey` trong
  `deploy.launch.py` (additive, default giữ nguyên hành vi). → **chỉ làm nếu bạn muốn**, vì đụng vào launch file.

---

## 5. Verify matrix (chạy lại sau MỖI batch)

| Cổng | Lệnh | Ở đâu |
| :-- | :-- | :-- |
| Lint + format | `ruff check . && ruff format --check .` | `/tmp/.vla_venv/bin` (đã sẵn) |
| Typecheck | `mypy --ignore-missing-imports --explicit-package-bases src/vla_arm_nodes/vla_arm_nodes scripts` | venv tạm |
| 4-tier tests | `pytest src/vla_arm_nodes/test` | venv tạm (56 passed / 15 skip) |
| Link/slug README | script Python tự viết trong `/tmp` | local |
| Flag-parity README↔argparse | script Python trong `/tmp` | local |
| Compose | `make compose-check` | **cần Docker** → nhờ bạn |
| Full CI | `make ci` (đã chạy) / `make dev-check` | ✅ container `cheap_arm_act:dev` đã hoạt động |
| ONNX gate | `make test-policy` | cần `src/vla_arm_nodes/models/cheap_arm_act.onnx` |

---

## 5.1 Trạng thái tiến độ (cập nhật 2026-12-21)

| Batch | Trạng thái | Commit |
| :-- | :-- | :-- |
| B1 comment/docstring sai | ✅ xong | `c5ea86b` |
| B2 README sửa số liệu sai | ✅ xong | `b5ea08c` |
| B3 README bổ sung thiếu | ✅ xong | `4095624` |
| B4 README tính năng chưa tài liệu hoá | ✅ xong | `f660ea0` |
| README gộp khối thu gọn | ✅ xong | `9dfb051` |
| B5 LICENSE/CONTRIBUTING/CHANGELOG/CITATION/template | ✅ xong | `72745e7` + `47602a0` |
| B6 `make recommend` gọn (chỉ 3 giá trị) | ✅ xong | `b3933dc` |
| README viết lại toàn bộ tiếng Việt | ✅ xong | `b93747f` |
| **B7 hygiene** (`.gitignore` runs/, `.dockerignore` docs/, xoá branch `README_revise`) | ⏳ **chưa làm** | — |
| **B8 blueprint v3.5** + (tuỳ chọn) launch param video | ⏳ **chưa làm** | — |
| Chỉnh tay tiếp theo của tác giả | 🖊️ tác giả tự sửa & commit | — |

## 6. Definition of Done (public release)

- [ ] B1–B5 (và tuỳ chọn B6–B8) đã commit, mỗi batch 1 commit sạch.
- [ ] `ruff` / `mypy` / `pytest` xanh sau batch cuối.
- [ ] `make dev-check` xanh trên máy bạn (Docker có ROS 2 + rclpy) — **bắt buộc** vì local không cover được 3 node ROS.
- [ ] Mọi link + anchor trong README resolve; mọi flag tài liệu hoá tồn tại; mọi số liệu khớp `robot_config.json`.
- [ ] `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, issue/PR template có mặt.
- [ ] `git tag v1.0.0` + GitHub Release (notes lấy từ `CHANGELOG.md`) — chỉ khi bạn đồng ý.
- [ ] Repo settings: description, topics (`robotics`, `vla`, `act`, `ros2`, `esp32`, `onnx`, `imitation-learning`), bật Discussions (tuỳ chọn).
- [ ] `RELEASE_PLAN.md`: xoá khỏi repo trước khi publish (hoặc đổi tên `ROADMAP.md` nếu bạn muốn giữ).

---

## 7. Ghi chú môi trường (để lần sau khỏi dò lại)

### 7.0 rclpy & torch: có cần cài trên host không? → **KHÔNG**
- `pip index versions rclpy` trên host = **"No matching distribution found"**. rclpy **không có trên PyPI**;
  nó chỉ được phát hành dạng gói apt gắn chết với (distro, phiên bản Python). ROS 2 Humble = Ubuntu 22.04 +
  Python 3.10, còn WSL này = **Ubuntu 24.04 + Python 3.12** ⇒ không thể cài, cài ép sẽ hỏng môi trường.
- rclpy **đã có sẵn trong container** `cheap_arm_act:dev` (ROS 2 Humble) — nơi duy nhất cần nó.
  Bằng chứng: 13 test `@pytest.mark.ros` (data_collector, mcu_writer, vla_inference) **PASSED** trong `make ci`.
- `torch`: **không** cần cho 4-tier gate (2 test chỉ bị skip). Chỉ cần nếu muốn train/deploy-gate
  ngay trên máy: `make install-train` (torch CPU + onnxscript, cài **trong container**).


- WSL 2 · Python 3.12.3 (`/usr/bin/python3`), **không** có ROS 2/rclpy/torch trên host.
- `python3` mặc định trong PATH = platformio penv → khi chạy tay phải gọi `/usr/bin/python3` hoặc venv tạm.
- Venv tạm dùng để verify: `/tmp/.vla_venv` (đã cài `requirements.txt` + `coverage`).
- Docker CLI có ở `/mnt/c/.../DockerDesktop/resources/bin/docker` nhưng WSL integration đang tắt.
- Config SSOT: `src/vla_arm_nodes/config/robot_config.json` (`chunk_size=18`, `exec_chunk_steps=11`, `max_idle_run=4`, camera `192.168.3.102:8081`).
- Git: `main` == `origin/main`, tree clean, branch phụ `README_revise` đã merge.
