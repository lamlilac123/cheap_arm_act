# File: Makefile
# Zero-flag, fail-fast task runner for cheap_arm_act (vla_arm_nodes)
# Camera URL is read directly from src/vla_arm_nodes/config/robot_config.json ("camera.source").

SHELL := /usr/bin/env bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

USER_UID := $(shell id -u)
USER_GID := $(shell id -g)
export USER_UID
export USER_GID

SERIAL_PORT ?= /dev/ttyUSB0
export SERIAL_PORT

COMPOSE_BASE := docker compose -f docker-compose.yml
COMPOSE_HW   := docker compose -f docker-compose.yml -f docker-compose.hw.yml
COMPOSE_GPU  := docker compose -f docker-compose.yml -f docker-compose.gpu.yml
SERVICE      := vla_arm
ENTRYPOINT   := /usr/local/bin/ros_entrypoint.sh
CONFIG_FILE := src/vla_arm_nodes/config/robot_config.json

EXEC_T       := $(COMPOSE_BASE) exec -T $(SERVICE) $(ENTRYPOINT)
EXEC_IT      := $(COMPOSE_BASE) exec $(SERVICE) $(ENTRYPOINT)
EXEC_GPU_T   := $(COMPOSE_GPU) exec -T $(SERVICE) $(ENTRYPOINT)

.PHONY: help up up-hw up-gpu down shell build clean \
	lint format typecheck test compose-check ci dev-check \
	hw-prep ensure-hw test-hw calib collect recommend convert-trim verify-data \
	install-train install-train-gpu overfit train test-policy deploy deploy-check


help: ## Show available targets
	@awk 'BEGIN {FS = ":.*##"; printf "\n\033[1mcheap_arm_act (vla_arm_nodes) - Available Commands\033[0m\n\n"} \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2 } \
		/^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@echo ""

##@ Container Lifecycle

up: ## Build and start base offline dev/CI container
	$(COMPOSE_BASE) up -d --build

up-hw: ## Start container with ESP32 serial & host-network IP camera overlay
	$(COMPOSE_HW) up -d --build

up-gpu: ## Start container with NVIDIA GPU overlay for local training
	$(COMPOSE_GPU) up -d --build

down: ## Stop and remove running containers
	$(COMPOSE_BASE) down --remove-orphans

shell: ## Open interactive ROS 2 bash shell inside running container
	$(EXEC_IT) bash

build: ## Build ROS 2 vla_arm_nodes package with colcon (--symlink-install)
	$(EXEC_T) colcon build --symlink-install --packages-select vla_arm_nodes

clean: ## Remove ROS 2 build outputs and Python lint/test caches
	rm -rf build/ install/ log/ .pytest_cache/ .mypy_cache/ .ruff_cache/ .hypothesis/ .coverage
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

##@ Quality & Offline CI Gates

compose-check: ## Validate Docker Compose base, hardware, and GPU YAML configs
	$(COMPOSE_BASE) config -q
	$(COMPOSE_HW) config -q
	$(COMPOSE_GPU) config -q
	@echo "[OK] All Docker Compose overlay configurations are valid."

lint: ## Run ruff linter and formatting check inside container
	$(EXEC_T) ruff check .
	$(EXEC_T) ruff format --check .

format: ## Auto-format code and fix safe ruff lint issues inside container
	$(EXEC_T) ruff format .
	$(EXEC_T) ruff check --fix .

typecheck: ## Run mypy static type checker on src/ (and scripts/ when present)
	@paths="src/vla_arm_nodes/vla_arm_nodes"; \
	if [ -d scripts ]; then paths="$$paths scripts"; fi; \
	$(EXEC_T) mypy --ignore-missing-imports --explicit-package-bases $$paths

test: ## Run 4-tier offline pytest & Hypothesis test suite (>=75% coverage gate)
	$(EXEC_T) pytest -v --cov=vla_arm_nodes --cov-report=term-missing --cov-fail-under=75 src/vla_arm_nodes/test

ci: compose-check lint typecheck test ## Run full offline CI pipeline locally

dev-check: up build ci ## Gate 1: Full offline bootstrap, ROS 2 build, lint, typecheck & 4-tier tests

##@ Hardware Bring-Up, Calibration & Data Lifecycle

hw-prep: ## Verify host USB-Serial device & start hardware overlay container
	@if [ ! -e "$(SERIAL_PORT)" ]; then \
		echo "[ERROR] Serial device $(SERIAL_PORT) not found. Connect ESP32 or override SERIAL_PORT=/dev/ttyACM0"; \
		exit 1; \
	fi
	@if ! id -nG | grep -qwE '(dialout|uucp|plugdev)'; then \
		echo "[WARN] Host user is not in 'dialout' group. Run: sudo usermod -aG dialout $$USER && newgrp dialout"; \
	fi
	$(MAKE) up-hw

ensure-hw: ## Ensure hardware overlay (/dev/ttyUSB0 & host net) is active inside container
	@if ! $(EXEC_T) test -e "$(SERIAL_PORT)" 2>/dev/null; then \
		echo "[INFO] Hardware overlay not active in container; running make hw-prep..."; \
		$(MAKE) hw-prep; \
	fi

test-hw: ensure-hw ## Gate 2a: Verify ESP32 CRC-8 serial link, 4 servos & IP camera from robot_config.json
	$(EXEC_IT) python3 scripts/step1_test_hardware.py

calib: ensure-hw ## Gate 2b: Interactive 25Hz keyboard calibration & config saver
	$(EXEC_IT) python3 scripts/step2_calib_hardware.py

collect: ensure-hw ## Launch teleop collector (uses camera.source from robot_config.json)
	$(EXEC_IT) ros2 launch vla_arm_nodes collect.launch.py

recommend: ## Analyze raw dataset and recommend chunk_size, exec_chunk_steps, and max_idle_run
	$(EXEC_T) python3 scripts/step3_0_analyze_raw_data.py

convert-trim: ## Rebuild LeRobot v2.1 dataset capping internal idle runs from robot_config.json & verify
	@max_idle=$$(python3 -c "import json; print(json.load(open('$(CONFIG_FILE)'))['control'].get('max_idle_run', 3))"); \
	echo "[INFO] Running convert-trim with max_idle_run=$$max_idle"; \
	$(EXEC_T) python3 scripts/step3_convert_lerobot.py --overwrite --max-idle-run $$max_idle --verify

verify-data: ## Re-run dataset integrity, anti-leakage & sanity grid verification only
	$(EXEC_T) python3 scripts/step3_convert_lerobot.py --verify-only

##@ ACT Training & Edge Deployment Gates

install-train: ## Install PyTorch (CPU) + onnxscript inside container for local training
	$(EXEC_T) pip install -r requirements-local_train.txt --extra-index-url https://download.pytorch.org/whl/cpu

install-train-gpu: ## Start GPU overlay and install PyTorch (CUDA 12.1) + onnxscript for local training
	$(COMPOSE_GPU) up -d --build
	$(EXEC_GPU_T) python3 -m pip install -r requirements-local_train.txt --extra-index-url https://download.pytorch.org/whl/cu121

overfit: ## Gate 2c: Overfit-N sanity gate on 3 episodes (target: ValMAE < 1.5 deg)
	@near_k=$$(python3 -c "import json; c=json.load(open('$(CONFIG_FILE)'))['control']; print(c.get('exec_chunk_steps') or 11)"); \
	echo "[INFO] Running train with near_k=$$near_k"; \
	$(EXEC_T) python3 scripts/step4_train_act.py \
		--dataset-dir lerobot_dataset \
		--output-dir act_outputs_overfit \
		--onnx-out src/vla_arm_nodes/models/cheap_arm_act_overfit.onnx \
		--visuals-dir runs/visuals_overfit \
		--cache-in-ram \
		--overfit-n 3 \
		--near-k "$$near_k" \
		--epochs 120

train: ## Run full AMP + EMA ACT training and self-contained ONNX export
	@near_k=$$(python3 -c "import json; c=json.load(open('$(CONFIG_FILE)'))['control']; print(c.get('exec_chunk_steps') or 11)"); \
	echo "[INFO] Running train with near_k=$$near_k"; \
	$(EXEC_T) python3 scripts/step4_train_act.py \
		--dataset-dir lerobot_dataset \
		--output-dir act_outputs \
		--onnx-out src/vla_arm_nodes/models/cheap_arm_act.onnx \
		--visuals-dir runs/visuals \
		--cache-in-ram \
		--epochs 31 \
		--batch-size 64 \
		--lr 2e-4 \
		--backbone-lr-scale 0.1 \
		--warmup-frac 0.05 \
		--freeze-backbone-epochs 3 \
		--train-stride 1 \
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
		--near-k "$$near_k" \
		--best-metric val_mae_near \
		--ema-decay 0.997 \
		--eval-source both \
		--patience 12 \
		--min-epochs 19 \
		--min-delta 0.005 \
		--max-minutes 90 \
		--val-every 1 \
		--log-every 1 \
		--viz-every 5 \
		--save-every 5 \
		--seed 42

test-policy: ## Gate 3: Validate ONNX metadata, numerical parity & CPU p95 <= 100ms latency
	$(EXEC_T) python3 scripts/step5_test_policy.py

deploy: ensure-hw ## Launch autonomous 25Hz VLA control loop (uses camera.source from robot_config.json)
	$(EXEC_IT) ros2 launch vla_arm_nodes deploy.launch.py

deploy-check: test-policy deploy ## Gate 5: Run ONNX promotion gate then launch autonomous deployment
