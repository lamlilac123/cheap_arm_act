/**
 * @file main.cpp
 * @brief Pure ESP-IDF HAL + FreeRTOS firmware for cheap_arm_act 4-DOF SG90 manipulator.
 *
 * Architecture & Safety Invariants:
 *  - Zero Arduino HAL calls (pure driver/ledc.h, driver/uart.h, driver/gpio.h, FreeRTOS).
 *  - Deterministic control & burst UART parser pinned to Core 1 (xTaskCreatePinnedToCore).
 *  - 14-bit 50 Hz LEDC hardware PWM initialized directly at HOME_ANGLES {70, 40, 120, 5}.
 *  - 6-byte binary framing [0xAA, s0, s1, s2, s3, crc8] (poly=0x07, init=0x00) with
 *    sliding-window 0xAA resynchronization on checksum mismatch.
 *  - 500 ms hardware watchdog: freezes LEDC duty registers at last safe angle (never
 *    snapping to 0 deg) and blinks GPIO_NUM_2 at 5 Hz (100 ms half-period).
 */

#include <cstdint>
#include <cstring>

#include "driver/gpio.h"
#include "driver/ledc.h"
#include "driver/uart.h"
#include "esp_err.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace
{

    constexpr const char *TAG = "cheap_arm_mcu";

    // Joint & Protocol Constants (Single Source of Truth)
    constexpr uint8_t NUM_JOINTS = 4;
    constexpr uint8_t PACKET_HEADER = 0xAA;
    constexpr size_t PACKET_SIZE = 6;
    constexpr uint8_t CRC8_POLY = 0x07;
    constexpr uint8_t CRC8_INIT = 0x00;

    constexpr uint8_t HOME_ANGLES[NUM_JOINTS] = {70, 40, 120, 5};
    constexpr uint8_t JOINT_MIN[NUM_JOINTS] = {0, 40, 115, 5};
    constexpr uint8_t JOINT_MAX[NUM_JOINTS] = {140, 100, 165, 20};

    // Peripheral & GPIO Pinout Map
    constexpr gpio_num_t SERVO_GPIOS[NUM_JOINTS] = {
        GPIO_NUM_14, // Joint 0: Base
        GPIO_NUM_27, // Joint 1: Shoulder
        GPIO_NUM_26, // Joint 2: Elbow
        GPIO_NUM_25, // Joint 3: Gripper
    };

    constexpr ledc_channel_t SERVO_CHANNELS[NUM_JOINTS] = {
        LEDC_CHANNEL_0,
        LEDC_CHANNEL_1,
        LEDC_CHANNEL_2,
        LEDC_CHANNEL_3,
    };

    constexpr gpio_num_t STATUS_LED_GPIO = GPIO_NUM_2;
    constexpr uart_port_t UART_PORT = UART_NUM_0;
    constexpr int UART_BAUD_RATE = 115200;
    constexpr int UART_RX_BUF_SIZE = 1024;
    constexpr int UART_TX_BUF_SIZE = 256;

    // LEDC 50 Hz, 14-bit PWM Parameters
    constexpr ledc_mode_t PWM_SPEED_MODE = LEDC_LOW_SPEED_MODE;
    constexpr ledc_timer_t PWM_TIMER = LEDC_TIMER_0;
    constexpr ledc_timer_bit_t PWM_RES_BITS = LEDC_TIMER_14_BIT;
    constexpr uint32_t PWM_FREQ_HZ = 50;
    constexpr uint32_t PWM_PERIOD_US = 1000000U / PWM_FREQ_HZ; // 20,000 us
    constexpr uint32_t PWM_FULL_SCALE = (1U << 14);            // 16,384 ticks
    constexpr uint32_t PWM_MIN_US = 500;
    constexpr uint32_t PWM_MAX_US = 2500;

    // Timing & Watchdog Constants
    constexpr TickType_t CONTROL_LOOP_PERIOD_TICKS = pdMS_TO_TICKS(5);     // 200 Hz serial poll
    constexpr TickType_t WATCHDOG_TIMEOUT_TICKS = pdMS_TO_TICKS(500);      // 500 ms fail-safe hold
    constexpr TickType_t LED_BLINK_HALF_PERIOD_TICKS = pdMS_TO_TICKS(100); // 5 Hz blink (100 ms toggle)
    constexpr size_t RX_ACCUM_CAP = 64;

    inline uint8_t clamp_u8(uint8_t val, uint8_t lo, uint8_t hi)
    {
        if (val < lo)
        {
            return lo;
        }
        if (val > hi)
        {
            return hi;
        }
        return val;
    }

    uint8_t compute_crc8(const uint8_t *data, size_t len)
    {
        uint8_t crc = CRC8_INIT;
        for (size_t i = 0; i < len; ++i)
        {
            crc ^= data[i];
            for (int bit = 0; bit < 8; ++bit)
            {
                if ((crc & 0x80U) != 0U)
                {
                    crc = static_cast<uint8_t>((crc << 1U) ^ CRC8_POLY);
                }
                else
                {
                    crc = static_cast<uint8_t>(crc << 1U);
                }
            }
        }
        return crc;
    }

    uint32_t angle_to_ledc_duty(uint8_t angle_deg)
    {
        const uint8_t clamped = clamp_u8(angle_deg, 0, 180);
        const uint32_t pulse_us =
            PWM_MIN_US + (static_cast<uint32_t>(clamped) * (PWM_MAX_US - PWM_MIN_US)) / 180U;
        return (pulse_us * PWM_FULL_SCALE) / PWM_PERIOD_US;
    }

    void init_status_led()
    {
        gpio_config_t io_conf = {};
        io_conf.intr_type = GPIO_INTR_DISABLE;
        io_conf.mode = GPIO_MODE_OUTPUT;
        io_conf.pin_bit_mask = (1ULL << static_cast<uint32_t>(STATUS_LED_GPIO));
        io_conf.pull_down_en = GPIO_PULLDOWN_DISABLE;
        io_conf.pull_up_en = GPIO_PULLUP_DISABLE;
        ESP_ERROR_CHECK(gpio_config(&io_conf));
        ESP_ERROR_CHECK(gpio_set_level(STATUS_LED_GPIO, 0));
    }

    void init_servo_pwm(uint32_t applied_duties[NUM_JOINTS])
    {
        ledc_timer_config_t timer_conf = {};
        timer_conf.speed_mode = PWM_SPEED_MODE;
        timer_conf.duty_resolution = PWM_RES_BITS;
        timer_conf.timer_num = PWM_TIMER;
        timer_conf.freq_hz = PWM_FREQ_HZ;
        timer_conf.clk_cfg = LEDC_AUTO_CLK;
        ESP_ERROR_CHECK(ledc_timer_config(&timer_conf));

        for (uint8_t i = 0; i < NUM_JOINTS; ++i)
        {
            const uint32_t home_duty = angle_to_ledc_duty(HOME_ANGLES[i]);
            applied_duties[i] = home_duty;

            ledc_channel_config_t ch_conf = {};
            ch_conf.gpio_num = SERVO_GPIOS[i];
            ch_conf.speed_mode = PWM_SPEED_MODE;
            ch_conf.channel = SERVO_CHANNELS[i];
            ch_conf.intr_type = LEDC_INTR_DISABLE;
            ch_conf.timer_sel = PWM_TIMER;
            ch_conf.duty = home_duty;
            ch_conf.hpoint = 0;
            ESP_ERROR_CHECK(ledc_channel_config(&ch_conf));
        }
    }

    void init_uart_link()
    {
        uart_config_t uart_conf = {};
        uart_conf.baud_rate = UART_BAUD_RATE;
        uart_conf.data_bits = UART_DATA_8_BITS;
        uart_conf.parity = UART_PARITY_DISABLE;
        uart_conf.stop_bits = UART_STOP_BITS_1;
        uart_conf.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
        uart_conf.source_clk = UART_SCLK_DEFAULT;

        ESP_ERROR_CHECK(uart_param_config(UART_PORT, &uart_conf));
        ESP_ERROR_CHECK(uart_set_pin(
            UART_PORT,
            UART_PIN_NO_CHANGE,
            UART_PIN_NO_CHANGE,
            UART_PIN_NO_CHANGE,
            UART_PIN_NO_CHANGE));
        ESP_ERROR_CHECK(
            uart_driver_install(UART_PORT, UART_RX_BUF_SIZE, UART_TX_BUF_SIZE, 0, nullptr, 0));
    }

    size_t find_header_index(const uint8_t *buf, size_t len, size_t start_idx)
    {
        for (size_t i = start_idx; i < len; ++i)
        {
            if (buf[i] == PACKET_HEADER)
            {
                return i;
            }
        }
        return len;
    }

    void servo_control_task(void * /*pvParameters*/)
    {
        uint32_t applied_duties[NUM_JOINTS] = {0};
        uint8_t current_angles[NUM_JOINTS] = {
            HOME_ANGLES[0],
            HOME_ANGLES[1],
            HOME_ANGLES[2],
            HOME_ANGLES[3],
        };

        init_status_led();
        init_servo_pwm(applied_duties);
        init_uart_link();

        uint8_t rx_buf[RX_ACCUM_CAP] = {0};
        size_t rx_len = 0;
        uint8_t burst_buf[32] = {0};

        TickType_t last_valid_rx_tick = xTaskGetTickCount();
        TickType_t last_led_toggle_tick = last_valid_rx_tick;
        int led_level = 0;
        bool watchdog_hold = true;

        ESP_LOGI(
            TAG,
            "Core 1 servo control task active (HOME=[%u,%u,%u,%u], WDT=%u ms)",
            static_cast<unsigned>(HOME_ANGLES[0]),
            static_cast<unsigned>(HOME_ANGLES[1]),
            static_cast<unsigned>(HOME_ANGLES[2]),
            static_cast<unsigned>(HOME_ANGLES[3]),
            static_cast<unsigned>(pdTICKS_TO_MS(WATCHDOG_TIMEOUT_TICKS)));

        while (true)
        {
            // Non-blocking burst drain of UART RX FIFO
            const int bytes_read = uart_read_bytes(UART_PORT, burst_buf, sizeof(burst_buf), 0);
            if (bytes_read > 0)
            {
                size_t incoming = static_cast<size_t>(bytes_read);
                if (incoming >= RX_ACCUM_CAP)
                {
                    std::memcpy(rx_buf, burst_buf + (incoming - RX_ACCUM_CAP), RX_ACCUM_CAP);
                    rx_len = RX_ACCUM_CAP;
                }
                else
                {
                    if (rx_len + incoming > RX_ACCUM_CAP)
                    {
                        const size_t overflow = (rx_len + incoming) - RX_ACCUM_CAP;
                        std::memmove(rx_buf, rx_buf + overflow, rx_len - overflow);
                        rx_len -= overflow;
                    }
                    std::memcpy(rx_buf + rx_len, burst_buf, incoming);
                    rx_len += incoming;
                }
            }

            // Parse all complete packets with sliding 0xAA resynchronization
            while (rx_len > 0)
            {
                if (rx_buf[0] != PACKET_HEADER)
                {
                    const size_t hdr_idx = find_header_index(rx_buf, rx_len, 1);
                    if (hdr_idx >= rx_len)
                    {
                        rx_len = 0;
                        break;
                    }
                    std::memmove(rx_buf, rx_buf + hdr_idx, rx_len - hdr_idx);
                    rx_len -= hdr_idx;
                }

                if (rx_len < PACKET_SIZE)
                {
                    break;
                }

                const uint8_t expected_crc = compute_crc8(rx_buf, PACKET_SIZE - 1);
                const uint8_t received_crc = rx_buf[PACKET_SIZE - 1];
                bool angles_in_range = true;
                for (uint8_t j = 0; j < NUM_JOINTS; ++j)
                {
                    if (rx_buf[1 + j] > 180U)
                    {
                        angles_in_range = false;
                        break;
                    }
                }

                if (received_crc == expected_crc && angles_in_range)
                {
                    for (uint8_t j = 0; j < NUM_JOINTS; ++j)
                    {
                        const uint8_t safe_deg =
                            clamp_u8(rx_buf[1 + j], JOINT_MIN[j], JOINT_MAX[j]);
                        current_angles[j] = safe_deg;
                        const uint32_t target_duty = angle_to_ledc_duty(safe_deg);
                        if (target_duty != applied_duties[j])
                        {
                            applied_duties[j] = target_duty;
                            ESP_ERROR_CHECK(
                                ledc_set_duty(PWM_SPEED_MODE, SERVO_CHANNELS[j], target_duty));
                            ESP_ERROR_CHECK(ledc_update_duty(PWM_SPEED_MODE, SERVO_CHANNELS[j]));
                        }
                    }

                    last_valid_rx_tick = xTaskGetTickCount();
                    if (watchdog_hold || led_level == 0)
                    {
                        watchdog_hold = false;
                        led_level = 1;
                        ESP_ERROR_CHECK(gpio_set_level(STATUS_LED_GPIO, led_level));
                    }

                    std::memmove(rx_buf, rx_buf + PACKET_SIZE, rx_len - PACKET_SIZE);
                    rx_len -= PACKET_SIZE;
                }
                else
                {
                    // Checksum mismatch: discard byte 0 and scan forward for next 0xAA
                    const size_t next_hdr = find_header_index(rx_buf, rx_len, 1);
                    if (next_hdr >= rx_len)
                    {
                        rx_len = 0;
                        break;
                    }
                    std::memmove(rx_buf, rx_buf + next_hdr, rx_len - next_hdr);
                    rx_len -= next_hdr;
                }
            }

            // Hardware Watchdog: hold last safe PWM duty & blink status LED at 5 Hz on timeout
            const TickType_t now_tick = xTaskGetTickCount();
            if ((now_tick - last_valid_rx_tick) > WATCHDOG_TIMEOUT_TICKS)
            {
                if (!watchdog_hold)
                {
                    watchdog_hold = true;
                    rx_len = 0;
                    ESP_LOGW(
                        TAG,
                        "Watchdog timeout (>500ms): holding last pose [%u,%u,%u,%u]",
                        current_angles[0],
                        current_angles[1],
                        current_angles[2],
                        current_angles[3]);
                }
                if ((now_tick - last_led_toggle_tick) >= LED_BLINK_HALF_PERIOD_TICKS)
                {
                    last_led_toggle_tick = now_tick;
                    led_level = (led_level == 0) ? 1 : 0;
                    ESP_ERROR_CHECK(gpio_set_level(STATUS_LED_GPIO, led_level));
                }
            }

            vTaskDelay(CONTROL_LOOP_PERIOD_TICKS);
        }
    }

} // namespace

extern "C" void app_main(void)
{
    BaseType_t created = xTaskCreatePinnedToCore(
        servo_control_task,
        "servo_ctrl_core1",
        4096,
        nullptr,
        5,
        nullptr,
        1);
    configASSERT(created == pdPASS);

    // Reclaim app_main task stack on Core 0 so Core 1 runs deterministically
    vTaskDelete(nullptr);
}
