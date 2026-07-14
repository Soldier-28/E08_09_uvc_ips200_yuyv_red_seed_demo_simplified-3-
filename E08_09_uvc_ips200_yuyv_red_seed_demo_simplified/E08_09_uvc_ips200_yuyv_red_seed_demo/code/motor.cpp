#include "my_headfile.hpp"
#include <fcntl.h> // 包含 O_RDWR 定义

int16 L_pwm_out = 0;
int16 R_pwm_out = 0;

namespace
{
    /**
     * 实现说明：
     * 1. 把带方向符号的控制量转成绝对占空比，供底层 PWM 输出复用。
     * 2. 若请求值超过驱动器当前支持的最大占空比，则直接截断到上限。
     * 注意：方向信息不在这里处理，而是由 `motor_contorl` 通过 GPIO 单独下发。
     * 副作用：无，仅返回裁剪后的数值。
     */
    constexpr uint32 ESC_FREQ_HZ = 50;
    constexpr uint32 ESC_STOP_PULSE_US = 1000;
    constexpr uint32 ESC_FULL_PULSE_US = 2000;

    int16 clamp_abs_pwm(int16 duty, uint16 duty_max)
    {
        int32 abs_duty = (duty >= 0) ? duty : -duty;
        if (abs_duty > static_cast<int32>(duty_max))
        {
            abs_duty = duty_max;
        }
        return static_cast<int16>(abs_duty);
    }

    uint16 esc_pulse_us_to_duty(const pwm_info &info, uint32 pulse_us)
    {
        const uint32 duty_max = (0U != info.duty_max) ? info.duty_max : 10000U;
        const uint64 numerator = static_cast<uint64>(pulse_us) * static_cast<uint64>(ESC_FREQ_HZ) * static_cast<uint64>(duty_max);
        const uint32 duty = static_cast<uint32>((numerator + 500000ULL) / 1000000ULL);
        return static_cast<uint16>(duty > duty_max ? duty_max : duty);
    }

    uint32 esc_duty_to_pulse_us(const pwm_info &info)
    {
        if ((0U == info.freq) || (0U == info.duty_max))
        {
            return 0U;
        }

        const uint64 numerator = static_cast<uint64>(info.duty) * 1000000ULL;
        return static_cast<uint32>(numerator / (static_cast<uint64>(info.freq) * static_cast<uint64>(info.duty_max)));
    }

    void print_fan_pwm_info(const char *name, const pwm_info &info)
    {
        printf(
            "[fan_pwm] %s init freq=%u duty=%u duty_max=%u actual_pulse=%u us\n",
            name,
            info.freq,
            info.duty,
            info.duty_max,
            esc_duty_to_pulse_us(info));

        if (0U == info.duty_max)
        {
            printf("[fan_pwm] %s invalid duty_max=0\n", name);
        }
        if ((0U != info.freq) && (ESC_FREQ_HZ != info.freq))
        {
            printf(
                "[fan_pwm] %s init warning: current_freq=%u, will request %u Hz on set\n",
                name,
                info.freq,
                ESC_FREQ_HZ);
        }
    }

    bool set_fan_pulse_us(
        const char *name,
        zf_driver_pwm &pwm,
        pwm_info &info,
        uint32 pulse_us)
    {
        if (pulse_us < ESC_STOP_PULSE_US)
        {
            pulse_us = ESC_STOP_PULSE_US;
        }
        if (pulse_us > ESC_FULL_PULSE_US)
        {
            pulse_us = ESC_FULL_PULSE_US;
        }

        const uint16 duty = esc_pulse_us_to_duty(info, pulse_us);
        pwm.set_freq_and_duty(ESC_FREQ_HZ, duty);
        pwm.get_dev_info(&info);

        const uint32 actual_pulse_us = esc_duty_to_pulse_us(info);
        printf(
            "[fan_pwm] %s set request=%u us freq=%u duty=%u duty_max=%u actual_pulse=%u us\n",
            name,
            pulse_us,
            info.freq,
            info.duty,
            info.duty_max,
            actual_pulse_us);

        if (0U == info.duty_max)
        {
            printf("[fan_pwm] %s set failed: duty_max=0\n", name);
            return false;
        }
        if (ESC_FREQ_HZ != info.freq)
        {
            printf(
                "[fan_pwm] %s set failed: requested_freq=%u actual_freq=%u\n",
                name,
                ESC_FREQ_HZ,
                info.freq);
            return false;
        }

        return true;
    }
}

// ================== 指针定义 ==================
#define PWM_1_PATH ZF_PWM_MOTOR_1
#define DIR_1_PATH ZF_GPIO_MOTOR_1

#define PWM_2_PATH ZF_PWM_MOTOR_2
#define DIR_2_PATH ZF_GPIO_MOTOR_2
zf_driver_pit pit_timer;

struct pwm_info drv8701e_pwm_1_info;
struct pwm_info drv8701e_pwm_2_info;

zf_driver_gpio drv8701e_dir_1(DIR_1_PATH, O_RDWR);
zf_driver_gpio drv8701e_dir_2(DIR_2_PATH, O_RDWR);
zf_driver_pwm drv8701e_pwm_1(PWM_1_PATH);
zf_driver_pwm drv8701e_pwm_2(PWM_2_PATH);

#define MOTOR1_PWM_DUTY_MAX (drv8701e_pwm_1_info.duty_max)
#define MOTOR2_PWM_DUTY_MAX (drv8701e_pwm_2_info.duty_max)

#define ESC_PATH ZF_PWM_ESC_1
#define ESC2_PATH ZF_PWM_SERVO_1

struct pwm_info esc_info;
zf_driver_pwm esc_pwm(ESC_PATH);
struct pwm_info esc2_info;
zf_driver_pwm esc2_pwm(ESC2_PATH);

limit motor_speed_limit;

// ================== 初始化函数 ==================
/**
 * 实现说明：
 * 1. 查询左右电机 PWM 设备的能力信息，获得硬件支持的最大占空比。
 * 2. 这些信息随后被宏 `MOTOR1_PWM_DUTY_MAX`、`MOTOR2_PWM_DUTY_MAX` 间接使用。
 * 注意：函数本身不输出转速命令，只做能力探测。
 * 副作用：会刷新全局 `drv8701e_pwm_1_info` 与 `drv8701e_pwm_2_info`。
 */
void motor_init(void)
{

    drv8701e_pwm_1.get_dev_info(&drv8701e_pwm_1_info);
    drv8701e_pwm_2.get_dev_info(&drv8701e_pwm_2_info);

    // motor_speed_limit.MAX = 5000;
    // motor_speed_limit.MIN = -5000;
}
/**
 * 实现说明：
 * 1. 读取 ESC/风扇 PWM 设备信息，确保后续占空比下发使用的是有效设备。
 * 2. 当前实现仅打印初始化成功提示，不主动发送额外控制脉冲。
 * 注意：根据上下文推断，该接口主要用于实验阶段确认风扇驱动已就绪。
 * 副作用：会访问 ESC 设备并输出一条调试日志。
 */
// void fan_init(void)
// {

//     esc_pwm.get_dev_info(&esc_info);
//     print_fan_pwm_info("esc1", esc_info);
// }

// void fan2_init(void)
// {
//     esc2_pwm.get_dev_info(&esc2_info);
//     print_fan_pwm_info("servo", esc2_info);
// }

void fan_init(void)
{

    esc_pwm.get_dev_info(&esc_info);

    printf("Fan (ESC) Initialized. Arming signal sent.\n");
}

void my_fan_set_speed(float duty_percent)
{

    if (duty_percent < 0.0f)
        duty_percent = 0.0f;
    if (duty_percent > 100.0f)
        duty_percent = 100.0f;

    uint16 duty_val = 500 + (uint16)(duty_percent * 5.0f);

    esc_pwm.set_duty(duty_val);
}

// ================== 电机控制函数 ==================
/**
 * 实现说明：
 * 1. 先根据左右轮目标值计算方向位与绝对占空比，并对占空比做硬件限幅。
 * 2. 仅在方向或占空比发生变化时才真正访问 GPIO/PWM，减少重复写设备带来的开销。
 * 注意：左轮与右轮的方向编码不同，当前取值映射直接依赖驱动板接线方式。
 * 副作用：会操作电机方向引脚与 PWM 设备，改变车辆实际运动状态。
 */
void motor_contorl(int16 motor_L, int16 motor_R)
{
    static int8 last_left_dir = -1;
    static int8 last_right_dir = -1;
    static int16 last_left_duty = -1;
    static int16 last_right_duty = -1;

    const int8 left_dir = (motor_L >= 0) ? 1 : 0;
    const int8 right_dir = (motor_R >= 0) ? 1 : 0;
    const int16 left_duty = clamp_abs_pwm(motor_L, MOTOR1_PWM_DUTY_MAX);
    const int16 right_duty = clamp_abs_pwm(motor_R, MOTOR2_PWM_DUTY_MAX);

    // --- 左电机控制 ---
    if (last_left_dir != left_dir)
    {
        drv8701e_dir_1.set_level(static_cast<uint8>(left_dir));
        last_left_dir = left_dir;
    }
    if (last_left_duty != left_duty)
    {
        drv8701e_pwm_1.set_duty(static_cast<uint16>(left_duty));
        last_left_duty = left_duty;
    }

    // --- 右电机控制 ---
    if (last_right_dir != right_dir)
    {
        drv8701e_dir_2.set_level(static_cast<uint8>(right_dir));
        last_right_dir = right_dir;
    }
    if (last_right_duty != right_duty)
    {
        drv8701e_pwm_2.set_duty(static_cast<uint16>(right_duty));
        last_right_duty = right_duty;
    }
}
// ================== 风扇速度控制 ==================
/**
 * 实现说明：
 * 1. 把百分比输入限制在 0 到 100 之间，避免异常值直接传给 ESC。
 * 2. 再把 0 到 100 百分比映射到 1000us 到 2000us 电调脉宽，并转换为当前 PWM 设备占空比。
 * 注意：两路风扇分别使用主板电调接口和主板舵机接口的 PWM 设备。
 * 副作用：会修改风扇或 ESC 的实时转速输出。
 */
void fan_set_speed(float duty_percent)
{
    const float clipped_percent = (duty_percent < 0.0f) ? 0.0f : ((duty_percent > 100.0f) ? 100.0f : duty_percent);
    const float pulse_us =
        static_cast<float>(ESC_STOP_PULSE_US) +
        (static_cast<float>(ESC_FULL_PULSE_US - ESC_STOP_PULSE_US) * clipped_percent / 100.0f);
    (void)set_fan_pulse_us("esc1", esc_pwm, esc_info, static_cast<uint32>(pulse_us + 0.5f));
}

void fan2_set_speed(float duty_percent)
{
    const float clipped_percent = (duty_percent < 0.0f) ? 0.0f : ((duty_percent > 100.0f) ? 100.0f : duty_percent);
    const float pulse_us =
        static_cast<float>(ESC_STOP_PULSE_US) +
        (static_cast<float>(ESC_FULL_PULSE_US - ESC_STOP_PULSE_US) * clipped_percent / 100.0f);
    (void)set_fan_pulse_us("servo", esc2_pwm, esc2_info, static_cast<uint32>(pulse_us + 0.5f));
}

bool fan_set_pulse_us(uint32 pulse_us)
{
    return set_fan_pulse_us("esc1", esc_pwm, esc_info, pulse_us);
}

bool fan2_set_pulse_us(uint32 pulse_us)
{
    return set_fan_pulse_us("servo", esc2_pwm, esc2_info, pulse_us);
}
