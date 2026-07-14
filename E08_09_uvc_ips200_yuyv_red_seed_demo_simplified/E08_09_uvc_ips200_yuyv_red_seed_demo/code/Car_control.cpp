#include "my_headfile.hpp"  // 引入工程总头文件：包含电机、编码器、PID、图像状态、圆环/十字状态等全局声明。
#include "perf_profile.hpp" // 引入控制周期性能统计接口：用于记录编码器、陀螺仪、PID、电机输出等阶段耗时。

#include <algorithm> // 使用 std::min 做无刷风扇升速步进和延时分段限制。
#include <chrono>    // 使用 std::chrono::steady_clock 统计每个控制阶段的运行时间，单位最后换算为 ms。
#include <cmath>     // 使用 fabs 做陀螺仪角速度死区判断。

zf_device_imu imu_dev; // IMU 设备对象：后续通过 imu_dev.init() 初始化，通过 imu_dev.get_gyro_z() 读取 Z 轴角速度。
float AimSpeed = 350.0f;
// float AimSpeed = 320.0f;   // 基础目标速度：速度环目标值为 320，单位跟 encoder_readvuale() 计算出的 motor.speed_average 保持一致。
int64_t total_encoder = 0; // 累计编码器值：每个控制周期累加滤波后的平均速度，用于记录车辆累计行进量。

namespace // 匿名命名空间：下面的常量和辅助函数只在本 Car_control.cpp 文件内部可见，避免和其他文件重名。
{
    constexpr uint32 BRUSHLESS_FAN_STOP_PULSE_US = 1000U;     // 无刷风扇停止/解锁油门脉宽：1000 us，常见 ESC 最低油门。
    constexpr uint32 BRUSHLESS_FAN_PRESTART_PULSE_US = 1100U; // 无刷风扇预启动脉宽：1100 us，用于启动前给一个较低油门。
    constexpr uint32 BRUSHLESS_FAN_RUN_PULSE_US = 1700U;      // 无刷风扇正常运行脉宽：1700 us，软启动完成后两个通道保持此值。
    constexpr uint32 BRUSHLESS_FAN_RAMP_STEP_US = 100U;       // 无刷风扇爬升步长：每次增加 100 us，避免从 1100 us 突然跳到 1700 us。
    constexpr int BRUSHLESS_FAN_ARM_MS = 1000;                // ESC 上电解锁等待时间：1000 ms，此阶段保持 1000 us。
    constexpr int BRUSHLESS_FAN_PRESTART_MS = 2000;           // 预启动等待时间：2000 ms，此阶段保持 1100 us。
    constexpr int BRUSHLESS_FAN_CHANNEL_SETTLE_MS = 500;      // 第一路爬升完成后的稳定等待时间：500 ms，再启动第二路。
    constexpr int BRUSHLESS_FAN_RAMP_STEP_MS = 60;            // 每个爬升步长之间的等待时间：60 ms，形成平滑升速。
    constexpr int BRUSHLESS_FAN_ABORT_CHECK_MS = 20;          // 安全检查间隔：长延时会拆成最多 20 ms 一段，便于及时检测出界锁定。
    constexpr float MOTOR_PWM_INT16_LIMIT = 32767.0f;         // 电机 PWM 输出限幅：最终 motor_contorl() 使用 int16，最大安全幅值为 32767。

    int16 clamp_motor_pwm_to_int16(float value) // 将浮点 PWM 安全转换为 int16，处理 NaN 和超过 int16 范围的情况。
    {
        if (value != value) // NaN 判断：NaN 是唯一不等于自身的浮点值，防止异常 PID 输出传到电机。
        {
            return 0; // 如果输入是 NaN，则强制输出 0，避免电机获得不可控指令。
        }
        if (value > MOTOR_PWM_INT16_LIMIT) // 正向限幅：超过 +32767 时不能直接转 int16。
        {
            return 32767; // 返回 int16 正最大值，保留正向最大驱动能力。
        }
        if (value < -MOTOR_PWM_INT16_LIMIT) // 反向限幅：低于 -32767 时不能直接转 int16。
        {
            return -32767; // 返回负向最大值；不用 -32768 是为了和正向幅值对称。
        }
        return static_cast<int16>(value); // 正常范围内直接转换为 int16，小数部分按 C++ 规则截断。
    }

    bool apply_brushless_fan_pulse_commands(uint32 esc_pulse_us, uint32 servo_pulse_us) // 同时设置两个无刷通道的 PWM 脉宽，单位 us。
    {
        static uint32 last_esc_pulse_us = 0U;   // 记录上一次 ESC 通道脉宽，初值 0 表示启动后第一次一定会下发。
        static uint32 last_servo_pulse_us = 0U; // 记录上一次第二通道脉宽，初值 0 表示启动后第一次一定会下发。
        bool ok = true;                         // 汇总两个通道设置结果：只要任意一次设置失败，最终返回 false。

        if (last_esc_pulse_us != esc_pulse_us) // 只有目标脉宽变化时才重新下发 ESC 通道，减少重复硬件调用。
        {
            ok = fan_set_pulse_us(esc_pulse_us) && ok; // 设置 ESC 通道脉宽；用 && ok 保留之前通道的失败状态。
            last_esc_pulse_us = esc_pulse_us;          // 更新缓存值，下一次相同脉宽不会重复设置。
        }

        if (last_servo_pulse_us != servo_pulse_us) // 只有目标脉宽变化时才重新下发第二通道。
        {
            ok = fan2_set_pulse_us(servo_pulse_us) && ok; // 设置第二通道脉宽；如果硬件接口返回失败，ok 变为 false。
            last_servo_pulse_us = servo_pulse_us;         // 更新第二通道缓存脉宽。
        }

        return ok; // 返回两个通道综合状态：true 表示本次需要设置的通道都设置成功。
    }

    bool apply_brushless_fan_single_pulse_command(bool esc_channel, uint32 pulse_us) // 设置单个无刷通道，用于软启动时分通道爬升。
    {
        if (esc_channel) // esc_channel 为 true 时选择第一个 ESC/风扇通道。
        {
            return fan_set_pulse_us(pulse_us); // 给第一个通道下发 pulse_us 微秒脉宽，并返回硬件接口结果。
        }
        return fan2_set_pulse_us(pulse_us); // esc_channel 为 false 时给第二个通道下发 pulse_us 微秒脉宽。
    }

    bool brushless_fan_delay_or_abort(int delay_ms) // 可中断延时：延时过程中持续检查图像出界锁定，必要时停止风扇。
    {
        int elapsed_ms = 0;           // 已延时时间，单位 ms，从 0 开始累计。
        while (elapsed_ms < delay_ms) // 当累计延时还没达到目标 delay_ms 时继续分段等待。
        {
            if (image_out_of_bounds_is_locked()) // 检查图像出界保护锁定：锁定后不允许继续启动风扇。
            {
                apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US); // 两个风扇通道都回到 1000 us 停止脉宽。
                return false;                                                                                 // 返回 false 表示延时被安全保护中断。
            }
            const int step_ms = std::min(BRUSHLESS_FAN_ABORT_CHECK_MS, delay_ms - elapsed_ms); // 本次最多等待 20 ms，最后一段不超过剩余时间。
            system_delay_ms(step_ms);                                                          // 执行实际阻塞延时，单位 ms。
            elapsed_ms += step_ms;                                                             // 累加本段延时时间，用于判断是否完成总延时。
        }

        if (image_out_of_bounds_is_locked()) // 延时结束后再检查一次，覆盖最后一个等待段刚结束时发生的出界状态。
        {
            apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US); // 发生出界时立即停止两个无刷通道。
            return false;                                                                                 // 通知调用方延时过程失败，需要退出软启动流程。
        }
        return true; // 延时完整结束且没有触发出界锁定。
    }

    bool brushless_fan_ramp_one_channel(bool esc_channel, uint32 start_pulse_us, uint32 target_pulse_us) // 将指定无刷通道从起始脉宽逐步爬升到目标脉宽。
    {
        if (target_pulse_us <= start_pulse_us) // 如果目标值不大于起始值，不需要做递增爬升。
        {
            return apply_brushless_fan_single_pulse_command(esc_channel, target_pulse_us); // 直接设置到目标脉宽并返回结果。
        }

        uint32 pulse_us = start_pulse_us;  // 当前爬升脉宽，初始为 start_pulse_us。
        while (pulse_us < target_pulse_us) // 当前脉宽还没到目标脉宽时继续爬升。
        {
            pulse_us = std::min<uint32>(pulse_us + BRUSHLESS_FAN_RAMP_STEP_US, target_pulse_us); // 每次增加 100 us，但最后一次不超过目标值。
            if (!apply_brushless_fan_single_pulse_command(esc_channel, pulse_us))                // 将新的脉宽写入当前通道，并检查硬件接口是否失败。
            {
                apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US); // 写入失败时两个通道都回到停止脉宽。
                return false;                                                                                 // 返回 false 表示爬升失败。
            }
            if (!brushless_fan_delay_or_abort(BRUSHLESS_FAN_RAMP_STEP_MS)) // 每步爬升后等待 60 ms，同时允许出界保护中断。
            {
                return false; // 如果等待期间触发出界或停止条件，向上返回失败。
            }
        }

        return true; // 成功爬升到 target_pulse_us。
    }

    void brushless_fan_soft_start(void) // 无刷风扇软启动流程：初始化、解锁、预启动、分通道爬升到运行脉宽。
    {
        fan_init();  // 初始化第一个无刷风扇/ESC PWM 通道。
        fan2_init(); // 初始化第二个无刷风扇/ESC PWM 通道。

        printf(                                                                                   // 打印软启动参数，便于串口日志确认当前启动时序和目标脉宽。
            "[fan_start] both %u us for %d ms, both %u us for %d ms, esc1 then servo to %u us\n", // 日志格式：停止脉宽、停止时间、预启动脉宽、预启动时间、运行脉宽。
            BRUSHLESS_FAN_STOP_PULSE_US,                                                          // 日志参数 1：停止/解锁脉宽 1000 us。
            BRUSHLESS_FAN_ARM_MS,                                                                 // 日志参数 2：解锁保持时间 1000 ms。
            BRUSHLESS_FAN_PRESTART_PULSE_US,                                                      // 日志参数 3：预启动脉宽 1100 us。
            BRUSHLESS_FAN_PRESTART_MS,                                                            // 日志参数 4：预启动保持时间 2000 ms。
            BRUSHLESS_FAN_RUN_PULSE_US);                                                          // 日志参数 5：最终运行脉宽 1700 us。

        if (!apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US)) // 两个通道先下发 1000 us，用于 ESC 解锁/最低油门。
        {
            return; // 如果硬件设置失败，直接退出软启动，避免继续升速。
        }
        if (image_out_of_bounds_is_locked()) // 解锁脉宽下发后检查一次出界锁定。
        {
            return; // 如果已经出界锁定，保持当前停止脉宽并退出。
        }
        if (!brushless_fan_delay_or_abort(BRUSHLESS_FAN_ARM_MS)) // 保持 1000 us 共 1000 ms，期间每 20 ms 检查安全状态。
        {
            return; // 解锁等待被中断时退出。
        }

        if (!apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_PRESTART_PULSE_US, BRUSHLESS_FAN_PRESTART_PULSE_US)) // 两个通道进入 1100 us 预启动状态。
        {
            apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US); // 如果预启动脉宽设置失败，立即退回 1000 us 停止脉宽。
            return;                                                                                       // 退出软启动流程。
        }
        if (image_out_of_bounds_is_locked()) // 预启动设置后再次检查出界锁定。
        {
            apply_brushless_fan_pulse_commands(BRUSHLESS_FAN_STOP_PULSE_US, BRUSHLESS_FAN_STOP_PULSE_US); // 若出界锁定，两个通道都停到 1000 us。
            return;                                                                                       // 停止软启动流程。
        }
        if (!brushless_fan_delay_or_abort(BRUSHLESS_FAN_PRESTART_MS)) // 维持 1100 us 共 2000 ms，期间持续安全检查。
        {
            return; // 预启动延时被安全保护中断时退出。
        }

        printf("[fan_start] ramp esc1 %u -> %u us\n", BRUSHLESS_FAN_PRESTART_PULSE_US, BRUSHLESS_FAN_RUN_PULSE_US); // 打印第一个通道从 1100 us 爬升到 1700 us。
        if (!brushless_fan_ramp_one_channel(true, BRUSHLESS_FAN_PRESTART_PULSE_US, BRUSHLESS_FAN_RUN_PULSE_US))     // 第一个通道按 100 us/60 ms 逐步爬升到 1700 us。
        {
            return; // 第一路爬升失败或被安全保护中断时退出。
        }
        if (!brushless_fan_delay_or_abort(BRUSHLESS_FAN_CHANNEL_SETTLE_MS)) // 第一路爬升完成后等待 500 ms，使气流/电调状态稳定。
        {
            return; // 稳定等待期间触发安全保护时退出。
        }

        printf("[fan_start] ramp servo %u -> %u us\n", BRUSHLESS_FAN_PRESTART_PULSE_US, BRUSHLESS_FAN_RUN_PULSE_US); // 打印第二个通道从 1100 us 爬升到 1700 us。
        brushless_fan_ramp_one_channel(false, BRUSHLESS_FAN_PRESTART_PULSE_US, BRUSHLESS_FAN_RUN_PULSE_US);          // 第二个通道按同样步长爬升；函数内部会处理失败和停止。
    }

    float filtered_speed_average(float raw_speed_avg) // 对编码器平均速度做一阶低通滤波，减小瞬时跳变。
    {
        static float filtered_speed_avg = 0.0f;                                                       // 上一次滤波后的速度值，静态变量会跨控制周期保存。
        constexpr float alpha_speed = 0.8f;                                                           // 速度滤波系数：80% 使用当前值，20% 保留历史值，响应较快。
        filtered_speed_avg = alpha_speed * raw_speed_avg + (1.0f - alpha_speed) * filtered_speed_avg; // 一阶滤波公式：y = 0.8*x + 0.2*y_old。
        return filtered_speed_avg;                                                                    // 返回滤波后的速度，后续用于速度 PID 和编码器累计。
    }

    float filtered_gyro_z_value(float raw_gyro_z) // 对 IMU Z 轴角速度做死区和低通滤波。
    {
        if (fabs(raw_gyro_z) < 2.0f) // 角速度死区：绝对值小于 2.0 时认为是零漂/噪声。
        {
            raw_gyro_z = 0.0f; // 将小幅噪声置零，避免转向陀螺仪环持续抖动。
        }

        static float filtered_gyro_z = 0.0f;                                               // 上一次滤波后的 Z 轴角速度，静态变量跨控制周期保存。
        constexpr float alpha_gyro = 0.8f;                                                 // 陀螺仪滤波系数：80% 当前测量，20% 历史结果。
        filtered_gyro_z = alpha_gyro * raw_gyro_z + (1.0f - alpha_gyro) * filtered_gyro_z; // 一阶滤波公式：y = 0.8*x + 0.2*y_old。
        return filtered_gyro_z;                                                            // 返回滤波后的 Z 轴角速度，供 Steer_Gyro_PID 闭环使用。
    }

    void output_zero_motor(perf_stage_accumulator &perf_acc) // 输出零电机 PWM，并把电机输出耗时计入性能统计。
    {
        L_pwm_out = 0; // 左电机最终输出清零。
        R_pwm_out = 0; // 右电机最终输出清零。

        const auto motor_begin = std::chrono::steady_clock::now();                                              // 记录 motor_contorl() 调用开始时间。
        motor_contorl(0, 0);                                                                                    // 向电机驱动层发送左右电机 0 PWM，实际停车。
        perf_stage_accumulator_add(                                                                             // 将电机输出阶段耗时写入本周期性能统计。
            perf_acc,                                                                                           // 当前控制周期的性能统计累加器。
            PERF_STAGE_CTRL_MOTOR_OUTPUT,                                                                       // 阶段编号：控制层电机输出。
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - motor_begin).count()); // 结束时间减开始时间，转换为毫秒。
    }

    void stop_chassis_and_fans(perf_stage_accumulator &perf_acc) // 同时停止底盘电机和两个无刷风扇，用于出界保护。
    {
        output_zero_motor(perf_acc); // 左右电机输出 0，并记录电机输出耗时。
    }

} // namespace // 匿名命名空间结束，以上辅助函数和常量只在本文件内部使用。

void Car_Control_Init(void) // 车辆控制初始化函数：设置 PID 参数、启动风扇、初始化 IMU。
{

    PID_Init(&Speed_PID, 20.0f, 2.0f, 0.0f, 1000.0f, 4000.0f);        // 速度环 PID：Kp=20，Ki=2，Kd=0，积分限幅=3000，输出限幅=8000。
    PID_Init(&Steer_Angle_PID, 140.0f, 0.0f, 0.0f, 0.0f, 100000.0f); // 转向角度外环 PID：Kp=165，Ki=0，Kd=0，积分限幅=0，输出目标角速度限幅=100000。
    PID_Init(&Steer_Gyro_PID, 2.0f, 0.0f, 0.0f, 0.0f, 100000.0f);    // 转向陀螺仪内环 PID：Kp=4，Ki=0，Kd=0，积分限幅=0，输出转向 PWM 限幅=100000。

    // PID_Init(&Speed_PID, 20.0f, 2.0f, 0.0f, 3000.0f, 8000.0f);       // 速度环 PID：Kp=20，Ki=2，Kd=0，积分限幅=3000，输出限幅=8000。
    // PID_Init(&Steer_Angle_PID, 165.0f, 0.0f, 0.0f, 0.0f, 100000.0f); // 转向角度外环 PID：Kp=165，Ki=0，Kd=0，积分限幅=0，输出目标角速度限幅=100000。
    // PID_Init(&Steer_Gyro_PID, 4.0f, 0.0f, 0.0f, 0.0f, 100000.0f);    // 转向陀螺仪内环 PID：Kp=4，Ki=0，Kd=0，积分限幅=0，输出转向 PWM 限幅=100000。

     //brushless_fan_soft_start(); // 执行无刷风扇软启动：1000 us 解锁、1100 us 预启动、1700 us 运行。

    if (imu_dev.init()) // 初始化 IMU；返回 true 表示设备识别和初始化成功。
    {
        printf("IMU Init Success! Type: %d\n", imu_dev.imu_type); // 打印 IMU 初始化成功和设备类型编号。
    }
    else // IMU 初始化返回 false 时进入失败分支。
    {
        printf("IMU Init Failed!\n"); // 打印 IMU 初始化失败，后续 gyro 读数可能不可用或为异常值。
    }
}

void Car_Control_Loop(void) // 车辆控制周期函数：每次主循环调用时执行一次速度、转向和安全控制。
{
    perf_stage_accumulator perf_acc{}; // 创建本周期性能统计累加器，{} 保证所有字段清零。

    if (image_out_of_bounds_is_locked()) // 优先检查图像出界锁定；锁定时不再进行任何 PID 控制。
    {
        stop_chassis_and_fans(perf_acc); // 出界后同时停止底盘电机和无刷风扇。
        perf_profile_commit(perf_acc);   // 提交本周期性能统计，即使停车保护也保留耗时记录。
        return;                          // 直接退出本控制周期，避免后续重新给电机输出。
    }

    if (zebra_should_stop()) // 第二次斑马线触发后锁存终点停车，优先于风扇保持和 PID 输出。
    {
        stop_chassis_and_fans(perf_acc); // 终点停车时底盘电机和两个无刷风扇都停止。
        perf_profile_commit(perf_acc);   // 停车周期仍提交性能统计，便于调试确认控制线程仍在运行。
        return;                          // 不再执行后续 PID，避免重新给电机或风扇输出运行命令。
    }

     
    float guide = pure_angle;    // 默认转向引导量来自视觉巡线角度 pure_angle。
    if (target_is_blind_passing) // 如果当前处于目标/靶标盲走阶段，则不使用普通巡线角度。
    {
        guide = target_blind_guide; // 盲走阶段使用 target_blind_guide 作为转向引导量。
    }

    const auto encoder_begin = std::chrono::steady_clock::now();                                              // 记录编码器读取阶段开始时间。
    encoder_readvuale(&motor);                                                                                // 读取左右编码器并更新 motor 结构体，包括 motor.speed_average。
    const float current_speed_avg = filtered_speed_average(static_cast<float>(motor.speed_average));          // 将编码器平均速度转成 float 后做 0.8/0.2 一阶滤波。
    perf_stage_accumulator_add(                                                                               // 记录编码器读取和速度滤波阶段耗时。
        perf_acc,                                                                                             // 当前控制周期性能统计。
        PERF_STAGE_CTRL_ENCODER_READ,                                                                         // 阶段编号：编码器读取。
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - encoder_begin).count()); // 计算编码器阶段耗时，单位 ms。

    total_encoder += static_cast<int64_t>(current_speed_avg); // 累加滤波后的平均速度，形成总编码器行程估计。
    // std::cout << "total_encoder: " << total_encoder << std::endl; // 打印累计的总编码器行程估计。
    if (cross_type != CROSS_NONE) // 当前检测到十字路口状态时，记录十字区域内行进量。
    {
        cross_enc_count += static_cast<int>(current_speed_avg); // 十字路口编码器计数累加，用于十字状态机判断通过距离。
    }

    const auto gyro_begin = std::chrono::steady_clock::now();                                              // 记录陀螺仪读取阶段开始时间。
    const float gyro_z = filtered_gyro_z_value(static_cast<float>(imu_dev.get_gyro_z()));                  // 读取 IMU Z 轴角速度，转 float 后做死区和滤波。
    perf_stage_accumulator_add(                                                                            // 记录陀螺仪读取和滤波阶段耗时。
        perf_acc,                                                                                          // 当前控制周期性能统计。
        PERF_STAGE_CTRL_GYRO_READ,                                                                         // 阶段编号：陀螺仪读取。
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gyro_begin).count()); // 计算陀螺仪阶段耗时，单位 ms。

    static int startup_ignore_frames = 0; // 启动保护计数：前 10 个控制周期不输出电机，等待传感器和图像状态稳定。
    if (startup_ignore_frames < 10)       // 如果启动保护还没有完成 10 个周期。
    {
        ++startup_ignore_frames;       // 启动保护计数加 1。
        output_zero_motor(perf_acc);   // 本周期强制左右电机输出 0。
        perf_profile_commit(perf_acc); // 提交性能统计。
        return;                        // 退出本周期，不执行 PID 输出。
    }

    static int loop_tick = 0;                           // 控制周期计数器，用来让部分任务隔周期执行。
    ++loop_tick;                                        // 每次进入正常控制后计数加 1。
    const bool run_10ms_tasks = (0 == (loop_tick % 2)); // 每 2 个控制周期运行一次速度环和角度外环；若主循环 5 ms，则这里约为 10 ms。

    static float base_pwm = 0.0f;        // 速度环输出的基础 PWM，左右轮共同使用，不再区分内外轮参数。
    static float turn_pwm = 0.0f;        // 转向陀螺仪内环输出的差动 PWM，用于左右轮一减一加。
    static float target_yaw_rate = 0.0f; // 转向角度外环输出的目标角速度，作为陀螺仪内环目标值。

    if (run_10ms_tasks) // 到达隔周期任务时才更新速度环和角度外环，减小计算量并保持原有控制节奏。
    {
        const auto speed_pid_begin = std::chrono::steady_clock::now();                                              // 记录速度 PID 开始时间。
        base_pwm = PID_Realize(&Speed_PID, AimSpeed, current_speed_avg);                                            // 速度环：目标 AimSpeed=320，反馈 current_speed_avg，输出基础 PWM。
        perf_stage_accumulator_add(                                                                                 // 记录速度 PID 耗时。
            perf_acc,                                                                                               // 当前控制周期性能统计。
            PERF_STAGE_CTRL_SPEED_PID,                                                                              // 阶段编号：速度 PID。
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - speed_pid_begin).count()); // 计算速度 PID 耗时，单位 ms。

        const auto steer_angle_begin = std::chrono::steady_clock::now();                                              // 记录转向角度外环开始时间。
        target_yaw_rate = PID_Realize(&Steer_Angle_PID, 0.0f, guide);                                                 // 角度外环：目标角度误差为 0，反馈 guide，输出目标角速度。
        perf_stage_accumulator_add(                                                                                   // 记录转向角度外环耗时。
            perf_acc,                                                                                                 // 当前控制周期性能统计。
            PERF_STAGE_CTRL_STEER_ANGLE_PID,                                                                          // 阶段编号：转向角度 PID。
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - steer_angle_begin).count()); // 计算角度外环耗时，单位 ms。
    }

    const auto steer_gyro_begin = std::chrono::steady_clock::now();                                              // 记录转向陀螺仪内环开始时间。
    turn_pwm = PID_Realize(&Steer_Gyro_PID, target_yaw_rate, -gyro_z);                                           // 陀螺仪内环：目标为 target_yaw_rate，反馈为 -gyro_z，输出转向差动 PWM。
    perf_stage_accumulator_add(                                                                                  // 记录转向陀螺仪内环耗时。
        perf_acc,                                                                                                // 当前控制周期性能统计。
        PERF_STAGE_CTRL_STEER_GYRO_PID,                                                                          // 阶段编号：转向陀螺仪 PID。
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - steer_gyro_begin).count()); // 计算陀螺仪内环耗时，单位 ms。

    float out_L = base_pwm - turn_pwm; // 左轮输出：基础 PWM 减去转向 PWM，这是简化后的统一差动公式。
    float out_R = base_pwm + turn_pwm; // 右轮输出：基础 PWM 加上转向 PWM，不再使用左/右圆环专用参数。

    if (out_L != out_L) // 左轮输出 NaN 检查，防止异常浮点值进入电机层。
    {
        out_L = 0.0f; // 左轮输出异常时清零。
    }
    if (out_R != out_R) // 右轮输出 NaN 检查，防止异常浮点值进入电机层。
    {
        out_R = 0.0f; // 右轮输出异常时清零。
    }

    L_pwm_out = clamp_motor_pwm_to_int16(out_L); // 左轮 PWM 限幅到 int16 范围，最终写入全局左电机输出。
    R_pwm_out = clamp_motor_pwm_to_int16(out_R); // 右轮 PWM 限幅到 int16 范围，最终写入全局右电机输出。

    if (L_pwm_out > 5000)
        L_pwm_out = 5000;
    if (R_pwm_out > 5000)
        R_pwm_out = 5000;
    if (L_pwm_out < -4500)
        L_pwm_out = -4500;
    if (R_pwm_out < -4500)
        R_pwm_out = -4500;

    const auto motor_begin = std::chrono::steady_clock::now();                                              // 记录电机输出阶段开始时间。
    motor_contorl(L_pwm_out, R_pwm_out);                                                                    // 下发左右电机 PWM；此简化版只保留 base_pwm +/- turn_pwm 的基础结构。
    perf_stage_accumulator_add(                                                                             // 记录电机输出耗时。
        perf_acc,                                                                                           // 当前控制周期性能统计。
        PERF_STAGE_CTRL_MOTOR_OUTPUT,                                                                       // 阶段编号：控制层电机输出。
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - motor_begin).count()); // 计算 motor_contorl() 耗时，单位 ms。

    perf_profile_commit(perf_acc); // 提交本周期所有性能阶段统计，供性能监控模块汇总。
}
