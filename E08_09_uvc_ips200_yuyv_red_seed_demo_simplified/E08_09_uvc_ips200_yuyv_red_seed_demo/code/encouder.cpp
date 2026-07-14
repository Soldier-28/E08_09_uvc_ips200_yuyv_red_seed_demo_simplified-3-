#include "my_headfile.hpp"
#include <fcntl.h>

// 设备路径
#define ENCODER_DIR_1_PATH ZF_ENCODER_QUAD_1
#define ENCODER_DIR_2_PATH ZF_ENCODER_QUAD_2

// 定义编码器指针
zf_driver_encoder encoder_dir_1(ENCODER_DIR_1_PATH);
zf_driver_encoder encoder_dir_2(ENCODER_DIR_2_PATH);

char Speed_integral_flag = 0;
encoder_param motor;

void encoder_readvuale(encoder_param *motor) // encoder_param *encoder_param
{

    motor->speed_L = encoder_dir_2.get_count();
    motor->speed_R = -encoder_dir_1.get_count();

    encoder_dir_1.clear_count();
    encoder_dir_2.clear_count();

     //printf("Encoder Read -> Left: %d | Right: %d\n", motor->speed_L, motor->speed_R); // 调试输出
    motor->speed_average = (motor->speed_L + motor->speed_R) * 0.5;

    motor->error = motor->desire - motor->speed_average;

    if (Speed_integral_flag == 1)
    { // 正交编码器
        motor->distance += motor->speed_average;
    }
    else
    {
        motor->distance = 0;
    }
}