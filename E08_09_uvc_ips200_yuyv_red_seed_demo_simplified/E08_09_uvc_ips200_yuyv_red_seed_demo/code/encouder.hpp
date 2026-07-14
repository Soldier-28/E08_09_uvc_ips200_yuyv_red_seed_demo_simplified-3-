#ifndef __ENCOUDER_H__
#define __ENCOUDER_H__

#include "zf_common_headfile.hpp" 


#define ENCODER_L_DEV   "/dev/zf_encoder_1" 
#define ENCODER_R_DEV   "/dev/zf_encoder_2" 

extern char Speed_integral_flag;

typedef struct
{
   int16 error;               //偏差
   int16 desire;              //期望速度
   int16 speed_L;             //左轮采集值
   int16 speed_R;             //右轮采集值
   int16 speed_average;       //车身中点速度
   int16 speed_filter;        //滤波后的速度
   int16 distance;            //积分得到的距离
} encoder_param;

extern encoder_param motor;

/**
 * 功能：初始化左右编码器驱动。
 * 参数：无。
 * 返回：无。
 * 说明：当前工程根据上下文推断由其他模块在更早阶段完成对象构造，本接口保留给需要显式初始化的场景。
 */
void encoder_init(void);
/**
 * 功能：读取一帧左右轮编码器计数并刷新速度统计结构。
 * 参数：
 * - motor_encoder：待写入的编码器状态结构体指针。
 * 返回：无。
 * 说明：调用后会更新左右轮速度、平均速度、误差和积分距离，供控制层直接使用。
 */
void encoder_readvuale(encoder_param *motor_encoder);

#endif
