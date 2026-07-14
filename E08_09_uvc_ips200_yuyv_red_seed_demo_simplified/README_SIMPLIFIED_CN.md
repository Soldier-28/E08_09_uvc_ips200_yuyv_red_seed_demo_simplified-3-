# E08_09 精简转发版说明

本目录是从 `E08_09_uvc_ips200_yuyv_red_seed_demo4.zip` 拆出的独立可编译工程，已去掉原压缩包中的旧构建产物、`.venv_target_ai`、测试报告等转发无关文件。

## 目录结构

- `E08_09_uvc_ips200_yuyv_red_seed_demo/`：主工程源码、模型、脚本和构建入口。
- `libraries/`：主工程依赖的 E8_camera 公共库。保留在主工程同级目录，`user/CMakeLists.txt` 会自动找到它。
- `E08_09_uvc_ips200_yuyv_red_seed_demo/MODEL_TRAINING_TUTORIAL_CN.md`：目标分类模型从采图、训练、导出到上板应用的完整教程。
- `E08_09_uvc_ips200_yuyv_red_seed_demo/tools/`：目标分类模型采图、数据整理、训练和 NCNN 导出的辅助工具。

## 已精简内容

- 控制部分只保留基础三串级 PID 结构：
  - 固定目标速度 `AimSpeed` -> `Speed_PID` -> `base_pwm`
  - 视觉误差 `pure_angle` -> `Steer_Angle_PID` -> `target_yaw_rate`
  - 陀螺仪角速度 -> `Steer_Gyro_PID` -> `turn_pwm`
  - 最终输出：`left = base_pwm - turn_pwm`，`right = base_pwm + turn_pwm`
- 已去掉左右轮内外轮分配、普通大弯/全局弯限速、左右圆环专用控制参数。
- 已去掉控制 PID、左右轮 PWM、编码器速度、mixer、动态速度决策等控制调试字段的上位机真实发送；对应元数据字段保留协议位置但统一填 0。
- 已去掉启动参数里的强制左圆环调试入口。

## 编译和上传

进入主工程目录：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
```

只编译并上传到默认板卡 IP：

```bash
bash user/build.sh --clean
```

指定板卡 IP、viewer IP，并上传后运行：

```bash
bash user/build.sh 192.168.5.35 --viewer-ip 192.168.5.33 --viewer-port 19090 --clean --run
```

如果只想跑视觉链路不启控制线程：

```bash
bash user/build.sh 192.168.5.35 --no-control-thread --clean --run
```

## 环境要求

接收方电脑需要具备原工程相同的交叉编译环境：

- LoongArch 工具链路径：`/opt/ls_2k0300_env/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6`
- OpenCV 路径：`/opt/ls_2k0300_env/opencv_4_10_build`
- 能通过 SSH/SCP 连接板卡 root 用户。

如果工具链路径不同，需要修改 `E08_09_uvc_ips200_yuyv_red_seed_demo/user/build.sh` 和 `user/cross.cmake` 中的路径。
