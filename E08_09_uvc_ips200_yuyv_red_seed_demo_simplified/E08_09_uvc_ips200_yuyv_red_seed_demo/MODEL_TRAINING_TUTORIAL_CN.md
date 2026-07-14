# E08_09 目标分类模型从采图到训练再到应用完整教程

本文档对应当前精简工程：

```text
/home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
```

本工程中的“模型”指红色目标板 ROI 分类模型。它不是巡线模型，也不是控制 PID 模型。代码先用传统视觉检测红色目标并裁剪 ROI，再把裁剪图送入 TinyClassifier 分类器，分类结果用于目标绕行决策。

当前板端在线使用的模型文件是：

```text
model/tiny_classifier_fp32.ncnn.param
model/tiny_classifier_fp32.ncnn.bin
model/tiny_classifier_labels.txt
```

`model/loong_cnn_model_simple.tflite` 和 `model/loong_cnn_model_simple.h` 是旧 TFLite/TFLM 形式的历史文件，当前 `MobileNet.cpp` 在线推理走的是 NCNN 模型，不是这两个旧文件。

## 1. 模型在代码里的位置

### 1.1 推理入口

模型加载和推理代码在：

```text
code/MobileNet.cpp
code/MobileNet.hpp
```

关键配置如下：

```text
模型前缀: tiny_classifier_fp32
模型参数文件: tiny_classifier_fp32.ncnn.param
模型权重文件: tiny_classifier_fp32.ncnn.bin
标签文件: tiny_classifier_labels.txt
输入尺寸: 60 x 60
输入颜色: RGB
归一化均值: 123.675, 116.280, 103.530
归一化系数: 1/58.395, 1/57.120, 1/57.375
输入 blob: in0
输出 blob: out0
推理框架: NCNN
默认线程数: 1
置信度有效阈值: 0.95
```

`TinyClassifier_ClassifyRgb()` 做的事情是：

1. 检查输入 ROI 是否有效。
2. 初始化并加载 NCNN 模型。
3. 把任意尺寸 RGB ROI 双线性缩放到 `60x60`。
4. 按 RGB 三通道做减均值和除标准差。
5. 执行 NCNN 前向推理。
6. 对输出 logits 做 softmax。
7. 取概率最高类别。
8. 只有最高概率大于等于 `0.95` 时，结果才标记为有效。

### 1.2 红色目标检测、裁剪、保存样本

目标检测调度和采图保存代码在：

```text
code/target.cpp
code/target.hpp
code/openCV_find_red.cpp
code/openCV_find_red.hpp
```

运行时流程是：

1. `openCV_find_red.cpp` 在当前帧中找红色目标板。
2. `target.cpp` 根据检测框生成目标 ROI。
3. ROI 有效时调用 `TinyClassifier_ClassifyRgb()`。
4. 如果开启采图参数，则把 ROI 保存为 BMP 图片。
5. 同时保存同名 TXT 元数据。

样本默认保存到板端：

```text
/home/root/target_images/raw/<label>/
```

例如：

```text
/home/root/target_images/raw/supplies/
/home/root/target_images/raw/vehicle/
/home/root/target_images/raw/weapon/
```

每张样本会保存两份文件：

```text
target_crop_时间戳_编号_f帧号.bmp
target_crop_时间戳_编号_f帧号.txt
```

训练只使用 `.bmp/.png/.jpg/.jpeg` 图片，`.txt` 元数据主要用于排查样本来源、检测框、AI 旧模型判断结果等信息。

### 1.3 标签顺序和绕行语义

当前 `model/tiny_classifier_labels.txt` 内容是：

```text
supplies
vehicle
weapon
```

训练工具使用 `torchvision.datasets.ImageFolder`，类别编号按目录名字典序生成。当前三个标签的字典序正好是：

```text
class_id=0 -> supplies
class_id=1 -> vehicle
class_id=2 -> weapon
```

当前 `target.cpp` 中的绕行语义写死为：

```text
class_id=0 -> 左绕
class_id=1 -> 右绕
class_id=2 -> 直行/不绕
```

代码里的注释目前写的是“0 左绕，1 右绕，2 直行”。所以如果你换类别名称，要特别小心：不是只改标签文件就结束，还要确认新类别编号和绕行策略是否仍然匹配。

最稳妥的做法是继续使用这三个目录名：

```text
supplies
vehicle
weapon
```

并在实际摆放目标时人为约定：

```text
supplies 样本 = 需要左绕的目标
vehicle  样本 = 需要右绕的目标
weapon   样本 = 需要直行或不绕的目标
```

如果你的比赛规则中这三个名字本身有其他含义，就以代码的 `class_id` 映射为准，必要时修改 `code/target.cpp` 里的：

```cpp
constexpr int kTargetBypassLeftModelId = 0;
constexpr int kTargetBypassRightModelId = 1;
constexpr int kTargetBypassStraightModelId = 2;
```

## 2. 需要准备的环境

### 2.1 板端和电脑

需要三部分：

1. Ubuntu 开发电脑或虚拟机。
2. LS2K0300 板卡。
3. 摄像头和目标板实物。

默认路径：

```text
开发电脑工程目录:
/home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo

板端程序目录:
/home/root

板端样本目录:
/home/root/target_images
```

网络参数以实际为准。精简包当前 `user/build.sh` 顶部默认是：

```text
板卡 IP: 192.168.5.35
viewer IP: 192.168.5.33
viewer UDP port: 19090
```

如果你的板卡或上位机 IP 不一样，运行命令时用参数覆盖，或直接改 `user/build.sh` 顶部默认值。

### 2.2 编译环境

编译上传需要原 LS2K0300 环境：

```text
/opt/ls_2k0300_env/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6
/opt/ls_2k0300_env/opencv_4_10_build
```

检查工具链：

```bash
test -x /opt/ls_2k0300_env/loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6/bin/loongarch64-linux-gnu-g++
```

如果路径不同，修改：

```text
user/build.sh
user/cross.cmake
```

### 2.3 训练环境

本文档已经把训练工具放进当前精简工程：

```text
tools/setup_target_ai_env.sh
tools/run_target_ai_pipeline.sh
tools/target_ai_pipeline.py
tools/requirements-target-ai.txt
```

进入工程目录：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
```

安装训练虚拟环境：

```bash
bash tools/setup_target_ai_env.sh
```

这个脚本会创建：

```text
.venv_target_ai/
```

并安装 CPU 版 PyTorch / torchvision。安装依赖需要能访问 Python/PyTorch 包源。如果新电脑不能联网，就需要提前准备好离线 wheel 包，或者在有网电脑上装好环境后迁移。

安装后查看工具帮助：

```bash
bash tools/run_target_ai_pipeline.sh --help
```

查看完整流程参数：

```bash
bash tools/run_target_ai_pipeline.sh full --help
```

## 3. 整体流程概览

完整流程是：

```text
1. 编译并上传当前程序和 model/ 目录到板端。
2. 分类别采集目标 ROI 图片。
3. 从板端拉回样本到 PC。
4. 自动整理成 train/val/test。
5. 训练 TinyClassifier。
6. 导出 NCNN param/bin/labels 到工程 model/。
7. 重新编译上传，板端加载新模型运行。
8. 观察日志和 viewer，确认模型分类与绕行行为。
```

推荐新手先跑“一条命令完整流程”。需要排查问题时再分步执行。

## 4. 采图前检查

### 4.1 确认工程能编译上传

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
bash user/build.sh 192.168.5.35 --viewer-ip 192.168.5.33 --viewer-port 19090 --clean
```

这一步会：

1. CMake 配置工程。
2. 交叉编译板端可执行文件。
3. 上传可执行文件到板端 `/home/root/`。
4. 上传整个 `model/` 目录到板端 `/home/root/model/`。

如果只是纯采图，建议运行时关闭控制线程，避免车辆运动影响采样：

```bash
bash user/build.sh 192.168.5.35 \
  --viewer-ip 192.168.5.33 \
  --viewer-port 19090 \
  --no-control-thread \
  --clean \
  --run
```

### 4.2 确认板端能运行

登录板端：

```bash
ssh root@192.168.5.35
```

查看程序和模型：

```bash
ls -lh /home/root/E08_09_uvc_ips200_yuyv_red_seed_demo
ls -lh /home/root/model
cat /home/root/model/tiny_classifier_labels.txt
```

正常应该能看到：

```text
tiny_classifier_fp32.ncnn.param
tiny_classifier_fp32.ncnn.bin
tiny_classifier_labels.txt
```

### 4.3 确认相机画面和红色目标能被检测

采图依赖红色目标检测。如果红色目标没有被传统视觉检测到，就不会保存 ROI 图片。

可以先运行带 viewer 的采图模式，观察上位机画面：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
bash user/build.sh 192.168.5.35 \
  --viewer-ip 192.168.5.33 \
  --viewer-port 19090 \
  --no-control-thread \
  --capture-target-samples \
  --capture-target-label supplies \
  --capture-max 10 \
  --capture-interval-ms 250 \
  --clean \
  --run
```

板端运行后检查保存数量：

```bash
ssh root@192.168.5.35 "find /home/root/target_images/raw/supplies -type f -iname '*.bmp' | wc -l"
```

如果数量一直是 0，优先检查：

1. 红色目标是否进入画面。
2. 光照是否过暗或过曝。
3. `--crop-bottom-rows 65` 是否把目标区域裁掉。
4. 摄像头是否正常。
5. 红色阈值检测是否能在 viewer 上看到目标框。

## 5. 推荐：一条命令完成采图、训练、导出

进入工程目录：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
```

执行完整流程：

```bash
bash tools/run_target_ai_pipeline.sh full \
  --remote-ip 192.168.5.35 \
  --prepare-board \
  --labels supplies vehicle weapon \
  --per-label-max 300 \
  --capture-interval-ms 250 \
  --capture-step 1 \
  --crop-bottom-rows 65 \
  --epochs 40 \
  --batch-size 32 \
  --learning-rate 0.001 \
  --weight-decay 0.0001 \
  --image-size 60 \
  --export-output-dir ./model \
  --model-prefix tiny_classifier_fp32
```

如果采图时需要上位机 viewer 同时显示，追加：

```bash
--with-viewer --viewer-ip 192.168.5.33 --viewer-port 19090
```

完整带 viewer 示例：

```bash
bash tools/run_target_ai_pipeline.sh full \
  --remote-ip 192.168.5.35 \
  --prepare-board \
  --with-viewer \
  --viewer-ip 192.168.5.33 \
  --viewer-port 19090 \
  --labels supplies vehicle weapon \
  --per-label-max 300 \
  --capture-interval-ms 250 \
  --capture-step 1 \
  --crop-bottom-rows 65 \
  --epochs 40 \
  --batch-size 32 \
  --image-size 60 \
  --export-output-dir ./model \
  --model-prefix tiny_classifier_fp32
```

流程运行时会按类别暂停：

```text
[1/3] 请把类别 supplies 放到镜头前，确认板端和相机就绪后按回车开始采集...
[2/3] 请把类别 vehicle 放到镜头前，确认板端和相机就绪后按回车开始采集...
[3/3] 请把类别 weapon 放到镜头前，确认板端和相机就绪后按回车开始采集...
```

每次暂停时你要做：

1. 把对应类别的目标板放到镜头前。
2. 调整距离、角度、光照，让画面接近真实比赛。
3. 确认目标能被红色检测框住。
4. 按回车开始当前类别采集。

采图阶段每类达到 `--per-label-max` 后会自动结束，并把板端图片拉回 PC。

当前历史训练使用过的参考配置是：

```text
每类图片: 300
类别: supplies, vehicle, weapon
训练/验证/测试: 70% / 15% / 15%
epochs: 40
batch size: 32
learning rate: 0.001
weight decay: 0.0001
image size: 60
```

历史结果保存在：

```text
model/full_pipeline_summary.json
model/export_summary.json
```

可以打开对照。

## 6. 分步流程

如果不想一条命令跑完，可以分成四步：采图、整理、训练、导出。

### 6.1 第一步：采图

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo

bash tools/run_target_ai_pipeline.sh capture \
  --remote-ip 192.168.5.35 \
  --prepare-board \
  --session-name red_seed_new \
  --labels supplies vehicle weapon \
  --per-label-max 300 \
  --capture-step 1 \
  --capture-interval-ms 250 \
  --crop-bottom-rows 65
```

说明：

```text
--session-name red_seed_new
    本次采图会话名。所有样本会放进 target_ai_workspace/captures/red_seed_new/。

--labels supplies vehicle weapon
    要采集的类别，按这个顺序分段采集。

--per-label-max 300
    每个类别最多保存 300 张 ROI 图片。

--capture-step 1
    每检测到 1 次目标就允许保存一次。

--capture-interval-ms 250
    两次保存间隔至少 250 ms，避免连续帧太相似。

--crop-bottom-rows 65
    沿用当前工程相机底部裁切设置。

--prepare-board
    采图前自动调用 user/build.sh 编译并上传板端程序和 model/。
```

采图完成后，本地目录结构类似：

```text
target_ai_workspace/
  captures/
    red_seed_new/
      raw/
        supplies/
          target_crop_xxx.bmp
          target_crop_xxx.txt
        vehicle/
          target_crop_xxx.bmp
          target_crop_xxx.txt
        weapon/
          target_crop_xxx.bmp
          target_crop_xxx.txt
      board_logs/
        supplies.log
        vehicle.log
        weapon.log
      session_manifest.json
```

查看采图数量：

```bash
bash tools/run_target_ai_pipeline.sh status --session-name red_seed_new
```

也可以手动查看：

```bash
find target_ai_workspace/captures/red_seed_new/raw/supplies -type f -iname '*.bmp' | wc -l
find target_ai_workspace/captures/red_seed_new/raw/vehicle  -type f -iname '*.bmp' | wc -l
find target_ai_workspace/captures/red_seed_new/raw/weapon   -type f -iname '*.bmp' | wc -l
```

### 6.2 第二步：检查和清洗样本

训练前建议人工看一遍样本。重点删掉这些图：

1. 没拍到目标，只是背景。
2. 目标被严重遮挡。
3. 目标太小或太糊，和真实比赛差距很大。
4. 明显分错类别。
5. 红色检测框切错，只截到目标的一小部分。
6. 过曝、欠曝、强反光严重的异常图。

可以用文件管理器打开：

```text
target_ai_workspace/captures/red_seed_new/raw/
```

也可以用命令列出尺寸，快速检查是否有异常小图：

```bash
python3 - <<'PY'
from pathlib import Path
from PIL import Image

root = Path("target_ai_workspace/captures/red_seed_new/raw")
for path in sorted(root.glob("*/*.bmp")):
    try:
        img = Image.open(path)
        w, h = img.size
    except Exception as exc:
        print("BAD", path, exc)
        continue
    if w < 15 or h < 15:
        print("small", w, h, path)
PY
```

如果没有安装 Pillow，也可以先跳过这条检查，训练工具本身会用 torchvision 读取图片。

### 6.3 第三步：整理 train/val/test

```bash
bash tools/run_target_ai_pipeline.sh organize \
  --session-name red_seed_new \
  --labels supplies vehicle weapon \
  --train-ratio 0.7 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --min-images-per-label 30 \
  --force
```

整理后目录：

```text
target_ai_workspace/captures/red_seed_new/dataset/
  train/
    supplies/
    vehicle/
    weapon/
  val/
    supplies/
    vehicle/
    weapon/
  test/
    supplies/
    vehicle/
    weapon/
```

注意：`ImageFolder` 会根据目录名产生类别编号。当前目录名必须保持三组一致。

### 6.4 第四步：训练模型

```bash
bash tools/run_target_ai_pipeline.sh train \
  --session-name red_seed_new \
  --epochs 40 \
  --batch-size 32 \
  --learning-rate 0.001 \
  --weight-decay 0.0001 \
  --image-size 60 \
  --device auto
```

训练时会输出每轮指标，例如：

```text
epoch=1 train_loss=... train_acc=... val_loss=... val_acc=...
```

训练完成后会生成：

```text
target_ai_workspace/captures/red_seed_new/training_runs/run_时间戳/
  best_model.pt
  history.csv
  training_summary.json
```

重点看：

```text
training_summary.json
```

里面有：

```text
best_val_metrics.accuracy
test_metrics.accuracy
test_metrics.confusion_matrix
```

如果测试集准确率很高但上车很差，通常不是训练脚本问题，而是样本覆盖不够或采图环境和实际运行环境差异太大。

### 6.5 第五步：导出 NCNN 模型

先找最新 checkpoint：

```bash
ls -td target_ai_workspace/captures/red_seed_new/training_runs/run_* | head -n 1
```

假设最新目录是：

```text
target_ai_workspace/captures/red_seed_new/training_runs/run_20260510_180000
```

导出：

```bash
bash tools/run_target_ai_pipeline.sh export \
  --checkpoint-path target_ai_workspace/captures/red_seed_new/training_runs/run_20260510_180000/best_model.pt \
  --output-dir ./model \
  --model-prefix tiny_classifier_fp32
```

导出后会覆盖或生成：

```text
model/tiny_classifier_fp32.ncnn.param
model/tiny_classifier_fp32.ncnn.bin
model/tiny_classifier_labels.txt
model/export_summary.json
```

确认标签文件：

```bash
cat model/tiny_classifier_labels.txt
```

应该是：

```text
supplies
vehicle
weapon
```

确认模型文件时间：

```bash
ls -lh model/tiny_classifier_fp32.ncnn.*
ls -lh model/tiny_classifier_labels.txt
```

## 7. 应用新模型到板端

导出到 `./model` 后，重新编译上传：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo

bash user/build.sh 192.168.5.35 \
  --viewer-ip 192.168.5.33 \
  --viewer-port 19090 \
  --target-ai-interval-ms 0 \
  --target-ai-threads 1 \
  --target-ai-model-prefix tiny_classifier_fp32 \
  --clean \
  --run
```

`build.sh` 会自动上传：

```text
out/E08_09_uvc_ips200_yuyv_red_seed_demo -> /home/root/
model/ -> /home/root/model/
```

板端程序启动时会在日志里打印类似：

```text
[target_ai] TinyClassifier loaded from /home/root/model/tiny_classifier_fp32.ncnn.param | /home/root/model/tiny_classifier_fp32.ncnn.bin labels=/home/root/model/tiny_classifier_labels.txt prefix=tiny_classifier_fp32 threads=1 lightmode=1 openmp_blocktime=0
```

查看实时日志：

```bash
ssh root@192.168.5.35 "tail -f /home/root/E08_09_uvc_ips200_yuyv_red_seed_demo.log"
```

如果看到：

```text
TinyClassifier init failed
```

优先检查：

```bash
ssh root@192.168.5.35 "ls -lh /home/root/model && cat /home/root/model/tiny_classifier_labels.txt"
```

## 8. 运行参数说明

### 8.1 AI 推理间隔

```text
--target-ai-interval-ms <n>
```

含义：两次 TinyClassifier 真正推理之间的最小间隔。

推荐：

```text
0      每次 ROI 有效都允许推理，响应最快，CPU 压力最大。
30-80 适当降低推理频率，可能更稳。
100+  推理压力更小，但分类更新变慢。
```

如果车辆运行时 CPU 紧张，可以先试：

```bash
--target-ai-interval-ms 50
```

### 8.2 AI 推理线程数

```text
--target-ai-threads <n>
```

当前默认 `1`。模型很小，通常 1 线程更稳定。多线程不一定更快，可能增加调度抖动。

### 8.3 模型前缀

```text
--target-ai-model-prefix tiny_classifier_fp32
```

程序会按前缀寻找：

```text
model/tiny_classifier_fp32.ncnn.param
model/tiny_classifier_fp32.ncnn.bin
```

如果想保留多套模型，可以放：

```text
model/tiny_classifier_day.ncnn.param
model/tiny_classifier_day.ncnn.bin
model/tiny_classifier_night.ncnn.param
model/tiny_classifier_night.ncnn.bin
```

然后运行时选择：

```bash
--target-ai-model-prefix tiny_classifier_day
```

注意：标签文件名仍固定为：

```text
model/tiny_classifier_labels.txt
```

所以多套模型如果类别顺序不同，会出问题。建议多套模型保持完全相同标签顺序。

### 8.4 采图参数

直接通过 `user/build.sh` 采图时可用：

```text
--capture-target-samples
--capture-target-label <supplies|vehicle|weapon>
--capture-step <n>
--capture-interval-ms <n>
--capture-max <n>
--no-control-thread
--no-viewer
```

示例：只采 `vehicle` 类 100 张，不启动底盘控制，不发 viewer：

```bash
bash user/build.sh 192.168.5.35 \
  --capture-target-samples \
  --capture-target-label vehicle \
  --capture-max 100 \
  --capture-step 1 \
  --capture-interval-ms 250 \
  --no-control-thread \
  --no-viewer \
  --clean \
  --run
```

## 9. 样本采集建议

每类建议至少 120 张；更稳建议 300 张以上。不要只在一个角度、一个距离、一个光照下采。

每类样本应覆盖：

1. 近、中、远距离。
2. 左侧、中央、右侧位置。
3. 小角度倾斜和大角度倾斜。
4. 目标完整可见和轻微遮挡。
5. 正常光照、偏暗、偏亮。
6. 目标在赛道边缘和赛道中央附近。
7. 真实比赛中相机会看到的背景。

不建议保留：

1. 目标完全不在图中。
2. 裁剪 ROI 只有背景。
3. 目标颜色严重失真。
4. 图片模糊到人眼都难以判断。
5. 类别标签放错的图片。

如果发现模型上车后总把某类误判成另一类，最有效的修正通常是：

1. 找到误判发生时的场景。
2. 用同样距离、角度、光照补采样本。
3. 加入对应类别重新训练。

## 10. 如何看训练结果

训练完成后打开：

```text
target_ai_workspace/captures/<session>/training_runs/<run>/training_summary.json
```

重点字段：

```text
best_val_metrics.accuracy
test_metrics.accuracy
test_metrics.confusion_matrix
```

混淆矩阵行是真实类别，列是预测类别。当前标签顺序是：

```text
0 supplies
1 vehicle
2 weapon
```

例如：

```text
[
  [45, 0, 0],
  [0, 45, 0],
  [0, 0, 45]
]
```

表示测试集中三类各 45 张，全部预测正确。

如果出现：

```text
[
  [40, 5, 0],
  [2, 43, 0],
  [0, 0, 45]
]
```

表示 `supplies` 有 5 张被误判成 `vehicle`，`vehicle` 有 2 张被误判成 `supplies`。这时应该重点补采这两类容易混淆场景。

## 11. 如何确认板端实际加载了新模型

### 11.1 看文件时间

```bash
ssh root@192.168.5.35 "ls -lh /home/root/model"
```

### 11.2 看标签

```bash
ssh root@192.168.5.35 "cat /home/root/model/tiny_classifier_labels.txt"
```

### 11.3 看启动日志

```bash
ssh root@192.168.5.35 "grep -n 'target_ai\\|TinyClassifier' /home/root/E08_09_uvc_ips200_yuyv_red_seed_demo.log | tail -n 20"
```

### 11.4 对比哈希

本地：

```bash
sha256sum model/tiny_classifier_fp32.ncnn.param model/tiny_classifier_fp32.ncnn.bin model/tiny_classifier_labels.txt
```

板端：

```bash
ssh root@192.168.5.35 "sha256sum /home/root/model/tiny_classifier_fp32.ncnn.param /home/root/model/tiny_classifier_fp32.ncnn.bin /home/root/model/tiny_classifier_labels.txt"
```

两边一致才说明板端确实是新模型。

## 12. 常见问题

### 12.1 采图数量一直是 0

原因通常是红色目标检测没有找到目标，或者 ROI 无效。

处理：

1. 开 viewer 看目标是否在画面里。
2. 检查目标颜色和光照。
3. 暂时开启自动曝光：

```bash
--auto-exposure
```

4. 或指定手动曝光：

```bash
--manual-exposure 120
```

5. 检查 `--crop-bottom-rows` 是否过大。

### 12.2 训练准确率 100%，上车效果差

常见原因：

1. 样本太少。
2. 样本太单一。
3. 训练样本和真实运行视角差异大。
4. 类别标签放错。
5. 采图时目标板静止，实际车上运动模糊明显。

处理：

1. 增加真实运行场景样本。
2. 每类采到 300 到 600 张。
3. 清洗掉错误样本。
4. 重新训练。

### 12.3 导出后程序提示模型加载失败

检查文件名必须是：

```text
tiny_classifier_fp32.ncnn.param
tiny_classifier_fp32.ncnn.bin
tiny_classifier_labels.txt
```

如果运行参数用了其他前缀，例如：

```bash
--target-ai-model-prefix tiny_classifier_day
```

则必须有：

```text
tiny_classifier_day.ncnn.param
tiny_classifier_day.ncnn.bin
tiny_classifier_labels.txt
```

### 12.4 想增加或减少类别

训练工具支持不同类别数量，但板端绕行策略当前只按 `class_id=0/1/2` 三类解释。如果增加类别，必须同步修改 `target.cpp` 中的分类结果到绕行策略的映射，否则新类别不会有明确控制语义。

### 12.5 想调整置信度阈值

当前有效阈值在 `code/MobileNet.cpp`：

```cpp
constexpr float kMinAcceptProb = 0.95f;
```

如果模型经常有正确类别但概率只有 0.85 到 0.94，可以适当降低，例如：

```cpp
constexpr float kMinAcceptProb = 0.90f;
```

降低阈值会更容易触发分类结果，但误判风险也会增加。

### 12.6 想禁用模型只测试红色检测

可以关闭目标检测整体：

```bash
--no-target-detect
```

也可以保持目标检测，但不采图、不依赖 AI 绕行。具体要看测试目的。

## 13. 推荐交付给别人时保留的文件

如果要把工程发给另一台电脑，至少保留：

```text
E08_09_uvc_ips200_yuyv_red_seed_demo/
  code/
  model/
  scripts/
  tools/
  user/
  MODEL_TRAINING_TUTORIAL_CN.md
libraries/
README_SIMPLIFIED_CN.md
```

不要把这些目录打进最终转发包，除非明确需要：

```text
.venv_target_ai/
out/
target_ai_workspace/
```

原因：

1. `.venv_target_ai/` 很大，并且和系统 Python 路径绑定。
2. `out/` 里有本机 CMake 缓存和绝对路径。
3. `target_ai_workspace/` 可能包含大量样本图片，体积很大。

## 14. 最短命令清单

安装训练环境：

```bash
cd /home/seekfree/E08_09_uvc_ips200_yuyv_red_seed_demo_simplified/E08_09_uvc_ips200_yuyv_red_seed_demo
bash tools/setup_target_ai_env.sh
```

完整采图训练导出：

```bash
bash tools/run_target_ai_pipeline.sh full \
  --remote-ip 192.168.5.35 \
  --prepare-board \
  --labels supplies vehicle weapon \
  --per-label-max 300 \
  --capture-interval-ms 250 \
  --epochs 40 \
  --export-output-dir ./model \
  --model-prefix tiny_classifier_fp32
```

上传应用新模型：

```bash
bash user/build.sh 192.168.5.35 \
  --viewer-ip 192.168.5.33 \
  --viewer-port 19090 \
  --target-ai-model-prefix tiny_classifier_fp32 \
  --clean \
  --run
```

查看板端日志：

```bash
ssh root@192.168.5.35 "tail -f /home/root/E08_09_uvc_ips200_yuyv_red_seed_demo.log"
```
