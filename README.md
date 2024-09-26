# MindIE-SD

## 一、介绍
昇腾文生图、文生视频类模型推理引擎

## 二、安装依赖

MindIE-SD其依赖组件为driver驱动包、firmware固件包、CANN开发套件包、推理引擎MindIE包，使用MindIE-SD前请提前安装这些依赖。

| 简称            | 安装包全名                                                                     | 默认安装路径                               | 版本约束                              |
| --------------- |---------------------------------------------------------------------------|--------------------------------------|-----------------------------------|
| driver驱动包    | 昇腾310P处理器对应驱动软件包：Ascend-hdk-310p-npu-driver_\{version\}\_{os}\-{arch}.run | /usr/local/Ascend                    | 24.0.rc1及以上                       |
| firmware固件包  | 昇腾310P处理器对应固件软件包：Ascend-hdk-310p-npu-firmware_\{version\}.run             | /usr/local/Ascend                    | 24.0.rc1及以上                       |
| CANN开发套件包   | Ascend-cann-toolkit\_{version}_linux-{arch}.run                           | /usr/local/Ascend/ascend-toolkit/latest | 8.0.RC1及以上                        |
| 推理引擎MindIE包 | Ascend-mindie\_\{version}_linux-\{arch}.run                               | /usr/local/Ascend/mindie/latest      | 和mindietorch严格配套使用                |
| torch           | Python的whl包：torch-{version}-cp310-cp310-{os}_{arch}.whl                   | -                                    | Python版本3.10.x，torch版本支持2.1.0 |

- {version}为软件包版本
- {os}为系统名称，如Linux
- {arch}为架构名称，如x86_64

### 2.1 安装驱动和固件

1. 获取地址
- [800I A2](https://www.hiascend.com/hardware/firmware-drivers/community?product=4&model=32&cann=8.0.RC1.beta1&driver=1.0.RC1.alpha)
- [Duo卡](https://www.hiascend.com/hardware/firmware-drivers/community?product=2&model=17&cann=8.0.RC2.alpha002&driver=1.0.22.alpha)
2. [安装指导手册](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha002/softwareinst/instg/instg_0019.html)
### 2.2 CANN开发套件包+kernel包+MindIE包下载
1. 下载：
- [800I A2](https://www.hiascend.com/developer/download/community/result?module=pt+ie+cann&product=4&model=32)
- [Duo卡](https://www.hiascend.com/developer/download/community/result?module=pt+ie+cann&product=2&model=17)
2. [环境准备指导](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha002/softwareinst/instg/instg_0001.html)

3. 快速安装：
- CANN开发套件包+kernel包安装
```commandline
# 增加软件包可执行权限，{version}表示软件版本号，{arch}表示CPU架构，{soc}表示昇腾AI处理器的版本。
chmod +x ./Ascend-cann-toolkit_{version}_linux-{arch}.run
chmod +x ./Ascend-cann-kernels-{soc}_{version}_linux.run
# 校验软件包安装文件的一致性和完整性
./Ascend-cann-toolkit_{version}_linux-{arch}.run --check
./Ascend-cann-kernels-{soc}_{version}_linux.run --check
# 安装
./Ascend-cann-toolkit_{version}_linux-{arch}.run --install
./Ascend-cann-kernels-{soc}_{version}_linux.run --install

# 设置环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```
- MindIE包安装
```commandline
# 增加软件包可执行权限，{version}表示软件版本号，{arch}表示CPU架构。
chmod +x ./Ascend-mindie_${version}_linux-${arch}.run
./Ascend-mindie_${version}_linux-${arch}.run --check

# 方式一：默认路径安装
./Ascend-mindie_${version}_linux-${arch}.run --install
# 设置环境变量
cd /usr/local/Ascend/mindie && source set_env.sh

# 方式二：指定路径安装
./Ascend-mindie_${version}_linux-${arch}.run --install-path=${AieInstallPath}
# 设置环境变量
cd ${AieInstallPath}/mindie && source set_env.sh
```
### 2.4 torch安装
[安装包下载](https://download.pytorch.org/whl/cpu/torch/)

使用pip安装
```shell
# {version}表示软件版本号，{arch}表示CPU架构。
pip install torch-${version}-cp310-cp310-linux_${arch}.whl
```

## 三、安装MindIE-SD
1. 安装依赖库，进入MindIE-SD路径，执行安装```pip install -r requirements.txt```，安装MindIE-SD的依赖库。

安装colossalai。 colossalai0.4.4 版本会自动安装高版本torch, 所以要单独安装
```
pip install colossalai==0.4.4 --no-deps
```
2. 进入MindIE-SD/build目录下，执行```bash build.sh```，在MindIE-SD下生成dist文件夹。
3. 进入dist文件夹，执行安装```pip install mindiesd-xxx-none-any.whl```包

## 四、StableDiffusion 1.5/2.1使用
### 4.1 打patch修改代码
1. 进入MindIE-SD/mindiesd/patch/stable_diffusion_patch文件夹，分别执行以下命令：
```shell
TRANSFORMERS_PATH=`python3 -c "import transformers; print(transformers.__path__[0])"`
patch -p0 ${TRANSFORMERS_PATH}/models/clip/modeling_clip.py clip.patch
```
```shell
DIFFUSERS_PATH=`python3 -c "import diffusers; print(diffusers.__path__[0])"`
patch -p0 ${DIFFUSERS_PATH}/models/attention_processor.py attention_processor.patch
```
如果采用unet_cache优化策略，则需额外执行以下命令：
```shell
patch -p0 ${DIFFUSERS_PATH}/models/unets/unet_2d_condition.py unet_2d_condition.patch
```

### 4.2 执行文生图推理样例
#### 4.2.1 单条prompt文生图
1. 进入MindIE-SD/examples目录，修改sd_text2image.py，修改args.xxx参数
参数说明：
- model: 模型名称或本地模型目录的路径。
- steps: 生成图片迭代次数，默认值50。
- device: 推理设备ID；可用逗号分割传入两个设备ID，此时会使用并行方式进行推理。
- scheduler: 【可选】Euler/DPM/SA-Solver/DDIM等采样器，推荐使用DDIM采样器。
- soc: 硬件配置，根据硬件配置选择Duo或者A2，默认为A2。
- output_dir: 编译好的模型路径，默认为"./models"。
- use_cache: 【可选】推荐使用UnetCache策略，不配置则不生效。

2. 运行样例代码：
```shell
python3 sd_text2image.py
```

3. 整个过程会进行模型trace，模型compile，模型推理，推理完成得到生成的图片。

#### 4.2.2 读取文件传入多条prompt文生图并测试性能
1. 进入MindIE-SD/examples目录，运行样例代码：
```shell
python3 sd_texts2images.py \
        --model /data/StableDiffusion/stable-diffusion-2-1-base \
        --prompt_file ./prompts.txt \
        --device 0,1 \
        --save_dir ./results \
        --steps 50 \
        --scheduler DDIM \
        --soc A2 \
        --output_dir ./models \
        --use_cache \
        --parallel
```
参数说明，同上，增加的参数说明如下：
- prompt_file: 输入prompt文本文件，按行分割。
- parallel: 【可选】是否使用双卡并行策略，不配置则不生效。

2. 同上，整个过程会进行模型trace，模型compile，模型推理，推理完成得到生成的图片，并得到性能数据。

性能参考下列数据。

- StableDiffusion v1.5

| 硬件形态 | 迭代次数 | 平均耗时(w/o UnetCache) | 平均耗时(with UnetCache) |
| :------: |:----:|:----:|:----:|
| Duo并行  |  50  | 2.5s | 1.54s |
| A2     |  50  |  1.6s  |  0.95s  |

- StableDiffusion v2.1

| 硬件形态 | 迭代次数 | 平均耗时(w/o UnetCache) | 平均耗时(with UnetCache) |
| :------: |:----:|:----:|:----:|
| Duo并行  |  50  | 2.3s | 1.39s |
| A2     |  50  |  1.4s  |  0.85s  |

## 五、StableDiffusionXL使用
### 5.1 打patch修改代码
1. 打patch之前先确认以下python库的版本是否满足要求，且为原装版本，未经其他patch修改过：
- diffusers==0.26.3
- transformers==4.26.1
2. 进入MindIE-SD/mindiesd/patch/stable_diffusion_patch文件夹，分别执行以下命令：
```shell
TRANSFORMERS_PATH=`python3 -c "import transformers; print(transformers.__path__[0])"`
patch -p0 ${TRANSFORMERS_PATH}/models/clip/modeling_clip.py clip.patch
```
```shell
DIFFUSERS_PATH=`python3 -c "import diffusers; print(diffusers.__path__[0])"`
patch -p0 ${DIFFUSERS_PATH}/models/attention_processor.py attention_processor.patch
```
如果采用unet_cache优化策略，则需额外执行以下命令：
```shell
patch -p0 ${DIFFUSERS_PATH}/models/unets/unet_2d_condition.py unet_2d_condition.patch
```
### 5.2 执行文生图推理样例
1. 进入MindIE-SD/examples目录，运行样例代码：
```shell
python3 sdxl_texts2images.py \
        --model /data/StableDiffusion/stable-diffusion-2-1-base \
        --prompt_file ./prompts.txt \
        --device 0 \
        --save_dir ./results_unetCache \
        --steps 50 \
        --soc A2 \
        --output_dir ./models \
        --use_cache \
        --flag 0 \
        --height 1024 \
        --width 1024
```
参数说明：
- model: 模型名称或本地模型目录的路径。
- prompt_file: 输入prompt文本文件，按行分割。
- device: 推理设备ID；可用逗号分割传入两个设备ID，此时会使用并行方式进行推理。
- steps: 生成图片迭代次数，默认值50。
- save_dir: 生成图片的保存路径，默认为./results。
- scheduler: 【可选】DDIM/Euler/DPM/SA-Solver/ulerAncestral/DPM++SDEKarras等采样器，推荐使用DDIM采样器。
- soc: 硬件配置，根据硬件配置选择Duo或者A2，默认为A2。
- output_dir: 编译好的模型路径，默认为"./models"。
- use_cache: 【可选】推荐使用UnetCache策略，不配置则不生效。
- flag：默认为0。0代表静态，只支持分辨率为1024x1024；1代表动态分档，支持的分辨率为1024x1024和512x512；2代表动态shape，height的范围为[512, 1024]，width的范围是[512, 1664]。
- height：图像的高，需满足flag对应的约束的范围。
- width：图像的宽，需满足flag对应的约束的范围。

2. 整个过程会进行模型trace，模型compile，模型推理，推理完成得到生成的图片，并得到性能数据。模型compile耗时较长，一次compile完成保存的ts文件可在下次推理时直接加载调用，减少重复compile。
