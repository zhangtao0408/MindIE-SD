# MindIE SD

## 一、介绍
MindIE SD是MindIE的视图生成推理模型套件，其目标是为稳定扩散（Stable Diffusion, SD）系列大模型推理任务提供在昇腾硬件及其软件栈上的端到端解决方案，软件系统内部集成各功能模块，对外呈现统一的编程接口。

## 二、安装依赖

MindIE-SD其依赖组件为driver驱动包、firmware固件包、CANN开发套件包、推理引擎MindIE包，使用MindIE-SD前请提前安装这些依赖。

| 简称            | 安装包全名                                                                     | 默认安装路径                               | 版本约束                              |
| --------------- |---------------------------------------------------------------------------|--------------------------------------|-----------------------------------|
| driver驱动包    | 昇腾310P处理器对应驱动软件包：Ascend-hdk-310p-npu-driver_\{version\}\_{os}\-{arch}.run | /usr/local/Ascend                    | 24.0.rc1及以上                       |
| firmware固件包  | 昇腾310P处理器对应固件软件包：Ascend-hdk-310p-npu-firmware_\{version\}.run             | /usr/local/Ascend                    | 24.0.rc1及以上                       |
| CANN开发套件包   | Ascend-cann-toolkit\_{version}_linux-{arch}.run                           | /usr/local/Ascend/ascend-toolkit/latest | 8.0.RC1及以上                        |
| nnal开发包   | Ascend-cann-nnal_{version}_linux-{arch}.run                           | /usr/local/Ascend/nnal/atb/latest | 8.1.RC1及以上                        |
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
### 2.2 CANN开发套件包+kernel包+nnal包+MindIE包下载
1. 下载：
- [800I A2](https://www.hiascend.com/developer/download/community/result?module=pt+ie+cann&product=4&model=32)
- [Duo卡](https://www.hiascend.com/developer/download/community/result?module=pt+ie+cann&product=2&model=17)
2. [环境准备指导](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha002/softwareinst/instg/instg_0001.html)

3. 快速安装：
- CANN开发套件包+kernel包安装+nnal包安装
```commandline
# 增加软件包可执行权限，{version}表示软件版本号，{arch}表示CPU架构，{soc}表示昇腾AI处理器的版本。
chmod +x ./Ascend-cann-toolkit_{version}_linux-{arch}.run
chmod +x ./Ascend-cann-kernels-{soc}_{version}_linux.run
chmod +x ./Ascend-cann-nnal_{version}_linux-{arch}.run
# 校验软件包安装文件的一致性和完整性
./Ascend-cann-toolkit_{version}_linux-{arch}.run --check
./Ascend-cann-kernels-{soc}_{version}_linux.run --check
./Ascend-cann-nnal_{version}_linux-{arch}.run --check
# 安装
./Ascend-cann-toolkit_{version}_linux-{arch}.run --install
./Ascend-cann-kernels-{soc}_{version}_linux.run --install
./Ascend-cann-nnal_{version}_linux-{arch}.run --install --torch_atb

# 设置环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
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

- MindIE SD不需要单独安装，安装MindIE时将会自动安装
- torch_npu 安装:
下载 pytorch_v{pytorchversion}_py{pythonversion}.tar.gz
```commandline
tar -xzvf pytorch_v{pytorchversion}_py{pythonversion}.tar.gz
# 解压后，会有whl包
pip install torch_npu-{pytorchversion}.xxxx.{arch}.whl
```

### 2.3 pytorch框架(支持版本为：2.1.0)
[安装包下载](https://download.pytorch.org/whl/cpu/torch/)

使用pip安装
```shell
# {version}表示软件版本号，{arch}表示CPU架构。
pip install torch-${version}-cp310-cp310-linux_${arch}.whl
```

## 三、OpenSora1.2使用

### 3.1 权重及配置文件说明
1. OpenSora1.2 pipeline：
- 配置文件:参考MindIE-SD/examples/open-sora/model_index.json
- 权重文件: 无需权重文件
2. text_encoder和tokenizer:
- 配置文件和权重文件
```shell
   https://huggingface.co/DeepFloyd/t5-v1_1-xxl/tree/main
```
3. STDiT3：
- 配置文件：参考MindIE-SD/examples/open-sora/transformer/config.json。该文件是在官方文件基础上，修改enable_flash_attn为true即可。
- 权重文件
```shell
   https://huggingface.co/hpcai-tech/OpenSora-STDiT-v3/tree/main
```
4. VAE：
- 配置文件: 参考MindIE-SD/examples/open-sora/vae/config.json。该文件是在官方文件基础上，修改architectures和model_type字段为VideoAutoencoder即可。
- 权重文件
```shell
https://huggingface.co/hpcai-tech/OpenSora-VAE-v1.2/tree/main
```
5. VAE_2d：
- 配置文件和权重文件, vae_2d的配置文件和权重文件放在vae/vae_2d/vae路径下。
```shell
https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers/tree/main
```
6. scheduler:
- 配置文件: 参考MindIE-SD/examples/open-sora/scheduler/scheduler_config.json。
- 权重文件：无需权重文件

7.配置文件路径样例，每个模型的权重文件同该模型的配置文件同层级。
```commandline
|----open-sora
|    |---- model_index.json
|    |---- scheduler
|    |    |---- scheduler_config.json
|    |---- text_encoder
|    |    |---- config.json
|    |---- tokenizer
|    |    |---- config.json
|    |---- transformer
|    |    |---- config.json
|    |---- vae
|    |    |---- config.json
|    |    |---- vae_2d
|    |    |    |---- vae
|    |    |    |    |---- config.json
```

### 3.2 安装依赖库
进入MindIE-SD路径，安装MindIE-SD的依赖库。
```
pip install -r requirements.txt
```

### 3.3 单卡性能测试
设置权重路径
```shell
path='./path'
```
执行命令：
```shell
python tests/inference_opensora12.py \
       --path ${path} \
       --device_id 0 \
       --type bf16 \
       --num_frames 32 \
       --image_size 720,1280 \
       --fps 8
```
参数说明：
- path: 权重路径，包含vae、text_encoder、Tokenizer、Transformer和Scheduler五个模型的配置文件及权重。
- device_id: 推理设备ID。
- type: bf16、fp16。
- num_frames:总帧数，范围：32, 128。
- image_size：(720, 1280)、(512, 512)。
- fps: 每秒帧数：8。
- test_acc: 使用--test_acc开启全量视频生成，用于精度测试。性能测试时，不开启该参数。

### 3.4 多卡性能测试
设置权重路径
```shell
path='./path'
```

执行命令：
```shell
torchrun --nproc_per_node=4 tests/inference_opensora12.py \
       --path ${path} \
       --type bf16 \
       --num_frames 32 \
       --image_size 720,1280 \
       --fps 8 \
       --enable_sequence_parallelism True
```
参数说明： 
- nproc_per_node: 并行推理的总卡数。
- enable_sequence_parallelism 开启dsp 多卡并行
- path: 权重路径，包含vae、text_encoder、Tokenizer、Transformer和Scheduler五个模型的配置文件及权重。
- type: bf16、fp16。
- num_frames:总帧数，范围：32, 128。
- image_size：(720, 1280)、(512, 512)。
- fps: 每秒帧数：8。

### 3.5 Vbench精度测试(基于gpu)
设置视频路径
```shell
input_path='./32_512_512_videos/'
```

设置prompt路径
```shell
prompt_path='./t2v_sora.txt'
```

设置json文件路径：
```shell
json_output_path='./bf16_32_512_512.json'
```

1. 生成json文件
```shell
python  generate_prompt.py --input_path ${input_path} --prompt_path ${prompt_path} --output_path ${json_output_path}
```
2. 下载vbench代码仓
```shell
git clone https://github.com/Vchitect/VBench.git
git checkout bbbf5854e7c1cbada3bd321d1f2037af890fb343
```
3. 执行精度评估脚本，获取精度值

设置deviceId：
```shell
device_id=0
```

设置VBench权重路径：
```shell
vbench_weight_path='./weight/VBench'
```

设置Vbench精度测试结果路径：
```shell
output_path='./vbench_result/'
```
```shell
cd VBench
CUDA_VISIBLE_DEVICES=${device_id} python evaluate.py  --prompt_file ${json_output_path} \
    --dimension 'subject_consistency'  'motion_smoothness' 'dynamic_degree' 'aesthetic_quality' 'imaging_quality' 'overall_consistency'  \
    --mode custom_input --videos_path ${input_path} \
    --load_ckpt_from_local ${vbench_weight_path} \
    --output_path ${output_path}
```
