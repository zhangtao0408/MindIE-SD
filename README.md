# README

## 简介<a name="section6692115173811"></a>

MindIE SD（Mind Inference Engine Stable Diffusion）是 MindIE 的视图生成推理模型套件，它的目标是为稳定扩散（Stable Diffusion, SD）系列大模型提供在昇腾硬件及其软件栈上的端到端推理解决方案。该软件系统内部集成了各功能模块，并对外提供统一的编程接口。

## Latest News<a name="section13231230133818"></a>

-   11/30/2025：MindIE SD正式宣布开源并面向公众开放！
-   11/30/2025: We are excited to announce that MindIE SD is now open source and available to the public!

## 架构介绍及关键特性<a name="section09781640191216"></a>
详见[架构介绍](docs/architecture_introduction.md)(包含：关键特性，目录设计等)

现支持主流扩散模型，对于部分diffusers模型进行昇腾亲和加速改造，模型归档在[Modelers](https://modelers.cn/models?name=MindIE&page=1&size=16)/[ModelZoo](https://www.hiascend.com/software/modelzoo)，模型列表详见[List of Supported Models](docs/architecture_introduction.md/table1198934616167)，也支持手动改造，详见examples。


## Getting started<a name="section101707448417"></a>

本章节以Wan2.1模型为例，展示如何使用MindIE SD进行文生视频，关于该模型的更多推理内容请参见[链接](https://modelers.cn/models/MindIE/Wan2.1)。

1.  源码编译安装MindIE SD (镜像 / 软件包安装方式详见[developer_guide](docs/developer_guide.md))
    ```
    git clone https://gitcode.com/Ascend/MindIE-SD.git
    
    # 编译
    cd MindIE-SD/build
    bash build.sh

    # 在MindIE-SD/output目录下进行解压和安装
    tar -zxvf Ascend-mindie-sd\_$\{MindIESDVersion\}\_$\{PYTHON\_VERSION\}\_linux\_$\{ARCH\}.tar.gz
    pip install mindiesd-1.0rc1-py3-none-any.whl
    ```

2.  安装模型所需依赖。

    在任意路径下载Wan2.1模型仓，并安装所需依赖。

    ```
    git clone https://modelers.cn/MindIE/Wan2.1.git
    cd Wan2.1
    pip install -r requirements.txt
    ```

3.  初始化环境变量。

    MindIE安装路径下有环境变量设置脚本“set\_env.sh“，默认路径为/usr/local/Ascend/mindie，用户需根据实际安装路径进行环境变量配置。

    ```
    source /usr/local/Ascend/mindie/set_env.sh
    ```

4.  执行推理。

    请参考以下样例进行推理，用户需自行设置权重路径（例：/home/{用户名}/Wan2.1-T2V-14B）用户可自行设置推理脚本中的模型参数，参数解释详情请参见[链接](./examples/wan/parameter_config.md)。

    -   Wan2.1-T2V-14B 8卡推理

        ```
        bash examples/wan/infer_t2v.sh --model_base="/home/{用户名}/Wan2.1-T2V-14B"
        ```

    -   Wan2.1-I2V-14B-480P 8卡推理

        ```
        bash examples/wan/infer_i2v_480.sh --model_base="/home/{用户名}/Wan2.1-I2V-14B-480P/"
        ```

## 加速特性效果
下面以Wan2.1模型为例，展示在单卡和多卡下不同加速特性层层叠加的的加速效果。

其中cache表示使用[AttentionCache](./docs/features/kv_cache_offloading.md#attentioncache)特性, TP表示使用[Tensor Parallel](./docs/features/multi-device_parallelism.md#张量并行)特性, FA稀疏表示使用FA稀疏中的[RainFusion特性](./docs/features/lightweight_algorithm.md#fa稀疏)，CFG表示使用[CFG并行](./docs/features/multi-device_parallelism.md#cfg并行)特性，Ulysses表示使用[Ulysses并行](./docs/features/multi-device_parallelism.md#ulysses-sequence-parallel)加速特性，模型生成的视频的H\*W为832\*480, sample_steps为50。

| baseline(单卡) <br> 1024.8s| +高性能FA算子(单卡) <br> 766.6s 1.34x| +cache1<sup>①</sup>(单卡) <br> 643.7s 1.61x| +cache2<sup>②</sup>(单卡) <br> 622.4s 1.67x|
|:---:|:---:|:---:|:---:|
|![](./docs/figures/t2v-14B_832_480_单卡base.gif)|![](./docs/figures/t2v-14B_832_480_单卡+FA.gif)|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache%201.gif)|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache%202.gif)|
| + cache3<sup>③</sup>(单卡) <br> 612.6s 1.69x| + FA稀疏度0.55 <br> 611.4s 1.70x| + FA稀疏度0.64(单卡) <br> 588.7s 1.77x| + FA稀疏度0.8(单卡) <br> ***560.5s** 1.86x|
|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache3.gif)|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%201.gif)|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%202.gif)|![](./docs/figures/t2v-14B_832_480_单卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏3.gif)|
| + VAE并行(两卡) <br> 548.8s 0.93x| + TP(两卡) <br> 502.8s 1.01x| + CFG(两卡) <br> 332.6s 1.53x| + Ulysses(两卡) <br> ***328.0s** 1.55x| 
|![](./docs/figures/t2v-14B_832_480_两卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行.gif)|![](./docs/figures/t2v-14B_832_480_两卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20TP并行.gif)|![](./docs/figures/t2v-14B_832_480_两卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20CFG为2.gif)|![](./docs/figures/t2v-14B_832_480_两卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20%20+%20VAE并行%20+%20Ulysses为2.gif)|
|+ CFG=2和Ulysses=2(四卡) <br> 168.5s 1.52x| + Ulysses=4(四卡) <br> ***159.9s** 1.63x| + CFG=2和Ulysses=4(八卡) <br> 81.3s 1.58x| + Ulysses=8(八卡) <br> ***77.2s** 1.66x|
|![](./docs/figures/t2v-14B_832_480_四卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20CFG为2%20+%20Ulysses为2.gif)|![](./docs/figures/t2v-14B_832_480_四卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20Ulysses为4.gif)|![](./docs/figures/t2v-14B_832_480_八卡%20+%20FA+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20CFG为2%20+%20Ulysses为4.gif)|![](./docs/figures/t2v-14B_832_480_八卡%20+%20FA%20+%20attentioncache%20+%20FA%20稀疏%20+%20VAE并行%20+%20Ulysses为8.gif)|

注：
- ① cache1表示AttentionCache参数设置为: start_step=30,attentioncache_interval=3,end_step=47
- ② cache2表示AttentionCache参数设置为: start_step=20,attentioncache_interval=2,end_step=47
- ③ cache3表示AttentionCache参数设置为: start_step=25,attentioncache_interval=3,end_step=47

## Release notes

版本配套说明详见[RELEASE](./RELEASE.md)
