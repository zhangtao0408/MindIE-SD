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

    请参考以下样例进行推理，用户需自行设置权重路径（例：/home/{用户名}/Wan2.1-T2V-14B）用户可自行设置推理脚本中的模型参数，参数解释详情请参见表格。

    -   Wan2.1-T2V-14B 8卡推理

        ```
        bash examples/wan/infer_t2v.sh --model_base="/home/{用户名}/Wan2.1-T2V-14B"
        ```

    -   Wan2.1-I2V-14B-480P 8卡推理

        ```
        bash examples/wan/infer_i2v_480.sh --model_base="/home/{用户名}/Wan2.1-I2V-14B-480P/"
        ```


## Release notes

版本配套说明详见[RELEASE](RELEASE.md)
