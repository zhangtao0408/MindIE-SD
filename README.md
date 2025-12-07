# README

## 简介<a name="section6692115173811"></a>

**MindIE SD**（Mind Inference Engine Stable Diffusion）是 MindIE 的视图生成推理模型套件，它的目标是为稳定扩散（**Stable Diffusion**, SD）系列大模型提供在昇腾硬件及其软件栈上的端到端推理解决方案。该软件系统内部集成了各功能模块，并对外提供统一的编程接口。

以下是两个 MindIE-SD 代码仓库**智能体**，只需点击 "**Ask AI**" 徽章，即可进入其专属页面，有效缓解源码阅读的困难，开启智能代码学习与问答体验！它们将帮助您更深入地理解 MindIE-SD 的运行原理，并协助解决使用过程中遇到的问题与错误。

<div align="center">

[![Zread](https://img.shields.io/badge/Zread-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/verylucky01/MindIE-SD)&nbsp;&nbsp;&nbsp;&nbsp;
[![DeepWiki](https://img.shields.io/badge/DeepWiki-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/verylucky01/MindIE-SD)

</div>

## 会议日历<a name="section13231230133818"></a>

-   11/30/2025：MindIE SD 正式宣布开源并面向公众开放！
-   11/30/2025: We are excited to announce that MindIE SD is now open source and available to the public!

## 架构介绍及关键特性<a name="section09781640191216"></a>

详见[架构介绍](docs/架构介绍.md)（包含：关键特性，目录设计等）

现已支持主流扩散模型，对于部分 diffusers 模型进行昇腾亲和加速改造，归档在 [Modelers](https://modelers.cn/models?name=MindIE&page=1&size=16)/[ModelZoo](https://www.hiascend.com/software/modelzoo)；也支持手动改造，详见 example。

## 快速开始<a name="section101707448417"></a>

本章节以 **Wan2.1** 模型为例，展示如何使用 MindIE SD 进行文本生成视频和图片生成视频，关于该模型的更多推理内容请参见 [Modelers - MindIE/Wan2.1](https://modelers.cn/models/MindIE/Wan2.1)。

1.  安装环境。

    - （1）安装 MindIE SD。

        详细内容请参见《MindIE 安装指南》中的 “安装 MindIE  >  [方式一：镜像部署方式](https://www.hiascend.com/document/detail/zh/mindie/22RC1/envdeployment/instg/mindie_instg_0021.html)”章节。

    - （2）安装 gcc、g++。

        若镜像环境中没有 gcc、g++，请用户使用以下命令自行安装，并导入头文件路径

        ```bash
        yum install gcc g++ -y
        export CPLUS_INCLUDE_PATH=/usr/include/c++/12/:/usr/include/c++/12/aarch64-openEuler-linux/:$CPLUS_INCLUDE_PATH
        ```

    - （3）安装模型所需依赖。

        使用以下命令在指定路径（例如：/home/_\{用户名\}_/code）下载 Wan2.1 模型仓，并安装所需依赖。

        ```bash
        git clone https://modelers.cn/MindIE/Wan2.1.git
        cd Wan2.1
        pip install -r requirements.txt
        ```

    - （4）准备模型权重。

        模型权重的详细信息如表格所示，用户需自行设置权重路径（例：/home/_\{用户名\}_/example/Wan2.1-T2V-14B）。

        **表 1**  模型权重列表如下所示：

        <a name="table822517510017"></a>
        <table><thead align="left"><tr id="row42261751705"><th class="cellrowborder" valign="top" width="16.11%" id="mcps1.2.4.1.1"><p id="p13172172254"><a name="p13172172254"></a><a name="p13172172254"></a>模型</p>
        </th>
        <th class="cellrowborder" valign="top" width="34.02%" id="mcps1.2.4.1.2"><p id="p17172322511"><a name="p17172322511"></a><a name="p17172322511"></a>说明</p>
        </th>
        <th class="cellrowborder" valign="top" width="49.87%" id="mcps1.2.4.1.3"><p id="p15172102851"><a name="p15172102851"></a><a name="p15172102851"></a>权重</p>
        </th>
        </tr>
        </thead>
        <tbody><tr id="row11263114101711"><td class="cellrowborder" valign="top" width="16.11%" headers="mcps1.2.4.1.1 "><p id="p526304101710"><a name="p526304101710"></a><a name="p526304101710"></a>Wan2.1-T2V-14B</p>
        </td>
        <td class="cellrowborder" valign="top" width="34.02%" headers="mcps1.2.4.1.2 "><p id="p14263174141711"><a name="p14263174141711"></a><a name="p14263174141711"></a>文生视频模型</p>
        </td>
        <td class="cellrowborder" valign="top" width="49.87%" headers="mcps1.2.4.1.3 "><p id="p2026319415173"><a name="p2026319415173"></a><a name="p2026319415173"></a>权重文件请单击<a href="https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/main" target="_blank" rel="noopener noreferrer">链接</a>获取。</p>
        </td>
        </tr>
        <tr id="row181291045151718"><td class="cellrowborder" valign="top" width="16.11%" headers="mcps1.2.4.1.1 "><p id="p8129145141713"><a name="p8129145141713"></a><a name="p8129145141713"></a>Wan2.1-I2V-14B-480P</p>
        </td>
        <td class="cellrowborder" valign="top" width="34.02%" headers="mcps1.2.4.1.2 "><p id="p101291445171712"><a name="p101291445171712"></a><a name="p101291445171712"></a>图生视频模型</p>
        </td>
        <td class="cellrowborder" valign="top" width="49.87%" headers="mcps1.2.4.1.3 "><p id="p6129144531718"><a name="p6129144531718"></a><a name="p6129144531718"></a>权重文件请单击<a href="https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/main" target="_blank" rel="noopener noreferrer">链接</a>获取。</p>
        </td>
        </tr>
        <tr id="row1623154911176"><td class="cellrowborder" valign="top" width="16.11%" headers="mcps1.2.4.1.1 "><p id="p4232104911715"><a name="p4232104911715"></a><a name="p4232104911715"></a>Wan2.1-I2V-14B-720P</p>
        </td>
        <td class="cellrowborder" valign="top" width="34.02%" headers="mcps1.2.4.1.2 "><p id="p1232204951711"><a name="p1232204951711"></a><a name="p1232204951711"></a>图生视频模型</p>
        </td>
        <td class="cellrowborder" valign="top" width="49.87%" headers="mcps1.2.4.1.3 "><p id="p11232154961717"><a name="p11232154961717"></a><a name="p11232154961717"></a>权重文件请单击<a href="https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P/tree/main" target="_blank" rel="noopener noreferrer">链接</a>获取。</p>
        </td>
        </tr>
        </tbody>
        </table>

2.  初始化环境变量。

    MindIE 安装路径下有环境变量设置脚本“**set\_env.sh**”，默认路径为 /usr/local/Ascend/mindie，用户需根据实际安装路径进行环境变量配置。

    ```bash
    source /usr/local/Ascend/mindie/set_env.sh
    ```

3.  执行推理。

    请参考以下样例运行推理，参数解释详情请参见最后的表格 2。

    -   Wan2.1-T2V-14B 8 卡推理

        ```bash
        model_base="/home/{用户名}/example/Wan2.1-T2V-14B"
        torchrun --nproc_per_node=8 generate.py \
              --task t2v-14B \
              --size 1280*720 \
              --ckpt_dir ${model_base} \
              --dit_fsdp \
              --t5_fsdp \
              --sample_steps 50 \
              --ulysses_size 8 \
              --vae_parallel \
              --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
              --use_attentioncache \
              --start_step 20 \
              --attentioncache_interval 2 \
              --end_step 47
        ```

    -   Wan2.1-I2V-14B-480P 8 卡推理

        ```bash
        model_base="/home/{用户名}/example/Wan2.1-I2V-14B-480P/"
        torchrun --nproc_per_node=8 generate.py \
              --task i2v-14B \
              --size 832*480 \
              --ckpt_dir ${model_base} \
              --frame_num 81 \
              --sample_steps 40 \
              --dit_fsdp \
              --t5_fsdp \
              --cfg_size 1 \
              --ulysses_size 8 \
              --vae_parallel \
              --image examples/i2v_input.JPG \
              --base_seed 0 \
              --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside." \
              --use_attentioncache \
              --start_step 12 \
              --attentioncache_interval 4 \
              --end_step 37
        ```

    -   Wan2.1-I2V-14B-720P 8 卡推理

        ```bash
        model_base="/home/{用户名}/example/Wan2.1-I2V-14B-720P/"
        torchrun --nproc_per_node=8 generate.py \
              --task i2v-14B \
              --size 1280*720 \
              --ckpt_dir ${model_base} \
              --frame_num 81 \
              --sample_steps 40 \
              --dit_fsdp \
              --t5_fsdp \
              --cfg_size 1 \
              --ulysses_size 8 \
              --vae_parallel \
              --image examples/i2v_input.JPG \
              --base_seed 0 \
              --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside." \
              --use_attentioncache \
              --start_step 12 \
              --attentioncache_interval 4 \
              --end_step 37
        ```

        **表 2**  详细的参数解释如下所示：

        <a name="table8470029931"></a>
        <table><thead align="left"><tr id="row347116291633"><th class="cellrowborder" valign="top" width="21.060000000000002%" id="mcps1.2.4.1.1"><p id="p184601755194118"><a name="p184601755194118"></a><a name="p184601755194118"></a>参数名</p>
        </th>
        <th class="cellrowborder" valign="top" width="18.93%" id="mcps1.2.4.1.2"><p id="p7460155516416"><a name="p7460155516416"></a><a name="p7460155516416"></a>参数含义</p>
        </th>
        <th class="cellrowborder" valign="top" width="60.01%" id="mcps1.2.4.1.3"><p id="p84608550417"><a name="p84608550417"></a><a name="p84608550417"></a>取值</p>
        </th>
        </tr>
        </thead>
        <tbody><tr id="row1147114291237"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p2037213644411"><a name="p2037213644411"></a><a name="p2037213644411"></a>model_base</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p1637233617442"><a name="p1637233617442"></a><a name="p1637233617442"></a>权重路径</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p11372153624420"><a name="p11372153624420"></a><a name="p11372153624420"></a>模型权重所在路径。</p>
        </td>
        </tr>
        <tr id="row1392552918328"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p12925172953215"><a name="p12925172953215"></a><a name="p12925172953215"></a>task</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p12925182933218"><a name="p12925182933218"></a><a name="p12925182933218"></a>任务类型</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p1292502910324"><a name="p1292502910324"></a><a name="p1292502910324"></a>支持 t2v-14B 和 i2v-14B。</p>
        </td>
        </tr>
        <tr id="row12468867107"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p194681468109"><a name="p194681468109"></a><a name="p194681468109"></a>size</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p64681068102"><a name="p64681068102"></a><a name="p64681068102"></a>视频分辨率</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p20345194662814"><a name="p20345194662814"></a><a name="p20345194662814"></a>生成视频的宽 * 高。</p>
        <a name="ul172121649202811"></a><a name="ul172121649202811"></a><ul id="ul172121649202811"><li>t2v-14B：模型默认值为 1280 * 720；</li><li>i2v-14B-480P：模型默认值为 [832, 480]、[720, 480]；</li><li>i2v-14B-720P：模型默认值为 [1280, 720]。</li></ul>
        </td>
        </tr>
        <tr id="row4174145417181"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p8174195491814"><a name="p8174195491814"></a><a name="p8174195491814"></a>frame_num</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p41741154181816"><a name="p41741154181816"></a><a name="p41741154181816"></a>生成视频的帧数</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p17174185410180"><a name="p17174185410180"></a><a name="p17174185410180"></a>默认值为 81 帧。</p>
        </td>
        </tr>
        <tr id="row180313214350"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p6804721153516"><a name="p6804721153516"></a><a name="p6804721153516"></a>sample_steps</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p158042021163512"><a name="p158042021163512"></a><a name="p158042021163512"></a>采样步数</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p178041921173514"><a name="p178041921173514"></a><a name="p178041921173514"></a>扩散模型的迭代降噪步数，t2v 模型默认值为 50，i2v 模型默认值为 40。</p>
        </td>
        </tr>
        <tr id="row1235851163710"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p1535801143715"><a name="p1535801143715"></a><a name="p1535801143715"></a>prompt</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p11358214377"><a name="p11358214377"></a><a name="p11358214377"></a>文本提示词</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p12358181183714"><a name="p12358181183714"></a><a name="p12358181183714"></a>用户自定义，用于控制视频生成。</p>
        </td>
        </tr>
        <tr id="row1476210452117"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p57621342211"><a name="p57621342211"></a><a name="p57621342211"></a>image</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p147625412111"><a name="p147625412111"></a><a name="p147625412111"></a>用于生成视频的图片路径</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p11762748216"><a name="p11762748216"></a><a name="p11762748216"></a>i2v 模型推理所需，用户自定义，用于控制视频生成。</p>
        </td>
        </tr>
        <tr id="row1046211199392"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p5462151973911"><a name="p5462151973911"></a><a name="p5462151973911"></a>base_seed</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p54621819193910"><a name="p54621819193910"></a><a name="p54621819193910"></a>随机种子</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p15462161912392"><a name="p15462161912392"></a><a name="p15462161912392"></a>用于视频生成的随机种子。</p>
        </td>
        </tr>
        <tr id="row1321483517395"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p22151835183910"><a name="p22151835183910"></a><a name="p22151835183910"></a>use_attentioncache</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p1421543511397"><a name="p1421543511397"></a><a name="p1421543511397"></a>使能 attentioncache 算法优化</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p485895083013"><a name="p485895083013"></a><a name="p485895083013"></a>此优化为有损优化，如开启此优化，则需设置参数：start_step、attentioncache_interval、end_step。</p>
        <a name="ul12436145316300"></a><a name="ul12436145316300"></a><ul id="ul12436145316300"><li>start_step：cache 开始的 step；</li><li>attentioncache_interval：连续 cache 数；</li><li>end_step：cache 结束的 step。</li></ul>
        </td>
        </tr>
        <tr id="row185991037277"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p76004312711"><a name="p76004312711"></a><a name="p76004312711"></a>nproc_per_node</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p1460011372711"><a name="p1460011372711"></a><a name="p1460011372711"></a>并行卡数</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><a name="ul6979743282"></a><a name="ul6979743282"></a><ul id="ul6979743282"><li>Wan2.1-T2V-14B 支持的卡数为 1、2、4 或 8。</li><li>Wan2.1-I2V-14B 支持的卡数为 1、2、4 或 8。</li></ul>
        </td>
        </tr>
        <tr id="row16261195693912"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p2261155643910"><a name="p2261155643910"></a><a name="p2261155643910"></a>ulysses_size</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p13261256153911"><a name="p13261256153911"></a><a name="p13261256153911"></a>ulysses 并行数</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p1526135612397"><a name="p1526135612397"></a><a name="p1526135612397"></a>默认值为 1，ulysses_size * cfg_size = nproc_per_node。</p>
        </td>
        </tr>
        <tr id="row111392315243"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p1711482312419"><a name="p1711482312419"></a><a name="p1711482312419"></a>cfg_size</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p13114162312249"><a name="p13114162312249"></a><a name="p13114162312249"></a>cfg 并行数</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p01141523162419"><a name="p01141523162419"></a><a name="p01141523162419"></a>默认值为 1，ulysses_size * cfg_size = nproc_per_node。</p>
        </td>
        </tr>
        <tr id="row1259012559561"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p1359055518568"><a name="p1359055518568"></a><a name="p1359055518568"></a>dit_fsdp</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p1759010553565"><a name="p1759010553565"></a><a name="p1759010553565"></a>DiT 使用 FSDP</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p12590055185611"><a name="p12590055185611"></a><a name="p12590055185611"></a>DiT 模型是否使用完全分片数据并行（Fully Sharded Data Parallel, FSDP）策略。</p>
        </td>
        </tr>
        <tr id="row431618018575"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p153177019575"><a name="p153177019575"></a><a name="p153177019575"></a>t5_fsdp</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p33174018573"><a name="p33174018573"></a><a name="p33174018573"></a>T5 使用 FSDP</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p9317301573"><a name="p9317301573"></a><a name="p9317301573"></a>文本到文本传输转换（Text-To-Text Transfer Transformer, T5）模型是否使用 FSDP 策略。</p>
        </td>
        </tr>
        <tr id="row11402154312018"><td class="cellrowborder" valign="top" width="21.060000000000002%" headers="mcps1.2.4.1.1 "><p id="p194039438019"><a name="p194039438019"></a><a name="p194039438019"></a>vae_parallel</p>
        </td>
        <td class="cellrowborder" valign="top" width="18.93%" headers="mcps1.2.4.1.2 "><p id="p24036431804"><a name="p24036431804"></a><a name="p24036431804"></a>使能 vae 并行策略</p>
        </td>
        <td class="cellrowborder" valign="top" width="60.01%" headers="mcps1.2.4.1.3 "><p id="p1940334314013"><a name="p1940334314013"></a><a name="p1940334314013"></a>vae 模型是否使用并行策略。</p>
        </td>
        </tr>
        </tbody>
        </table>
