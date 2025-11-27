# 开发者指南

本章节详细展示开发者如何搭建完整的开发环境、验证算子接口/算法的有效性。

## 构建指导<a name="section6420926145710"></a>

本章节介绍如何在物理机上搭建完整的开发环境，包含驱动固件、CANN、PyTorch、Torch NPU、MindIE SD（安装包安装&源码编译）安装方式，以及MindIE SD卸载&更新方式。

0. 卸载MindIE SD

可通过以下命令卸载MindIE SD：
```
pip uninstall mindiesd
rm -rf $\{旧mindiesd的安装路径\}/ops
```

卸载后，可根据下述步骤5.“方式一：安装包安装” / “方式二：源码编译安装”更新MindIE SD。

1. 安装驱动固件

下载配套的昇腾NPU驱动和固件、CANN软件包并进行安装。

宿主机如未安装过NPU驱动和固件，请参见《CANN 软件安装指南》中的“选择安装场景”章节或“选择安装场景”章节（社区版），根据安装方式、操作系统、业务场景选择安装场景，选择完成后单击“开始阅读”，按“**安装NPU驱动和固件**”章节进行安装。

-   安装方式：选择“在物理机上安装”。
-   操作系统：选择使用的操作系统，MindIE支持的操作系统请参考《MindIE安装指南》中的2-[硬件配套和支持的操作系统]。
-   业务场景：选择“训练&推理&开发调试”。

2. 安装CANN

请参见《CANN 软件安装指南》中的“选择安装场景”章节或“选择安装场景”章节（社区版），根据安装方式、操作系统、业务场景选择安装场景，选择完成后单击“开始阅读”，按“**安装CANN（物理机场景） \> 安装CANN软件包**”章节进行安装。

-   安装方式：选择“在物理机上安装”。
-   操作系统：选择使用的操作系统。
-   业务场景：选择“训练&推理&开发调试”。

共需安装以下软件包：

-   CANN Toolkit开发套件包
-   CANN Kernels算子包
-   CANN NNAL神经网络加速库（可选）

>![](../public_sys-resources/icon-note.gif) **说明：** 
>如果需要使用MindIE SD量化功能时，则必须安装CANN软件包NNAL神经网络加速库的Python库，即安装CANN软件包NNAL神经网络加速库时需添加**--torch\_atb**参数进行指定，且运行时确保已安装Kernels算子包。安装命令如下所示：
>```
>./Ascend-cann-nnal_<version>_linux-<arch>.run --install --torch_atb
>```

3. 安装PyTorch和Torch NPU

详情请参见《MindIE安装指南》中的“安装MindIE \> 方式二：物理机安装方式”章节，下载配套版本并进行安装。

-   PyTorch框架whl包（支持版本为：2.1.0）
-   torch\_npu插件whl包

4. 安装其他环境依赖

-   根据Modelers/Modelzoo仓上模型README，进行相关依赖的安装。

```
pip install -r requirements.txt
```

-   安装gcc、g++

若镜像环境中没有gcc、g++，请用户自行安装，并导入头文件路径

```
yum install gcc g++ -y
export CPLUS_INCLUDE_PATH=/usr/include/c++/12/:/usr/include/c++/12/aarch64-openEuler-linux/:$CPLUS_INCLUDE_PATH
```

5. 安装MindIE SD

方式一：安装包安装

MindIE SD无需单独安装，安装MindIE时，MindIE SD将自动安装。MindIE推理引擎软件包的安装详情请参见《MindIE安装指南》中的“安装MindIE \> 方式二：物理机安装方式 \> 安装MindIE软件包”章节。

初始化环境变量，MindIE安装路径下有环境变量设置脚本“set\_env.sh“，默认路径为/usr/local/Ascend/mindie，用户需根据实际安装路径进行环境变量配置。

```
source /usr/local/Ascend/mindie/set_env.sh
```

输入以下命令验证是否安装成功：

```
python3 -c “import torch, torch_npu, mindiesd"
```

方式二：源码编译安装

1）代码仓下载代码
```
git clone  [https://gitcode.com/Ascend/MindIE-SD.git](https://gitcode.com/Ascend/MindIE-SD.git)
```

2）编译安装

安装依赖：
```
yum install cmake -y
```

执行命令编译：
```
cd MindIE-SD/build
bash build.sh
```

编译成功后MindIE-SD/output目录下会有Ascend-mindie-sd\_$\{MindIESDVersion\}\_$\{PYTHON\_VERSION\}\_linux\_$\{ARCH\}.tar.gz，进行解压：
```
tar -zxvf Ascend-mindie-sd\_$\{MindIESDVersion\}\_$\{PYTHON\_VERSION\}\_linux\_$\{ARCH\}.tar.gz
```

解压后的目录有四个文件：

-   mindiesd-1.0rc1-py3-none-any.whl，MindIE-SD的pip安装包
-   aie\_ops.run，算子部署包
-   requiememts.txt
-   set\_env.sh

运行以下命令安装MindIE-SD：
```
pip install  mindiesd-1.0rc1-py3-none-any.whl
```

3）算子部署

方式一：设置自定义算子环境变量为当前编译路径
```
current\_script\_dir=MindIE-SD/build
export ASCEND\_CUSTOM\_OPP\_PATH=$\{current\_script\_dir\}/pkg/vendors/customize:$\{current\_script\_dir\}/pkg/vendors/aie\_ascendc:
```

方式二：算子部署在MindIE-SD安装路径下

运行以下命令将算子部署在MindIE-SD的安装路径下并设置自定义算子路径的环境变量
```
dst=/usr/local/lib/python3.11/site-packages/mindiesd/ops
bash aie\_ops.run --extract=$\{dst\}
export ASCEND\_CUSTOM\_OPP\_PATH=$\{dst\}/vendors/customize:$\{dst\}/vendors/aie\_ascendc:$ASCEND\_CUSTOM\_OPP\_PATH
```

## 自测方法<a name="section6665639165712"></a>

本章节介绍MindIE SD仓算子自测方式，看护算子精度。

1）运行全量UT测试用例：
```
pip install -r MindIE-SD/requirements.txt
pip install coverage
cd MindIE-SD/tests
bash run\_test.sh
```

2）运行LA单算子精度测试用例

修改MindIE-SD/tests/plugin/la\_acc\_prof.py文件，选择Option 1或Option 2，通过加载test\_la.csv或enumerated\_cases.csv文件，测试LA算子在所设置shape下的精度。

-   "./tests/plugin/test\_la.csv"：设置了常用SD模型的输入shape
-   "enumerated\_cases.csv"：枚举的各种shape

完成修改后运行以下命令：
```
cd MindIE-SD/
python tests/plugin/la\_acc\_prof.py
```

运行成功后会在MindIE-SD目录下保存两个结果文件acc\_output\_results\_1.csv、acc\_output\_results\_1.csv，记录了la和fascore的相似度，可查看算子在所需shape下的精度。

## 问题定位

1）环境变量

安装完成后，安装路径下提供进程级环境变量设置脚本“set\_env.sh“，以自动完成环境变量设置，该脚本包含如[表1](#table1198934616167)所示中的ASCENDIE\_HOME、LD\_LIBRARY\_PATH和ASCEND\_CUSTOM\_OPP\_PATH，用户进程结束后自动失效。

**表 1**  环境变量1

<a name="table1198934616167"></a>
<table><thead align="left"><tr id="row798920462161"><th class="cellrowborder" valign="top" width="30%" id="mcps1.2.3.1.1"><p id="p1098954601614"><a name="p1098954601614"></a><a name="p1098954601614"></a>环境变量</p>
</th>
<th class="cellrowborder" valign="top" width="70%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="row19898461167"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p898964618167"><a name="p898964618167"></a><a name="p898964618167"></a>ASCENDIE_HOME</p>
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>MindIE RT软件包安装后文件存储路径。</p>
</td>
</tr>
<tr id="row134754515181"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>LD_LIBRARY_PATH</p>
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>动态库的查找路径。</p>
</td>
</tr>
<tr id="row8304021181812"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p730422151813"><a name="p730422151813"></a><a name="p730422151813"></a>ASCEND_CUSTOM_OPP_PATH</p>
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p5304132113187"><a name="p5304132113187"></a><a name="p5304132113187"></a>推理引擎自定义算子包安装路径。</p>
</td>
</tr>
<tr id="row188531382187"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p18531838101815"><a name="p18531838101815"></a><a name="p18531838101815"></a>ASCEND_RT_VISIBLE_DEVICES</p>
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p45231032112017"><a name="p45231032112017"></a><a name="p45231032112017"></a>指定当前进程所用的昇腾AI处理器的逻辑ID，如有需要请自行配置。</p>
<p id="p128531638141814"><a name="p128531638141814"></a><a name="p128531638141814"></a>配置示例："0,1,2"或"0-2"；昇腾AI处理器的逻辑ID间使用“,”表示分割，使用“-”表示连续。</p>
</td>
</tr>
</tbody>
</table>

**表 2**  环境变量2

<a name="table1980612381539"></a>
<table><thead align="left"><tr id="row10807938155315"><th class="cellrowborder" valign="top" width="19.980000000000004%" id="mcps1.2.5.1.1"><p id="zh-cn_topic_0000001678206378_p82134174820"><a name="zh-cn_topic_0000001678206378_p82134174820"></a><a name="zh-cn_topic_0000001678206378_p82134174820"></a>环境变量名</p>
</th>
<th class="cellrowborder" valign="top" width="20.540000000000003%" id="mcps1.2.5.1.2"><p id="zh-cn_topic_0000001678206378_p11213161134818"><a name="zh-cn_topic_0000001678206378_p11213161134818"></a><a name="zh-cn_topic_0000001678206378_p11213161134818"></a>说明</p>
</th>
<th class="cellrowborder" valign="top" width="47.040000000000006%" id="mcps1.2.5.1.3"><p id="p149937434118"><a name="p149937434118"></a><a name="p149937434118"></a>配置方式</p>
</th>
<th class="cellrowborder" valign="top" width="12.440000000000001%" id="mcps1.2.5.1.4"><p id="p1671518914117"><a name="p1671518914117"></a><a name="p1671518914117"></a>缺省值</p>
</th>
</tr>
</thead>
<tbody><tr id="row13807113810533"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p28071038125314"><a name="p28071038125314"></a><a name="p28071038125314"></a>MINDIE_LOG_LEVEL</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p1180763825317"><a name="p1180763825317"></a><a name="p1180763825317"></a><span id="ph850915471163"><a name="ph850915471163"></a><a name="ph850915471163"></a>MindIE SD</span>日志级别。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p116433113113"><a name="p116433113113"></a><a name="p116433113113"></a>支持配置级别"critical，error，warn，info，debug，null"，当配置为null的时候，表示日志功能关闭。</p>
<p id="p198054683413"><a name="p198054683413"></a><a name="p198054683413"></a>支持直接配置方式：export MINDIE_LOG_LEVEL="sd:debug"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_LEVEL="debug"。</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p6807103825317"><a name="p6807103825317"></a><a name="p6807103825317"></a>info</p>
</td>
</tr>
<tr id="row98078382532"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p2080793895320"><a name="p2080793895320"></a><a name="p2080793895320"></a>MINDIE_LOG_TO_STDOUT</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p88082385533"><a name="p88082385533"></a><a name="p88082385533"></a><span id="ph760625212016"><a name="ph760625212016"></a><a name="ph760625212016"></a>MindIE SD</span>日志打印控制开关。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p18191122943816"><a name="p18191122943816"></a><a name="p18191122943816"></a>支持配置"true"，"1"，"false"，"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。</p>
<p id="p4548114734216"><a name="p4548114734216"></a><a name="p4548114734216"></a>支持直接配置方式：export MINDIE_LOG_TO_STDOUT="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_TO_STDOUT="true"。</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p1808138125312"><a name="p1808138125312"></a><a name="p1808138125312"></a>true</p>
</td>
</tr>
<tr id="row680816388535"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p1780873835317"><a name="p1780873835317"></a><a name="p1780873835317"></a>MINDIE_LOG_TO_FILE</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p280810380531"><a name="p280810380531"></a><a name="p280810380531"></a><span id="ph32461853172013"><a name="ph32461853172013"></a><a name="ph32461853172013"></a>MindIE SD</span>日志文件落盘控制开关。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p219315394616"><a name="p219315394616"></a><a name="p219315394616"></a>支持配置"true"，"1"，"false"，"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。</p>
<p id="p96911410204611"><a name="p96911410204611"></a><a name="p96911410204611"></a>支持直接配置方式：export MINDIE_LOG_TO_FILE="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_TO_FILE="true"。</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p031554115465"><a name="p031554115465"></a><a name="p031554115465"></a>true</p>
</td>
</tr>
<tr id="row10808038105310"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p1980873818535"><a name="p1980873818535"></a><a name="p1980873818535"></a>MINDIE_LOG_PATH</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p18808838145317"><a name="p18808838145317"></a><a name="p18808838145317"></a><span id="ph11941554192012"><a name="ph11941554192012"></a><a name="ph11941554192012"></a>MindIE SD</span>日志文件保存路径配置。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p1475116313499"><a name="p1475116313499"></a><a name="p1475116313499"></a>支持用户指定日志落盘路径，默认为"~/mindie/log/"，其中运行日志会保存到指定路径的"debug"文件夹下。</p>
<p id="p16808153815316"><a name="p16808153815316"></a><a name="p16808153815316"></a>若用户配置输入为相对路径如"./custom_log"，则日志文件会写入"~/mindie/log/custom_log"下；若用户配置输入为绝对路径如"/home/usr/custom_log"，则日志文件会写入"/home/usr/custom_log"下。</p>
<p id="p185163035212"><a name="p185163035212"></a><a name="p185163035212"></a>支持直接配置方式：export MINDIE_LOG_PATH="sd:./custom_log"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_PATH="./custom_log"。</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p3808738105315"><a name="p3808738105315"></a><a name="p3808738105315"></a>~/mindie/log/</p>
</td>
</tr>
<tr id="row323112819554"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p1223111819558"><a name="p1223111819558"></a><a name="p1223111819558"></a>MINDIE_LOG_ROTATE</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p192311487556"><a name="p192311487556"></a><a name="p192311487556"></a><span id="ph1895895412206"><a name="ph1895895412206"></a><a name="ph1895895412206"></a>MindIE SD</span>轮转配置。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p1263616339533"><a name="p1263616339533"></a><a name="p1263616339533"></a>支持配置轮转周期"-s"，配置范围为["daily", "weekly", "monthly","yearly"]以及所有正整数，当为正整数时，轮转周期单位为daily，如"-s 100"则代表轮转周期为100天。</p>
<p id="p1328573525513"><a name="p1328573525513"></a><a name="p1328573525513"></a>支持配置日志最大文件大小"-fs"，配置范围为整数，单位为MB，如"-fs 20"代表单个日志文件最大记录大小为20MB。</p>
<p id="p126561339133419"><a name="p126561339133419"></a><a name="p126561339133419"></a>支持配置日志最大文件个数"-r"，配置范围为整数，单位为个，如"-r 10"代表最大文件记录个数为10。</p>
<p id="p131101612123613"><a name="p131101612123613"></a><a name="p131101612123613"></a>可同时配置上述参数，例：export MINDIE_LOG_ROTATE="-s 10 -fs 20 -r 10"</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p1323113885511"><a name="p1323113885511"></a><a name="p1323113885511"></a>-s 30 -fs 20 -r 10</p>
</td>
</tr>
<tr id="row936202113201"><td class="cellrowborder" valign="top" width="19.980000000000004%" headers="mcps1.2.5.1.1 "><p id="p1036182152014"><a name="p1036182152014"></a><a name="p1036182152014"></a>MINDIE_LOG_VERBOSE</p>
</td>
<td class="cellrowborder" valign="top" width="20.540000000000003%" headers="mcps1.2.5.1.2 "><p id="p53612218203"><a name="p53612218203"></a><a name="p53612218203"></a><span id="ph20662621122810"><a name="ph20662621122810"></a><a name="ph20662621122810"></a>MindIE SD</span>日志是否打印可选信息开关。</p>
</td>
<td class="cellrowborder" valign="top" width="47.040000000000006%" headers="mcps1.2.5.1.3 "><p id="p12361021182012"><a name="p12361021182012"></a><a name="p12361021182012"></a>支持配置"true"，"1"，"false"，"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。</p>
<p id="p3780191812134"><a name="p3780191812134"></a><a name="p3780191812134"></a>支持直接配置方式：export MINDIE_LOG_VERBOSE="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_VERBOSE="true"。</p>
</td>
<td class="cellrowborder" valign="top" width="12.440000000000001%" headers="mcps1.2.5.1.4 "><p id="p1136152152012"><a name="p1136152152012"></a><a name="p1136152152012"></a>true</p>
</td>
</tr>
</tbody>
</table>


2）常见异常说明

在使用MindIE SD进行生成业务时，如果出现错误输入、环境不适配等问题时，代码中会抛出异常，需要用户在上层进行异常捕获处理，常见的异常如下：

<a name="table1198934616167"></a>
<table><thead align="left"><tr id="row798920462161"><th class="cellrowborder" valign="top" width="30%" id="mcps1.2.3.1.1"><p id="p1098954601614"><a name="p1098954601614"></a><a name="p1098954601614"></a>异常类型</p>
</th>
<th class="cellrowborder" valign="top" width="70%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>描述</p>
</th>
</tr>
</thead>
<tbody><tr id="row19898461167"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p898964618167"><a name="p898964618167"></a><a name="p898964618167"></a>ZeroDivisionError</p>
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>除0异常。
</td>
</tr>
<tr id="row134754515181"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>ValueError
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>参数值异常。
</td>
</tr>
</tbody>
</table>


3）文件目录权限说明

MindIE SD API会对传入的文件或文件夹做权限安全校验，常见文件与文件夹类型及权限要求说明如下：

<a name="table1198934616167"></a>
<table><thead align="left"><tr id="row798920462161"><th class="cellrowborder" valign="top" width="30%" id="mcps1.2.3.1.1"><p id="p1098954601614"><a name="p1098954601614"></a><a name="p1098954601614"></a>文件</p>
</th>
<th class="cellrowborder" valign="top" width="70%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>权限要求
</th>
</tr>
</thead>
<tbody><tr id="row19898461167"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p898964618167"><a name="p898964618167"></a><a name="p898964618167"></a>Config文件
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>对应三组权限不得超过640且需要和执行用户的所需组和权限保持一致。
</td>
</tr>
<tr id="row134754515181"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>模型权重文件
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>对应三组权限不得超过640且需要和执行用户的所需组和权限保持一致。
</td>
</tr>
<tr id="row134754515181"><td class="cellrowborder" valign="top" width="30%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>模型权重文件夹
</td>
<td class="cellrowborder" valign="top" width="70%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>对应三组权限不得超过750和执行用户的所需组和权限保持一致
</td>
</tr>
</tbody>
</table>
