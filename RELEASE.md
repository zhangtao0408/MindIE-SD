# Release notes

1.  版本配套说明

    **表 1**  版本配套说明

    <a name="table1198934616167"></a>
    <table><thead align="left"><tr id="row798920462161"><th class="cellrowborder" valign="top" width="50%" id="mcps1.2.3.1.1"><p id="p1098954601614"><a name="p1098954601614"></a><a name="p1098954601614"></a>产品名称
    </th>
    <th class="cellrowborder" valign="top" width="50%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>版本
    </th>
    </tr>
    </thead>
    <tbody><tr id="row19898461167"><td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.1 "><p id="p898964618167"><a name="p898964618167"></a><a name="p898964618167"></a>MindIE
    </td>
    <td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>2.2.RC1
    </td>
    </tr>
    <tr id="row134754515181"><td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>Ascend HDK
    </td>
    <td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>25.3.0
    </td>
    </tr>
    <tr id="row134754515181"><td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>CANN
    </td>
    <td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>8.3.RC1
    </td>
    </tr>
    <tr id="row134754515181"><td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.1 "><p id="p1347510512186"><a name="p1347510512186"></a><a name="p1347510512186"></a>Ascend Extension for PyTorch
    </td>
    <td class="cellrowborder" valign="top" width="50%" headers="mcps1.2.3.1.2 "><p id="p1347545161816"><a name="p1347545161816"></a><a name="p1347545161816"></a>7.2.0
    </td>
    </tr>
    </tbody>
    </table>

2.  特性变更说明

    新增特性：
    -   支持Qwen2.5-VL系列模型W8A8量化。
    -   多模态生成模型支持W8A8量化。

    修改特性：
    -   优化Wan2.2系列的浮点模型，并支持Wan2.2系列模型W8A8量化。
    -   框架接口功能增强。

    删除特性：
    -   无

3.  接口变更说明

    **表 2**  版本配套说明

    <a name="table1198934616167"></a>
    <table><thead align="left"><tr id="row798920462161"><th class="cellrowborder" valign="top" width="40%" id="mcps1.2.3.1.1"><p id="p1098954601614"><a name="p1098954601614"></a><a name="p1098954601614"></a>类名/API原型
    </th>
    <th class="cellrowborder" valign="top" width="20%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>变更类别
    </th>
    <th class="cellrowborder" valign="top" width="40%" id="mcps1.2.3.1.2"><p id="p39891546131618"><a name="p39891546131618"></a><a name="p39891546131618"></a>变更说明
    </th>
    </tr>
    </thead>
    <tbody><tr id="row19898461167"><td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.1 "><p id="p898964618167"><a name="p898964618167"></a><a name="p898964618167"></a>def attention_forward_varlen
    </td>
    <td class="cellrowborder" valign="top" width="20%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>新增
    </td>
    <td class="cellrowborder" valign="top" width="40%" headers="mcps1.2.3.1.2 "><p id="p169891946101610"><a name="p169891946101610"></a><a name="p169891946101610"></a>新增不等长场景的注意力计算模块接口。
    </td>
    </tr>
    </tbody>
    </table>