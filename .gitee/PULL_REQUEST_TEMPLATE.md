<!--
PR描述模板更新日期：20250115
-->

**What type of PR is this?**

> 根据当前PR的情况，选择保留一个：
> 
> 修改问题：``/kind bug``，
> 实现需求：`/kind feature`，
> 其他：`/kind task` 。

<!--
**What type of PR is this?**
> Uncomment only one `/kind <>` line, hit enter to put that in a new line, and remove leading whitespaces from that line:
> 
> /kind bug
> /kind task
> /kind feature
-->

**What does this PR do / why do we need it** :

> 描述这个PR做什么的，为什么要做这些，相对于“PR标题”描述的更清晰一点，有需要，可以用1、2、3、...进行罗列。

**Which issue(s) this PR fixes** :

> 如果这个PR 是修改问题(fix issue)，则需要附上ISSUE单号，不是，直接NA：
> Fixes #ISSUE ID
> Fixes #NA

<!--
**Which issue(s) this PR fixes** :
Fixes #ISSUE ID
```
或
```
**Which issue(s) this PR fixes** :
Fixes #NA
```
-->

**Special notes for your reviewers**:

> 描述关键注意点，风险点，让检视专家重点协助把关。

**Self CheckList** :

> PR提交人对以下CheckList自检项进行全量自检，自检通过或不涉及，均修改 [ ] 为 [x]

- [ ] PR标题和描述，是否按格式填写
- [ ] 代码注释是否完备，是否正确记录错误日志
- [ ] 若涉及对外接口变更，是否已通过变更评审，是否考虑兼容性影响
- [ ] 是否通过本地IDE对代码进行静态检查、格式化处理
- [ ] 是否进行空指针校验
- [ ] 是否进行返回值校验 (禁止使用void屏蔽安全函数、自研函数返回值，C++标准库函数确认无问题可以屏蔽)
- [ ] 若存在资源申请，使用后是否正确释放
- [ ] 若涉及多线程场景，是否考虑并发和死锁
- [ ] 是否充分考虑接口的异常场景
- [ ] 新增或修改的代码是否完成DT测试，且测试覆盖率达到标准要求

**Committer CheckList** :

> Committer 对以下CheckList项进行全量检视，通过或不涉及，均修改 [ ] 为 [x]

- [ ] PR功能单一，超500行代码上库前需要集体检视，超1000行代码需要拆分PR
- [ ] PR中的有效检视意见，是否均已修改完成，Reviewer/Committer已回复ok
- [ ] 测试用例覆盖场景是否完备，自测试报告是否完整
- [ ] 是否选择正确的上库分支
- [ ] PR加分是否满足要求
- [ ] 若涉及对外接口变更，是否已通过变更评审，是否考虑兼容性影响
- [ ] 是否进行返回值校验 (禁止使用void屏蔽安全函数、自研函数返回值，C++标准库函数确认无问题可以屏蔽)
- [ ] 若存在资源申请，使用后是否正确释放
- [ ] 若涉及多线程场景，是否考虑并发和死锁
- [ ] DT增量行覆盖率要求80%

**Test Report** :
  > 各团队根据需要自定制格式，描述关键信息，附上截图。特殊情况请用文字做补充说明。

<!--
Optional, customized as needed.
各团队根据需要自定制格式，描述关键信息，可以附上截图.
-->