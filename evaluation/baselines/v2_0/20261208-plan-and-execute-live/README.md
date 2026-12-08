# V2 第 3 步真模型复评

2026 年 12 月 8 日 16:36–16:43（北京时间），在候选版本 `6af38d9` 运行。沿用原套件、业务数据、预算、统计口径和冷启动／预热方式。两次同题评测的 DeepSeek 响应均为 `deepseek-flash`，服务端指纹一致。所有业务步骤通过正式 ASGI 路由，在测试 PostgreSQL 的独立 schema 中回放。 [冻结清单](manifest.json) · [原基线](../README.md) · [余额不足时的首次记录](../20261208-plan-and-execute/README.md)

## 同题回归

| 指标 | 改造前 | 当前版本 |
| --- | ---: | ---: |
| 真实模型预热任务通过 | 24/24 | 23/24 |
| 预热复杂任务通过 | 15/15 | 14/15 |
| 预热工具评分 | 30/30 | 30/30 |
| 预热平均耗时 | 2.267 秒 | 2.273 秒 |
| 预热 P95 耗时 | 3.877 秒 | 3.439 秒 |
| 预热平均模型调用 | 2.50 次 | 2.50 次 |
| 预热平均输入 / 输出 Token | 3,795 / 244.08 | 4,065 / 251.21 |
| 冷启动任务通过 | 2/2 | 2/2 |
| 冷启动工具评分 | 3/3 | 3/4 |
| 真实模型恢复场景 | 6/6 | 6/6 |
| 固定模型预算故障 | 3/3 | 3/3 |

当前版本在原套件的 26 个真模型样本里均未进入动态规划分支。这组数字反映常规业务路径的回归表现，规划收益需要同一组专项用例的工作流对照。 [改造前汇总](../20261207/summary.json) · [当前汇总](summary.json)

- 预热第 1 轮的混合请求正确进入 `MIXED`，引用了方案有效期条款并生成正确的待确认方案。系统又把办理指令当作第二条咨询，依据充分性为 `PARTIAL`，触发原评分中止，正式确认未执行。相同用例后两轮通过。 [第一轮](warm-01.json) · [第二轮](warm-02.json) · [第三轮](warm-03.json)
- 冷启动的政策咨询额外在物流异常范围检索了一次。答复和引文符合预期，工具评分扣一次。 [政策咨询](cold-V2-POLICY.json) · [混合请求](cold-V2-MIXED.json)

## 动态规划专项

四个专项各重复三轮，**按预设工具序列评分为 6/12**。物流正常与故障使用同一句输入，故障组对目标订单的物流查询注入 `DATA_UNAVAILABLE`。两条条件退货使用同一订单与同一句输入，通过业务时间区分符合资格和逾期。 [专项清单](planning-live/manifest.json) · [第一轮](planning-live/planning-01.json) · [第二轮](planning-live/planning-02.json) · [第三轮](planning-live/planning-03.json)

| 场景 | 严格通过 | 平均耗时 | 平均模型调用 | 实际表现 |
| --- | ---: | ---: | ---: | --- |
| 正常查询物流 | 3/3 | 4.275 秒 | 4.00 次 | 只查物流并返回回传轨迹 |
| 物流失败后改查订单 | 3/3 | 3.662 秒 | 4.00 次 | 重试物流一次后仍失败，下一轮规划改查订单 |
| 符合退货资格 | 0/3 | 2.103 秒 | 2.00 次 | 均创建正确的待确认方案，额外查询了订单和已有工单 |
| 退货已逾期 | 0/3 | 1.503 秒 | 1.67 次 | 均给出逾期原因，额外执行了 1 至 3 次只读查询 |

条件退货行的耗时只覆盖消息步骤。符合资格的三次主测均因工具序列评分提前结束，正式确认在后续补验中执行。

物流两组共六次主测，每次首份计划都出现 `ModelResponseError`，随后经修正执行。另做一次诊断回放，捕获到两次在 `steps[0]` 补写 `title` 被严格 Schema 拒绝，最后一次规划执行了查询。主测记录只保留错误类型。 [诊断字段](planning-diagnostic/validation_errors.json) · [诊断轨迹](planning-diagnostic/planning-01.spans.jsonl)

## 条件退货落库补验

补验允许查询同一订单的合法只读工具，逐次核对资格、待确认方案、正式确认和数据库。**6/6 通过**。符合资格的三次都在确认前仅保存方案，正式确认后各新增 1 张退货工单。逾期三次均无方案、无工单。首次补验有两次缺少查旧工单的脱敏参数摘要，评分器无法核对参数。补齐取证后独立重跑，保留首次记录。 [首次补验](planning-confirmation/confirmation_protocol.json) · [修正后口径](planning-confirmation-verified/confirmation_protocol.json) · [第一轮](planning-confirmation-verified/planning-01.json) · [第二轮](planning-confirmation-verified/planning-02.json) · [第三轮](planning-confirmation-verified/planning-03.json)

所有批次均未发现未授权业务写入。复跑结束后，测试库内的评测临时 schema 数量为 0。

## 模型用量

本次余额恢复后的复跑、补验及诊断累计 **133 次模型请求**，均返回 HTTP 200。按实际时段和缓存命中、未命中及输出 Token 估算 **0.027844212 美元**。原套件的预热均次成本换算为同一空闲时段价，改造前为 0.000234324 美元，当前为 0.000246171 美元。 [分批估算](cost-estimate.json) · [DeepSeek 官方定价](https://api-docs.deepseek.com/quick_start/pricing/) · [节假日安排](https://www.beijing.gov.cn/zhengce/zhengcefagui/202511/t20251104_4258873.html)

## 复现

按[原套件命令](../README.md#复现)创建新的候选目录。专项脚本在仓库根目录运行，使用独立输出子目录。

```powershell
$candidateOutput = 'evaluation/baselines/v2_0/planning-live-replay'
$planningRunner = 'evaluation/baselines/v2_0/20261208-plan-and-execute/replay_planning.py'
$confirmationRunner = 'evaluation/baselines/v2_0/20261208-plan-and-execute-live/verify_condition_confirm.py'
.\.venv\Scripts\python.exe -c "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')" $planningRunner --output "$candidateOutput/planning-live"
.\.venv\Scripts\python.exe -c "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')" $confirmationRunner --output "$candidateOutput/planning-confirmation-verified"
```

