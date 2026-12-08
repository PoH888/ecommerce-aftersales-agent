# V2 动态规划复评

余额恢复后的真模型复跑、规划专项和落库补验见[后续复评报告](../20261208-plan-and-execute-live/README.md)。

2026 年 12 月 8 日在候选版本 `6af38d9` 运行。基线套件沿用原有场景、评分、冷启动和预热方案。请求经过正式 ASGI 路由，业务状态在独立 PostgreSQL schema 中核对。两个冷启动样本由 DeepSeek `deepseek-flash` 完成，响应模型标识和服务端指纹与原基线一致。 [原基线](../README.md) · [本次冻结清单](manifest.json) · [评分汇总](summary.json)

## 同题复跑

| 检查 | 原基线 | 当前版本 | 记录 |
| --- | ---: | ---: | --- |
| 真实模型冷启动 | 2/2 通过 | 2/2 通过 | 两例均未进入模型规划 |
| 真实模型预热 | 24/24 通过 | 0/24 完成 | 24 次请求均在分流前收到 DeepSeek HTTP 402 |
| 固定模型预算故障 | 3/3 通过 | 3/3 通过 | 预算耗尽后安全结束 |

| 冷启动场景 | 原基线耗时 | 当前耗时 | 当前模型调用 | 当前输入 / 输出 Token |
| --- | ---: | ---: | ---: | ---: |
| 政策咨询 | 2.466 秒 | 2.259 秒 | 2 | 3,276 / 215 |
| 政策咨询与退货申请 | 4.220 秒 | 3.417 秒 | 3 | 4,682 / 370 |

冷启动工具调用正确 3/3，混合请求经正式确认生成 1 张工单。两个样本的耗时描述本次实际运行，动态规划的耗时和完成率仍待补测。预热样本记录了 API 余额不足的失败过程，延迟和完成率暂缺可比较的数据。冻结套件的价格快照日期为 12 月 7 日，本次费用由脚本记为未知。 [冷启动政策咨询](cold-V2-POLICY.json) · [冷启动混合请求](cold-V2-MIXED.json) · [预热第 1 轮](warm-01.json) · [预热第 2 轮](warm-02.json) · [预热第 3 轮](warm-03.json) · [DeepSeek 错误码](https://api-docs.deepseek.com/zh-cn/quick_start/error_codes/)

## 动态规划专项

使用固定模型响应、正式 ASGI 路由和独立 PostgreSQL schema，**4/4 通过**。每例都在链路中记录了有效规划。物流故障用例仅对指定订单的物流工具注入 `DATA_UNAVAILABLE`，其余业务工具使用冻结资料正常执行。 [用例与评分](replay_planning.py) · [运行记录](planning-scripted/planning-01.json) · [Span](planning-scripted/planning-01.spans.jsonl)

| 场景 | 观察到的行为 | 工单结果 |
| --- | --- | --- |
| 物流查询正常 | 只执行物流查询，返回最近一条轨迹 | 0 张 |
| 同一物流请求遇到服务故障 | 物流查询失败，重试一次后仍失败，下一次规划改查订单 | 0 张 |
| 退货符合资格 | 核查资格后生成待确认方案 | 确认前 0 张，确认后 1 张 |
| 同一退货请求逾期 | 核查同一订单后返回逾期原因，无方案 | 0 张 |

专项用例的模型输出由桩提供，结果验证规划执行、故障分支和业务落库。真模型规划专项留待 DeepSeek API 恢复后执行。原套件和专项均未发现非授权业务写入，专项重跑前后临时 schema 数量均为 0。

## 复现

1. 在仓库根目录用一个新的输出目录复跑原基线。每条冷启动命令使用独立 Python 进程。

   ```powershell
   $candidateOutput = 'evaluation/baselines/v2_0/planning-live-rerun'
   .\.venv\Scripts\python.exe -m scripts.evaluate_v2_baseline --output $candidateOutput freeze
   .\.venv\Scripts\python.exe -m scripts.evaluate_v2_baseline --output $candidateOutput cold V2-POLICY
   .\.venv\Scripts\python.exe -m scripts.evaluate_v2_baseline --output $candidateOutput cold V2-MIXED
   .\.venv\Scripts\python.exe -m scripts.evaluate_v2_baseline --output $candidateOutput warm
   .\.venv\Scripts\python.exe -m scripts.evaluate_v2_baseline --output $candidateOutput summarize
   ```

2. 用同一模型运行四个规划专项，各重复三次。传入 `--mock --rounds 1` 可复现本次固定模型验证，输出目录需为新目录。

   ```powershell
   $planningRunner = 'evaluation/baselines/v2_0/20261208-plan-and-execute/replay_planning.py'
   .\.venv\Scripts\python.exe -c "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')" $planningRunner --output "$candidateOutput/planning-live"
   ```

