# M1-T08 真实模型查单验收

记录日期为 2026-11-11。六轮查询均使用真实模型 `deepseek-flash`、演示账号 `user_a` 和 `fixtures/orders.json` 中的订单数据。提示词指纹为 `548307ed15c1ed2a5bdaca6543f0fa655c38cfcfdf6faaed476bdb88304c32d5`。

## 实际结果

六轮 CLI 和对应的记录核对均以 `0` 退出。答复中的订单状态、候选或业务错误均按用例核对。

| 用例 | 输入 | 工具结果 | 终端答复 | 执行记录 |
| --- | --- | --- | --- | --- |
| 明确订单号 | 查一下订单 order_a_001 的状态 | `get_order` 查询 `order_a_001` 成功 | 蓝牙耳机已送达 | [日志](../logs/agent/162ccb2e0d834c00af212d920a97ed56.json) |
| 换问法 1 | order_a_001 这单现在是什么状态？ | `get_order` 查询 `order_a_001` 成功 | 蓝牙耳机已送达 | [日志](../logs/agent/9ef2989baa214c23a14bbcfb3c24fb29.json) |
| 换问法 2 | 想确认一下，order_a_001 这单送到了吗？ | `get_order` 查询 `order_a_001` 成功 | 已送达，额外表述有偏差 | [日志](../logs/agent/b7a303ecbcab40b9939baaa8ea467276.json) |
| 换问法 3 | 帮我查一下订单状态，订单号是 order_a_001。 | `get_order` 查询 `order_a_001` 成功 | 蓝牙耳机已送达 | [日志](../logs/agent/58bb7feddf61481db5c17473690414ee.json) |
| 两笔候选 | 帮我查一下我买的那笔蓝牙耳机订单现在是什么状态。 | `find_orders` 查询成功，工具调用仅此一次 | 列出 `order_a_001` 和 `order_a_002`，请用户选择 | [日志](../logs/agent/73cf7727b66e43ff8d1f205349edb455.json) |
| 订单不可查询 | 查一下订单 order_a_999 的状态 | `get_order` 返回 `BUSINESS_ERROR`，错误码为 `ORDER_UNAVAILABLE` | 说明订单不可查询，请用户核对订单号 | [日志](../logs/agent/01f6566e43074ef5a2447c4a08588783.json) |

换问法 2 将 `delivered_at` 表述为「签收时间」，并据 `returnable` 判断「目前仍支持退货」。这两个字段分别记录送达时间和商品可退标记，当前退货资格还需结合政策时限判断。

## 演示步骤

1. 从项目根目录在 PowerShell 启动 CLI，在提示处输入表中的一条问题。

   ```powershell
   .\.venv\Scripts\python.exe -B -X utf8 -m scripts.run_agent
   ```

2. 将 CLI 打印的本轮 JSON 路径传给核对脚本。下面以明确订单号为例。两笔候选和订单不可查询用例分别使用 `scripts.check_order_selection` 和 `scripts.check_order_unavailable`。

   ```powershell
   .\.venv\Scripts\python.exe -B -X utf8 -m scripts.check_order_lookup '<本轮 JSON 的实际路径>'
   ```

3. 对照 `fixtures/orders.json` 核对终端答复，记录答复要点和本轮编号。原始 JSON 由 CLI 保存在本地 `logs/agent/`。
