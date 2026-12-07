# 电商售后工单 Agent

一个本地电商售后演示。用户可以用自然语言申请退货或处理物流长时间未更新，查看订单候选、政策依据和办理方案，并在网页确认后生成可回查的工单。

## 本地启动

1. **安装依赖。** 在项目根目录使用 PowerShell。本地验证使用 Windows、Python 3.13.12 和 PostgreSQL 18.6。

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **配置模型。** 首次将 [.env.example](.env.example) 复制为 `.env`，已有配置时直接编辑。填写 `MODEL_NAME`、`MODEL_BASE_URL`、`MODEL_API_KEY`。模型服务需支持 Chat Completions 和函数工具调用，`MODEL_BASE_URL` 填服务的接口根地址，程序会追加 `/chat/completions`。每轮默认最多调用模型 6 次、工具 8 次，限时 60 秒。评测使用 `deepseek-flash`。

   政策咨询使用本地 BGE 向量模型。需要演示咨询时，首次从项目根目录准备固定模型快照。下方的退货、物流办理演示从原始政策核对办理依据，可以直接开始。 [模型文件与指纹](evaluation/rag_hybrid_freeze_20261129T110650Z_6bd018bc.json)

   ```powershell
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qdrant/bge-small-zh-v1.5', revision='46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59', cache_dir='.cache/fastembed', allow_patterns=['model_optimized.onnx', 'config.json', '*token*.json'])"
   ```

3. **准备 PostgreSQL。** 应用连接本机 `127.0.0.1`。首次用数据库管理员进入 `psql`，例如 `psql -h 127.0.0.1 -p 5432 -U postgres -d postgres`，再创建与数据库同名的登录角色和各自的库。Windows 也可以从 PostgreSQL 的 SQL Shell 进入。已经建好的角色和库直接复用。

   ```sql
   CREATE ROLE aftersales_demo LOGIN;
   \password aftersales_demo
   CREATE DATABASE aftersales_demo OWNER aftersales_demo;
   CREATE ROLE aftersales_test LOGIN;
   \password aftersales_test
   CREATE DATABASE aftersales_test OWNER aftersales_test;
   ```

   在项目根目录创建或编辑 `.env.database`，把示例值换成上一步设置的密码，端口与实际服务一致。两个密码字段均为必填。

   ```dotenv
   POSTGRES_PORT=5432
   DEMO_DATABASE_PASSWORD=填入演示库角色的密码
   TEST_DATABASE_PASSWORD=填入测试库角色的密码
   ```

4. **初始化演示库并启动网页。** 初始化会执行 Alembic 迁移到当前 `0004`，并登记资料批次 `demo-v1` 的内容指纹。相同资料可重复初始化。用户、订单、物流和政策来自 [fixtures](fixtures)，网页启动时加载并校验。登录、会话、方案、执行记录和工单保存在 PostgreSQL。

   ```powershell
   .\.venv\Scripts\python.exe -m scripts.init_db --target demo
   .\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
   ```

   打开网页，选择演示账号并点击 **进入**。常规入口的写请求使用固定地址 `127.0.0.1:8000`。按 `Ctrl+C` 停止服务。 [本地演示页](http://127.0.0.1:8000/)

5. **复演两种可办理场景。** 固定资料里的签收日期会随时间超出退货窗口。演示脚本会在 `aftersales_test` 的临时 schema 中准备当前可办理的订单，网页沿用正式业务路径。打开终端打印的地址，按 `Ctrl+C` 正常退出后会清理这轮数据。 [演示步骤](evaluation/m6_t31/README.md#网页演示)

   ```powershell
   .\.venv\Scripts\python.exe -m scripts.check_web_page serve
   ```

## 运行追踪

在 PowerShell 设置 `$env:AGENT_TRACING = 'console'`，再启动网页或运行 `.\.venv\Scripts\python.exe -m scripts.run_agent`，可在终端查看每轮的 Span。默认模式为 `off`。命令行日志的 `turn_id` 对应 Span 上的 Run ID，`trace_id` 对应整条链路。

接入 Langfuse 时，在同一个 PowerShell 会话里配置 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`，并设置 `$env:AGENT_TRACING = 'langfuse'` 后启动应用。可按 `agent.turn` 的 `run_id` 元数据定位一轮对话，按 `proposal_ref` 关联待确认方案与后续提交。 [Langfuse OTLP 配置](https://langfuse.com/integrations/native/opentelemetry)

`.\.venv\Scripts\python.exe -m scripts.summarize_agent_traces` 汇总 `logs/agent` 中已追踪的命令行轮次。若有经核实的统一费率，可传入 `--pricing <文件>`。该 JSON 以模型名为键，每项包含 `input_usd_per_million` 和 `output_usd_per_million`。缺少完整用量或费率时，费用为 `null`。

## 架构

```mermaid
flowchart TD
    Browser["浏览器 · 售后对话、选单、确认"] --> API["FastAPI · 演示登录、同源检查、资源归属"]
    API -->|对话与选单| Agent["Agent · 分流、字段提取、调用预算"]
    Agent <-->|结构化请求与响应| Model["对话模型 · Chat Completions"]
    Agent --> Tools["只读工具 · 订单、物流、资格、政策、历史工单"]
    Tools --> Facts["业务查询与规则 · 账号过滤、资格判断、政策检索"]
    Facts --> Fixtures["本地 JSON · 用户、订单、物流、政策与流程资料"]
    Facts -->|查询已有工单| DB[(PostgreSQL)]
    Agent --> Draft["方案服务 · 核对事实与政策后准备方案"]
    Draft --> Facts
    Draft -->|保存待确认方案| DB
    Agent -->|持久化会话和轮次记录| DB
    API -->|确认原方案编号| Submit["提交服务 · 再核验、事务、去重"]
    Submit -->|写入工单、方案状态和执行记录| DB
    API -->|读取会话、工单和提交结果| DB
```

办理流程由服务端注入登录账号、校验工具参数，并按订单事实和生效政策判断资格。待确认方案先持久化，工单写入由页面的 **确认提交** 触发。提交服务锁定并重查方案，利用事务和「账号、订单、售后类型」唯一约束防止重复写入。页面收不到确认响应时，可以按原方案编号核查结果。 [工具实现](app/agent/tools.py) · [确认接口](app/api/proposals.py) · [提交事务](app/services/submit_service.py)

## 评测与已知限制

| 记录 | 结果 |
| --- | --- |
| [T30 首轮验收](evaluation/m6_t30/README.md) | 基线可办理 25/30、边界 20/20，候选可办理 28/30、边界 17/20。两版均未达门槛。 |
| [可靠性改进复验](evaluation/m6_reliability/README.md) | 原集回归和新冻结集均为可办理 30/30、边界 20/20。指定测试中额外重复工单、跨账号写入、未经确认新增均为 0。 |

- 本项目面向本地单进程演示，用户在页面选择预置账号，业务止于创建和查询模拟售后工单。另一环境的全新安装尚未验证。
- 模型结果可能波动。新冻结集仅运行一轮，50 条中有 49 条调用真实模型，1 条使用固定响应检查预算耗尽。案例预期由 Codex 复核，独立人工复核待完成。 [逐案例数据](evaluation/m6_reliability_run_20261206T054658530399Z.json)
- 咨询依赖固定版向量模型，检索命中时仍需核对原文是否足以回答。历史流程资料还有 3 条源码摘录的追溯检查失败。 [咨询检索记录](evaluation/rag_optimization_review_20261129.md) · [流程资料检查记录](evaluation/m6_reliability/README.md#相关回归)

[演示脚本、失败复盘和简历文字](evaluation/m6_t31/README.md)
