# 项目售后咨询资料

当前语料与40题开发金标已由用户在2026-11-29的本对话确认采用。已完成32条规则整理、1轮40题真实LLM对照及12个真实Agent代表场景；独立测试仍需另行审核。

## 资料与版本

| 来源 | 内容 | 版本 |
| --- | --- | --- |
| `fixtures/policies.json` | 原有退货、物流异常两条办理政策，正文不变 | `data_version=demo-v1, policy_version=1` |
| `knowledge_base/project_rules.json` | 30条有项目来源的流程与服务规则 | `corpus_version=2, review_status=user_reviewed` |

共享规则只存一份，合计32条；按业务过滤后，退货和物流异常各有31个候选。资料限于本项目两类业务，不新增运费、退款到账时间、赔偿标准等承诺。

`APPLICATION_POLICY`使用正式`policy_version`；`WORKFLOW_RULE`的`policy_version`为null，使用`document_version`。返回模型的内容包括正文、类型、版本、出处，不包含内部代码摘录。

## 办理与咨询

正式方案继续按可信业务类型选取`return_001`或`logistics_001`，不采用咨询检索第一名。咨询资料缺失、无效、版本批次不符或编号冲突会返回明确错误，不冒充正常无命中；正式办理不依赖流程文件。

`search_policy`现在最多返回3条BM25正分结果，与评测使用同一个Top-K常量；@1取返回列表第一条。排序算法和参数保持原值。

## 审阅与评测

- [条款与40题金标审阅](../evaluation/rag_foundation_review_20261129.md)
- [评测协议、复现命令与后续实验约定](../evaluation/rag_evaluation_protocol.md)
- 当前开发集：`evaluation/rag_dev_cases_v3.json`。保留40题，使用证据组区分可替代依据与必须同时召回的依据。
- 原`rag_dev_cases.json`、`rag_dev_cases_v2.json`和旧报告保留追溯；与当前语料和返回范围不同时，不作为新版本分数比较的对照。
- 真实对照前必须审核具体语料与金标。`--validate-only`只校验数据，默认检索运行只是开发自检；`--require-reviewed`在未审核时拒绝执行。

旧`check_rag_corpus_draft.py`及最初两条语料的精确集合检查是历史审核资料，不用于验收当前32条语料。
