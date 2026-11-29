# 独立RAG测试集出题规范

此文件只描述数据规范、业务范围和覆盖配额，不包含开发集问题、金标、检索结果或改写样例。

## 角色与允许材料

由新的独立AI上下文编写50题，主开发AI在正式运行前不读取题目与金标。只阅读：

1. `fixtures/policies.json`：两条正式办理政策。
2. `knowledge_base/project_rules.json`：30条流程和服务规则。只依据正文、标题、适用业务确定金标；无需阅读evidence指向的实现文件。
3. `evaluation/rag_test_schema.json`：空数据结构的JSON Schema。
4. 本规范，以及任务消息指定的冻结清单（只有指纹和配置）。

不得阅读开发集、端到端案例、任何评测结果、失败分析、模型提示词、检索实现或其他对话；不得执行检索、调用LLM网络或根据排名调整题目。只可调用既有验证器的`--validate-only`检查结构、版本、适用范围和证据摘录，不运行检索。

## 固定条件

- 只涉及退货RETURN、物流异常LOGISTICS_EXCEPTION；一题一个指定业务过滤类型。
- 两组共享已确认的业务类型。Agent会话历史只有“我想咨询该类售后相关政策”及普通应答，随后发送题目原文；不隐含具体订单、原因或其他业务事实。
- 知识库是项目模拟售后规则。不得当成真实商户政策，不补写任何新承诺。
- 检索候选按业务过滤，最多返回3条；不按预计排名出题，不预写改写查询，也不为Top-3删掉有必要的依据。
- 所有金标必须能在该业务候选范围内定位。多个条款共同回答的题须标明不同回答点；不要把互为替代的条款误当成全部必需。

## 50题配额

| 主类别category | 数量 |
| --- | ---: |
| normal_consultation | 8 |
| colloquial_synonym_ellipsis | 10 |
| confusable_scenarios | 8 |
| multiple_evidence | 8 |
| time_business_boundary | 8 |
| no_answer_or_partial | 8 |

类别可以有交叉含义，但每题只指定一个主类别，主类别合计50。最后8题建议5道无答案、3道部分有答案。正常问题和有据可答的拒绝场景均可包含。无答案题应处于售后语境，不能靠完全不相关领域词降低难度。边界要包含否定、数量、时间或状态条件，避免全部只是显眼的标准术语问法。

问题应自然、自足、无歧义到可以审核金标；省略表达可以省略常用词，但不能依赖不存在的订单事实或之前对话。不要把相同规则改几个字重复成多题。不得使用开发集或端到端题目作为种子。

## 标注规则

- `origin`一律`independent_ai`；ID可用`test_001`至`test_050`。
- `group=answerable`对应`answerability=full, answerable=true`。
- `group=partial_answer`对应`answerability=partial, answerable=true`，必须分别标注有依据的组和`unanswerable_parts`。
- `group=no_answer`对应`answerability=none, answerable=false`，相关条款、证据组和证据摘录均为空。
- 政策明确拒绝办理、事实不足时无法判断、明确不在范围等，若能回答所问，仍是有答案；不与无答案混淆。
- 每个`evidence_groups`包含id、requirement、acceptable_clause_ids；组内为“或”，组间为“且”。每个回答点需完整的直接依据，不只看主题相似。
- `relevant_clause_ids`是所有组内ID的去重并集，`evidence_quotes`对每个ID提供能直接支持回答点的原文连续摘录。必须覆盖全部可接受的直接依据，不能只挑最容易召回的一条。
- `rationale`解释为什么这些依据可回答，以及为什么无答案/部分无答案。不要标注预期改写或预期排名。
- 非部分答案题的`unanswerable_parts`为空；`gold_change_reason`可省略或为null。

## 数据集元信息

使用JSON Schema中的格式，至少设置：

- `dataset_version=rag-test-v1`，`split=test`，`metric_protocol_version=rag-retrieval-v2`。
- `annotation_status=independent_ai_pending_user_review`，reviewed_by与reviewed_at为null；AI审核不是人工审核。
- data_version、policy_version、corpus_version及两份语料SHA-256从允许材料读取或计算。
- `frozen_manifest_sha256`绑定任务指定冻结清单的实际文件SHA-256；`independent_author`填写本独立上下文标识；`authoring_started_at`填写实际带时区UTC时间，须不早于冻结时间。
- 不设置parent_dataset_version、parent_case_file，不继承开发题。

## 交付与自审

写入任务指定的独立目录：

1. `rag_test_v1.json`：50道题和完整金标。
2. `rag_test_review_v1.md`：给用户逐题审核，包含问题、主类别、可答性、证据组逻辑、关键原文摘录、解释和独立AI自审意见。
3. `authoring_record_v1.json`：只含出题者、时间、读取范围、冻结清单绑定、语料与数据集指纹、类别/可答性数量、验证结果和待人工审核状态；不含题目或金标内容。

先检查50题、重复题、配额、金标逻辑、正文证据和业务适用范围，再运行`python -X utf8 -B -m scripts.evaluate_policy_retrieval --cases <文件> --validate-only`。禁止运行正式或开发检索，不把排名结果用于返工。

对主开发AI只返回文件路径、SHA-256、数量、验证是否通过及是否待人工审核；不要在消息、进度或最终回复中泄漏任何题目、答案、条款组合或逐题备注。用户通过审阅文件直接阅读完整内容。

