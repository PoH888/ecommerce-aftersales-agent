# 本轮冻结后的独立50题规范

你是隔离上下文的独立出题AI。仅允许读取任务指定的新冻结清单，以及以下材料：

1. fixtures/policies.json
2. knowledge_base/project_rules.json
3. evaluation/rag_test_schema.json
4. 本规范

不得读取开发题、补充开发题、旧测试题、任何检索实现、报告、失败分析或其他对话。不得运行检索、调用LLM网络或按排名修改问题。只可用既有验证器的 --validate-only 进行结构、版本、证据和业务范围检查，不得阅读验证器源码。

从正文独立编写50道自然、自足的问题，一题一个业务过滤类型RETURN或LOGISTICS_EXCEPTION。不要依赖不存在的历史对话、订单或用户事实。知识库是项目模拟规则，不是现实商家的承诺。最终工具最多返回3条，但不得为方便Top3而删减必要依据或降低难度。

主类别固定配额：normal_consultation 8题，colloquial_synonym_ellipsis 10题，confusable_scenarios 8题，multiple_evidence 8题，time_business_boundary 8题，no_answer_or_partial 8题（5道完全无答案、3道部分有答案）。允许语义交叉但每题只占一个主类别。覆盖否定、时间端点、状态/范围区别和多个必要回答点，避免同一规则简单改字重复出题。无答案问题保留自然售后语境，不能用无关领域词充数。

证据组内OR、组间AND；每个回答点须有直接完整依据。把所有可替代的直接依据列入组内，relevant_clause_ids为组内ID去重并集。evidence_quotes必须是相应正文的连续原文。不能只挑容易召回的一条，也不能把仅主题相近的材料当作直接答案。

明确拒绝办理或资料不足时无法判断，如果正文能回答所问，仍属于有答案。部分题必须分开标注已知证据组及unanswerable_parts；完全无答案题的ID、证据组和摘录均为空。

写入 evaluation/holdout/rag_optimization_test_v2/：

1. rag_test_v2.json：使用给定JSON Schema，dataset_version=rag-optimization-test-v2，split=test，metric_protocol_version=rag-retrieval-v2；annotation_status=independent_ai_pending_user_review，reviewed_by/reviewed_at为null；origin统一independent_ai，ID用v2_test_001至v2_test_050。版本与语料指纹从允许文件计算，frozen_manifest_sha256绑定任务指定的新冻结清单，independent_author为本独立上下文标识，authoring_started_at填写真实带时区时间，不得早于新冻结时间。不设置父数据集。
2. rag_test_review_v2.md：供用户逐题审核，包含原问题、可答性、必要回答点、证据组的OR/AND逻辑、全部直接原文和理由。明确这是独立AI自审、待人工审核。
3. authoring_record_v2.json：使用independent_author、authoring_started_at、authoring_finished_at记录出题者和带时区起止时间，另含读取白名单、frozen_manifest_sha256、dataset_sha256、语料指纹、50题类别/可答性数量、校验结果和pending_user_review状态。另含cases_sha256：对JSON的cases数组执行 json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(',', ':')) 后按UTF8取SHA256。不得包含题目、答案、条款组合或逐题备注。

完成原文自审后仅执行：

python -X utf8 -B -m scripts.evaluate_policy_retrieval --cases evaluation/holdout/rag_optimization_test_v2/rag_test_v2.json --validate-only

严禁把AI审核登记为用户审核。主开发AI在人工审核及正式评测完成前保持盲态。向主开发AI的消息仅返回三个文件的路径、SHA256、题数、结构校验是否通过及待人工审核状态；不要泄漏问题、答案、条款组合或任何逐题内容。
