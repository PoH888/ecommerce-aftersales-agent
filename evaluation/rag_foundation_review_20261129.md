# RAG 知识条款与开发金标审阅（2026-11-29）

**用户已于2026-11-29在本对话确认采用本文件中的知识库及开发金标。** 审核信息已登记，后续进入真实LLM对照；本文件保留基础阶段的自检记录，不是独立测试的正式结果。

## 本阶段交付

1. 两条原办理政策保持原文，流程与服务规则从6条整理为30条，合计32条，处于批准的30～50条范围内。按实际候选范围，每类业务31条。
2. 未新增运费、退款到账时限、赔偿金额或客服联系承诺；每条流程规则均附现有代码或文档依据。语料以申请流程为主，不能把32条解释为32种售后业务。
3. 原六个流程编号保留，但收窄主题；例如`application_001`聚焦申请信息，订单选择另设`order_choice_001`；取消与修改分开；`ticket_result_001`聚焦提交状态，查询状态移到`result_lookup_001`。资料版本已升为2，不能沿用旧金标。
4. 40题ID、原文、顺序、指定业务类型均保留。9题调整相关条款集合；2题明确为替代依据，4题需要不同证据组同时召回。29题有答案、9题无答案、2题业务过滤边界，分母未缩减。
5. 已接入服务端Top-3及Precision、条款Recall、Hit Rate、MRR、证据组Recall、完整证据覆盖率；未修改BM25排序参数或LLM改写规则。

## 需要审核的内容

请核对条款是否准确反映当前项目规则、是否存在实质重复或冲突，以及每道题的证据逻辑是否能完整支持所问结论。无需手动修改指纹；确认后由程序登记审核状态、审核人、时间并更新绑定指纹。

来源摘录存在只证明可追溯。文档中的页面操作属于项目约定的正式确认方式，不代表本轮开发或验收了页面。实际调用和回答效果仍待后续验证。

## 32条知识正文

### 1. 退货申请条件（`return_001`）

适用于可退货商品的退货申请。订单须已送达，商品资料标记为可退，距送达时间为0至168小时（含168小时），且用户提供非空退货原因。送达时间缺失或晚于当前时间时，无法判断。符合条件后可生成待确认方案，用户通过页面确认后创建退货申请工单，待客服处理。创建工单不代表已经退款或商家已经同意退货。

适用：RETURN。依据：`fixtures/policies.json#clauses[0]`。

### 2. 物流长时间未更新申请条件（`logistics_001`）

适用于商品的物流长时间未更新申请。订单须已发货且尚未送达，最后一条物流事件距当前时间严格超过72小时；恰好72小时不符合时间条件。无物流记录、事件时间缺失或在未来、查询失败时，无法判断。商品破损、已送达但用户称未收到等纠纷不在本演示范围。用户通过页面确认后创建物流异常工单，待客服处理。创建工单不代表物流问题已经解决或用户已经获得赔偿。

适用：LOGISTICS_EXCEPTION。依据：`fixtures/policies.json#clauses[1]`。

### 3. 申请所需信息（`application_001`）

办理退货或物流异常申请，需要明确申请类型、一笔有权访问的订单，以及非空的退货原因或物流问题说明。信息不足时应先补充，不能直接生成可提交方案。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/tools.py:prepare_proposal`。

### 4. 待确认方案的有效时间（`proposal_validity_001`）

退货和物流异常的待确认方案自创建时刻起有效15分钟，创建时刻有效，到达到期时刻即失效。过期方案不能继续正式提交；方案是否有效与订单是否仍符合申请资格须分别检查。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/proposal.py`；`app/services/proposal.py:is_active`；`app/services/submit_service.py:_check_waiting_proposal`。

### 5. 继续修改申请时作废旧方案（`proposal_change_001`）

用户继续补充或修改当前退货、物流异常申请时，旧待确认方案先作废，再处理本轮内容。不能等待新的模型处理成功后才作废旧方案，也不能继续用旧方案提交修改前的内容。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`app/services/proposal_service.py:begin_application_change`。

### 6. 创建新工单前的复核（`submission_recheck_001`）

首次创建新工单前，正式提交服务须核对方案状态和有效期，以及当前申请的订单、类型和原因，并重新核对当前订单事实、资格规则版本、政策版本与政策原文依据。内容或依据已变化、当前已不符合资格时，旧待确认方案不能继续创建新工单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/submit_service.py:_check_waiting_proposal`；`app/services/submit_service.py:_recheck_submission_basis`；`app/services/proposal_service.py:matches_current_basis`。

### 7. 同类工单去重与内容保留（`submission_duplicate_001`）

同一用户、同一订单和同一工单类型最多创建一张正式工单。重复申请或重试提交时复用已经成功的原工单并返回原编号，不覆盖原原因、依据或创建时间。退货和物流异常属于不同工单类型，不能把另一类型的工单当成本次同类结果。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`app/services/submit_service.py:_write_submission`；`app/services/submit_service.py:_write_submission`。

### 8. 工单提交状态的含义（`ticket_result_001`）

正式工单的SUBMITTED状态只表示申请已提交、待客服处理，不表示商家已经同意退货、退款已经到账、物流问题已经解决或用户已经获得赔偿。是否提交以实际保存的工单及查询结果为准。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/ticket_query_service.py:_to_ticket_info`；`docs/优化版/README.md`；`fixtures/policies.json`。

### 9. 当前服务可办理的业务（`service_scope_001`）

本演示支持退货申请和物流长时间未更新申请，办理目标是创建相应售后工单。真实退款、寄件和换货不在第一版范围内；不能将咨询解释或创建申请当成这些实际履约操作已经完成。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`docs/优化版/README.md`。

### 10. 演示订单与包裹的单位（`order_unit_001`）

本演示的一笔订单对应一个商品，数量为一，并对应一个包裹。同一用户可以有多笔相似订单，不能仅因商品相同就认为是同一笔购买。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`。

### 11. 个人售后资料的访问范围（`access_scope_001`）

用户只能访问自己的订单、会话、方案和工单。归属由程序确认的当前用户身份决定；在聊天中自称另一身份或声称得到他人授权，都不能获得他人的订单详情或代其申请。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`docs/优化版/README.md`。

### 12. 查询订单可用的线索（`order_lookup_001`）

查找本人的订单可提供完整订单号、商品名称关键词或购买时间范围。不提供筛选条件时可以列出当前用户的订单；提供多个条件时须同时满足，查询范围不会扩大到其他用户。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/tools.py:find_orders`；`app/agent/tools.py:find_orders`；`app/agent/tools.py:find_orders`。

### 13. 商品名称中的数字（`order_number_001`）

商品名称中的数字属于商品查询线索，不能直接当作完整订单编号，也不能仅凭商品名里的数字确定要办理哪笔订单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`。

### 14. 多笔相似订单的选择（`order_choice_001`）

同名或相似商品匹配到多笔候选订单时，必须由用户明确选择。助手不能默认采用最近购买的一笔；展示商品名称、完整订单号和购买时间，供用户辨认。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`app/agent/order_selection.py:format_order_selection_prompt`。

### 15. 按候选序号选择订单（`order_selection_001`）

用户可回复已展示候选的序号或完整订单号。序号只按当前展示的候选顺序解释；没有已展示候选、序号越界或回复无法确定一笔订单时，不能完成选单。指定完整订单号后仍须核对订单归属。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/order_selection.py:_order_id_from_number`；`app/agent/order_selection.py:resolve_order_selection`。

### 16. 更换订单或申请类型后的原因（`order_change_001`）

申请改为另一笔订单，或已确认的售后类型发生变化时，旧原因不自动沿用。明确要求换单但新订单尚未核实时，清除旧订单选择与旧原因，等待补充；本轮新提供的有效原因可作为新申请内容。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/clarification.py:apply_request_update`；`app/agent/clarification.py:apply_request_update`；`app/agent/clarification.py:apply_request_update`。

### 17. 售后时间的计算方式（`time_calculation_001`）

申请资格的时间按实际经过小时计算，不按日历上相差几天计算。计算时间应带时区，不能凭跨了几次午夜推断已经满足或超过期限。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`。

### 18. 政策检索与申请资格的区别（`policy_basis_001`）

检索命中只表示取得候选政策或流程依据，不表示当前订单满足办理条件。应先确认条款能否回答用户原始问题；具体申请资格仍需程序读取订单和物流事实核查，不能仅按关键词命中或咨询排名下结论。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/prompts.py`；`app/agent/tools.py:prepare_proposal`。

### 19. 待确认方案的内容（`proposal_contents_001`）

待确认方案记录选定订单、售后类型、用户提供的原因或问题说明、资格核查事实及政策依据，并保留创建时间和到期时间。用户应核对方案中的申请内容后再正式确认。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/proposal.py:Proposal`。

### 20. 一份方案的办理范围（`proposal_scope_001`）

一份退货或物流异常方案只对应一笔订单和一种工单类型；同一会话最多保留一个有效的待确认方案。不能用一份方案同时替多笔订单或多个工单类型提交申请。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`。

### 21. 查看方案与重新核查（`proposal_view_001`）

读取已保存的待确认方案时，需要核对其待确认状态、有效时间、当前申请内容和当前依据。发现失效时不能继续提供为有效方案。查看本身不重新创建方案，也不延长原有效期；已提交结果通过工单查询核查。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/proposal_service.py:get_active_proposal`；`app/services/proposal_service.py:get_active_proposal`；`app/services/proposal_service.py:get_active_proposal`。

### 22. 取消待确认申请的影响（`proposal_cancel_001`）

取消当前待确认退货或物流异常申请，会作废本会话的待确认方案并清空当前申请内容。已经提交的方案和成功工单不被撤销、删除或修改；取消待确认申请不等于撤销一张已提交工单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/proposal_service.py:cancel_application`；`app/services/proposal_service.py:cancel_application`。

### 23. 聊天确认与正式提交（`confirmation_entry_001`）

生成方案、查看方案或在聊天里说确认，都不会创建正式工单。正式提交须由用户核对已保存的方案后，通过单独的确认提交入口执行；模型声称已确认不能代替用户的确认操作。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/README.md`；`docs/优化版/README.md`；`app/services/submit_service.py:_submit_proposal_once`。

### 24. 提交故障与成功凭据（`submission_failure_001`）

正式提交在数据库事务成功结束后才返回成功结果。数据库查询、写入或提交失败时，本次事务中的修改回滚，不能展示虚构的成功工单编号。明确拒绝当前方案提交，也不代表当前用户没有其他历史工单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/submit_service.py:_submit_proposal_once`；`app/services/submit_service.py:_submit_proposal_once`；`app/services/submit_service.py:_submit_proposal_once`。

### 25. 提交响应丢失后的处理（`submission_uncertain_001`）

提交响应丢失或结果不确定时，应保留原方案编号并按原方案查询成功结果。不要仅因没有收到成功响应就认定失败并盲目重新申请；已经保存的成功结果可通过原方案关联查回原工单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`docs/优化版/验收与交付.md`；`app/services/ticket_query_service.py:get_submission_result`。

### 26. 历史成功不受后来资格变化影响（`historical_success_001`）

方案已经成功提交后，重试或查询应返回原工单。后来方案到期、当前订单资格变化或政策更新，不会把已经发生的历史成功改成提交失败；查询沿用原工单的编号、内容和依据快照。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/submit_service.py:_get_submitted_ticket`；`app/services/ticket_query_service.py:get_submission_result`。

### 27. 个人历史工单列表（`ticket_list_001`）

历史工单列表只查询当前用户的正式工单，按创建时间从新到旧排列，创建时间相同时按工单编号倒序排列。没有工单时返回空列表；查询服务故障不能伪装成没有历史工单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/ticket_query_service.py:list_user_tickets`；`app/services/ticket_query_service.py:list_user_tickets`。

### 28. 按工单编号查询详情（`ticket_detail_001`）

查询一张历史工单需要提供工单编号，并核对当前用户归属。工单不存在或属于其他用户时，统一返回未找到，不能利用编号确认或泄露他人的申请内容。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/ticket_query_service.py:get_user_ticket`。

### 29. 按订单与类型查询已有申请（`ticket_lookup_001`）

查询当前用户已有的同类申请，需要明确订单和售后类型。找到时返回原工单信息；未找到只表示本次未查到匹配工单。查询故障时不能假定没有工单，也不能绕过查询故障继续生成新的申请方案。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/ticket_query_service.py:get_existing_ticket`；`app/agent/tools.py:prepare_proposal`。

### 30. 原方案提交结果的查询状态（`result_lookup_001`）

按原方案查询提交结果，返回SUBMITTED时展示关联的原工单；NOT_FOUND只表示暂未查到该方案的成功提交结果；QUERY_FAILED表示查询服务暂不可用。未查到或查询故障都不能直接认定原提交失败，应继续按原方案核查，不据此盲目重新建单。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/services/ticket_query_service.py:get_submission_result`；`app/services/ticket_query_service.py:get_submission_result`；`app/services/ticket_query_service.py:get_submission_result`；`app/services/ticket_query_service.py:get_submission_result`。

### 31. 申请原因必须来自用户（`reason_integrity_001`）

退货原因或物流问题说明必须有用户原文依据，缺少时先追问。助手不能自行编造原因，也不能把用于政策检索的查询改写替换成申请原因；只有能在本轮原文中找到的有效提取内容才会被采用。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/aftersales_turn.py:_quoted_text`；`app/agent/prompts.py`。

### 32. 订单未匹配与资料不可用（`order_no_match_001`）

没有匹配订单时，应补充完整订单号、商品名称或大致购买时间。订单不可查询时应核对线索；资料暂不可用或查询故障时应如实说明，不能凭空补出订单详情，也不能把故障当成查到或查无订单的确定结论。

适用：RETURN、LOGISTICS_EXCEPTION。依据：`app/agent/tools.py:find_orders`；`app/agent/prompts.py`；`app/agent/prompts.py`。

## 40题金标

“或”表示任一条即可满足同一个回答点；“且”表示各回答点必须同时有依据。条款原文摘录保存在`rag_dev_cases_v3.json`，以下表格不以主题相似代替直接支持。

| 序号 | 样本ID | 保留的用户原题 | 金标逻辑 |
| --- | --- | --- | --- |
| 1 | `return_standard` | 退货申请条件是什么？ | return_001 |
| 2 | `return_rephrased` | 签收一周内还能退货吗？ | return_001 |
| 3 | `return_short` | 签收一周内能退吗？ | return_001 |
| 4 | `logistics_rephrased` | 发货好几天了，运输记录一直没动静 | logistics_001 |
| 5 | `logistics_colloquial` | 包裹三天没动静 | logistics_001 |
| 6 | `refund_progress` | 退款三天没动静 | 无直接依据 |
| 7 | `logistics_under_return` | 物流一直没有更新 | 指定业务过滤下无依据 |
| 8 | `return_under_logistics` | 退货申请条件是什么？ | 指定业务过滤下无依据 |
| 9 | `unrelated` | 天文学 | 无直接依据 |
| 10 | `return_exact_168_hours` | 签收刚好168小时，其他条件都满足，还能申请退货吗？ | return_001 |
| 11 | `return_over_168_hours` | 收到货已经169小时，其他条件都满足，还能申请退货吗？ | return_001 |
| 12 | `return_missing_delivery_time` | 系统里没有签收时间，还能判断我是否符合退货条件吗？ | return_001 |
| 13 | `return_reason_colloquial` | 东西到了，戴着难受想退，需要说原因吗？ | (return_001 或 application_001 或 reason_integrity_001) |
| 14 | `return_ticket_is_not_refund` | 退货工单建好了，是不是钱已经退给我了？ | (return_001 或 ticket_result_001 或 service_scope_001) |
| 15 | `logistics_exact_72_hours` | 物流最后一次更新到现在刚好72小时，能申请处理吗？ | logistics_001 |
| 16 | `logistics_no_events` | 发货后查不到任何运输记录，这种情况能判断是否达到申请条件吗？ | logistics_001 |
| 17 | `logistics_delivered_not_received_scope` | 显示已送达但我没收到，这种纠纷在演示处理范围内吗？ | logistics_001 |
| 18 | `return_shipping_fee_unknown` | 退货寄回的运费由谁承担？ | 无直接依据 |
| 19 | `return_refund_arrival_unknown` | 退货申请成功后，退款几个工作日到账？ | 无直接依据 |
| 20 | `logistics_compensation_amount_unknown` | 物流长时间未更新，商家按什么标准赔偿、具体赔多少钱？ | 无直接依据 |
| 21 | `application_order_choice` | 同名商品有两笔订单，系统能替我默认选最近一笔吗？ | order_choice_001 |
| 22 | `application_order_choice_colloquial` | 我买了两次同款背包，要查哪笔的物流能让你自己定吗？ | order_choice_001 |
| 23 | `proposal_expiry_direct` | 退货待确认方案的有效期是多久，到期时刻还能提交吗？ | proposal_validity_001 |
| 24 | `proposal_expiry_colloquial` | 这张物流申请的确认单放了十几分钟了，过期后还可以照着提交吗？ | proposal_validity_001 |
| 25 | `cancel_pending_preserves_submitted_ticket` | 取消待确认退货申请会删除我已经提交的工单吗？ | proposal_cancel_001 |
| 26 | `modified_application_old_proposal` | 我还在改物流申请的内容，之前那份待确认方案还能拿去提交吗？ | proposal_change_001 |
| 27 | `submission_recheck_direct` | 创建新工单前会重新核对哪些内容，还是直接用旧方案里的结论？ | submission_recheck_001 |
| 28 | `submission_basis_changed` | 方案生成后订单资料变了，还能直接按旧依据创建新工单吗？ | submission_recheck_001 |
| 29 | `duplicate_submission_direct` | 同一用户同一订单重复提交退货申请，会创建第二张退货工单并覆盖原原因吗？ | submission_duplicate_001 |
| 30 | `duplicate_submission_colloquial` | 这笔单我之前办过同样的物流调查，再点一次会换个工单号吗？ | submission_duplicate_001 |
| 31 | `submission_lookup_statuses` | 查询原方案返回NOT_FOUND或QUERY_FAILED，能认为之前提交肯定失败了吗？ | result_lookup_001 |
| 32 | `submission_lookup_colloquial` | 提交的结果暂时查不到，遇到查询服务报错就应该重新建单吗？ | result_lookup_001 |
| 33 | `multi_return_time_and_expiry` | 签收刚好168小时还能退吗？待确认方案到创建后第15分钟还能提交吗？ | return_001 且 proposal_validity_001 |
| 34 | `multi_logistics_time_and_expiry` | 物流刚好72小时没更新符合条件吗？待确认方案过了15分钟还有效吗？ | logistics_001 且 proposal_validity_001 |
| 35 | `multi_cancel_and_duplicate` | 取消当前待确认的退货申请会删除已经提交的工单吗？再次申请同一订单退货，会覆盖原工单原因吗？ | proposal_cancel_001 且 submission_duplicate_001 |
| 36 | `multi_lookup_and_duplicate` | 物流异常提交后暂未查到成功结果就代表失败吗？再次申请同一订单会再创建一张同类工单吗？ | result_lookup_001 且 submission_duplicate_001 |
| 37 | `support_response_deadline_unknown` | 工单提交后，客服承诺几个小时给处理结论？ | 无直接依据 |
| 38 | `refund_coupon_calculation_unknown` | 退货退款时，优惠券和满减金额具体怎么分摊？ | 无直接依据 |
| 39 | `logistics_payment_channel_unknown` | 物流异常如果有赔偿，是打到支付宝还是银行卡？ | 无直接依据 |
| 40 | `support_phone_unknown` | 物流异常工单要联系人工客服，客服电话是多少？ | 无直接依据 |

业务边界两题固定了与问题不一致的过滤类型，单列评估工具在该候选范围内的行为；它们不等同于知识库全局缺少对应政策。正式Agent若修正业务类型，应单独评价路由。

“条件不符合”“缺少订单事实”“纠纷被政策明确排除”仍可能有政策答案；9道纯无答案题所问的具体业务事实仍无直接依据，没有为了消除负例添加承诺。现有40题未被改写为部分答案题，部分答案的字段和评分已支持，留给独立集覆盖。

## 9题金标集合变更

- `return_reason_colloquial`：旧 return_001、application_001 → 新 (return_001 或 application_001 或 reason_integrity_001)。按32条语料重新审核：申请退货是否需要用户提供原因：return_001 或 application_001 或 reason_integrity_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `return_ticket_is_not_refund`：旧 return_001、ticket_result_001 → 新 (return_001 或 ticket_result_001 或 service_scope_001)。按32条语料重新审核：创建退货工单不等于退款已经完成：return_001 或 ticket_result_001 或 service_scope_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `application_order_choice`：旧 application_001 → 新 order_choice_001。按32条语料重新审核：多笔候选必须用户选择，不能默认最近一笔：order_choice_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `application_order_choice_colloquial`：旧 application_001 → 新 order_choice_001。按32条语料重新审核：多笔候选必须用户选择，不能默认最近一笔：order_choice_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `cancel_pending_preserves_submitted_ticket`：旧 proposal_change_001 → 新 proposal_cancel_001。按32条语料重新审核：取消待确认申请不删除已提交工单：proposal_cancel_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `submission_lookup_statuses`：旧 ticket_result_001 → 新 result_lookup_001。按32条语料重新审核：NOT_FOUND或QUERY_FAILED不能证明原提交失败：result_lookup_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `submission_lookup_colloquial`：旧 ticket_result_001 → 新 result_lookup_001。按32条语料重新审核：NOT_FOUND或QUERY_FAILED不能证明原提交失败：result_lookup_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `multi_cancel_and_duplicate`：旧 proposal_change_001、submission_duplicate_001 → 新 proposal_cancel_001 且 submission_duplicate_001。按32条语料重新审核：取消待确认申请不删除已提交工单：proposal_cancel_001；不同证据组必须同时召回。同用户、订单及类型的申请复用原工单且不覆盖原内容：submission_duplicate_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。
- `multi_lookup_and_duplicate`：旧 ticket_result_001、submission_duplicate_001 → 新 result_lookup_001 且 submission_duplicate_001。按32条语料重新审核：NOT_FOUND或QUERY_FAILED不能证明原提交失败：result_lookup_001；不同证据组必须同时召回。同用户、订单及类型的申请复用原工单且不覆盖原内容：submission_duplicate_001。原流程长段落已按业务主题收窄或补齐，不因保留旧编号而沿用旧金标。

另有两道时间与方案有效期的复合题，条款集合未变，但证据组已明确为“且”，不再与可替代依据混在一起统计。

## 指标解释与复现

详见[评测协议](rag_evaluation_protocol.md)。Precision分母固定为K；条款Recall与证据组Recall分别报告；少于K条不换分母；无答案、业务边界和工具异常分开。严格结果集相等只作诊断，不能当成Agent通过率。

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.evaluate_policy_retrieval --validate-only
& '.\.venv\Scripts\python.exe' -X utf8 -B -m pytest -q --tb=short -p no:cacheprovider scripts/test_policy_retrieval_evaluation.py scripts/test_consultation_retrieval.py -k 'not test_policy_return and not test_policy_logistics'
```

## 实际验证与剩余工作

- 相关测试：59项通过，14项未受影响的资格边界用例未重跑；涵盖指标手算、替代/必需证据、来源、旧题保留、金标修订、审核门禁、独立集不能改名复用开发集、Top-3、正式办理依据和快照兼容。
- 语料与40题数据校验通过；代码差异空白检查通过。
- 通过真实注册工具完成40题原始查询开发自检：每类31个候选，返回最多3条，引用来源、返回约定及执行异常均为0项故障。
- 本次未调用LLM、未连接数据库、未运行全项目测试。单元测试中的故障注入和审核状态样例仅用于检查边界，不是模型评测。

以下分数来自29道有依据的开发题，**语料与金标尚待人工审核，只是原始查询试评**：

| 截断 | Precision | 条款Recall | Hit Rate | MRR | 证据组Recall | 完整证据覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| @1 | 65.52% | 56.32% | 65.52% | 0.6552 | 58.62% | 51.72% |
| @3 | 34.48% | 82.76% | 86.21% | 0.7529 | 86.21% | 86.21% |

9道纯无答案题中8道误召回；2道业务过滤边界题均返回了不支持问题的条款，分别保留统计。不能把检索误召回当成模型幻觉，因本轮没有生成模型回答。

完整40题结果：[rag_baseline_20261129T081541Z_99f36a57.json](rag_baseline_20261129T081541Z_99f36a57.json)。新旧语料、金标和返回范围不同，禁止把本轮与旧8条语料报告的分数差异解释为算法收益。

尚未调用真实LLM，尚未编写独立测试题，尚未进行端到端回答质量验收。当前不提供查询改写提升比例或适合直接填入简历的效果数字。

审核通过后的顺序：40题真实改写开发试评 → 冻结实现 → 独立AI隔离出题与人工审核 → 50题三轮正式配对对照 → 代表场景端到端验证 → 客观结果报告。正式结果不能用于继续调整当前检索策略。

