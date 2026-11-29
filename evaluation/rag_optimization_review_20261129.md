# 最后一轮RAG检索专项优化（2026-11-29）

最终决定：保留原混合检索排序，只上线BM25索引缓存。16组新增参数和2组单模型Reranker试验已结束；不再调参。新50题在最终冻结后由独立AI编写，用户人工审核后已完成正式三轮公平对照；缓存提速且完整返回一致。

## 1. 实施与数据边界

技术栈继续使用jieba、bm25s、FastEmbed、固定BGE-small-zh-v1.5、NumPy和RRF。原40题及其指标口径、原50题、语料与办理规则未改动。原50题只作为候选确定后的回归门禁，未据其重选参数。旧冻结配置、正式报告及待改源码保存在 baselines/rag_hybrid_v1_20261129/，snapshot.json记录47个文件的SHA256；未提交或推送代码。

原40题：29道有答案、9道无答案、2道业务过滤边界。补充18题：5道多依据、5道部分有答案、5道困难口语、3道无答案；这批是AI开发标注，待人工审核，单独统计。原50题：45道含可回答部分、5道无答案，历史独立属性保留，后续运行称回归。

指标按题宏平均，Precision分母固定K；证据组内OR、组间AND。部分题只计算已知部分的证据覆盖，不意味着整个问题可回答。重复三轮用于稳定性及耗时，不增加独立题数。

## 2. BM25缓存与独立收益

在业务/来源/版本校验之后，以有序候选的标题、正文、编号、业务范围、政策/资料版本、文档类型与出处，加BM25参数及分词规则版本作为缓存键。进程内LRU最多8个索引；不缓存查询、排序结果或条款对象，始终返回当前候选对象。新快照触发新索引，重启后重新构建。正分过滤、查询词去重、文档词频和同分原始顺序保持一致。

原40题三轮、同一search_policy入口的缓存独立消融：

| 路径 | 未缓存平均/P95 | 缓存平均/P95 | 平均耗时下降 |
|---|---:|---:|---:|
| bm25 | 7.112/8.387ms | 0.863/1.164ms | 87.87% |
| hybrid | 11.752/13.775ms | 3.653/4.543ms | 68.91% |

首次查询包含建索引的成本：退货8.04ms、物流8.60ms，单独记录，不伪装成热查询耗时。两个业务的索引主数组共25,136字节（24.55KiB）；此数不含Python词表、快照键、分词器和分配器开销，不等于进程内存。无新增运行依赖。

计时包含实际工具参数校验、业务/来源筛选、查询分词/向量推理、排序和序列化；不含导入、模型加载、文档向量及初始索引准备。CPU请求顺序执行，3轮轮换对照次序，P95采用最近秩。不能外推大语料、冷启动或并发吞吐。

## 3. 最终方案的优化前后对照

以下为同批题、同机、同次最终检查中的旧实现与最终缓存方案。三轮共108题×3=324对完整工具结果逐条一致。

| 数据集 | 旧平均/P95 | 最终平均/P95 | 完整证据覆盖@3 前→后 | 无答案误召回 前→后 |
|---|---:|---:|---:|---:|
| 原40开发题 | 11.748/14.243ms | 3.613/4.446ms | 25/29→25/29 | 8/9→8/9 |
| 补充18题（AI标注） | 12.584/14.278ms | 4.251/5.041ms | 11/15→11/15 | 3/3→3/3 |
| 旧50回归题 | 12.296/14.138ms | 4.984/5.946ms | 42/45→42/45 | 5/5→5/5 |

### 原40开发题：最终质量未改变

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@1 | 86.21% | 86.21% |
| Recall@1 | 74.71% | 74.71% |
| Hit Rate@1 | 86.21% | 86.21% |
| MRR@1 | 0.8621 | 0.8621 |
| 证据组召回率@1 | 79.31% | 79.31% |
| 完整证据覆盖率@1 | 72.41% | 72.41% |

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@3 | 35.63% | 35.63% |
| Recall@3 | 83.91% | 83.91% |
| Hit Rate@3 | 86.21% | 86.21% |
| MRR@3 | 0.8621 | 0.8621 |
| 证据组召回率@3 | 86.21% | 86.21% |
| 完整证据覆盖率@3 | 86.21% | 86.21% |

### 旧50回归题：最终质量未改变

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@1 | 88.89% | 88.89% |
| Recall@1 | 75.56% | 75.56% |
| Hit Rate@1 | 88.89% | 88.89% |
| MRR@1 | 0.8889 | 0.8889 |
| 证据组召回率@1 | 77.78% | 77.78% |
| 完整证据覆盖率@1 | 66.67% | 66.67% |

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@3 | 40.00% | 40.00% |
| Recall@3 | 94.44% | 94.44% |
| Hit Rate@3 | 95.56% | 95.56% |
| MRR@3 | 0.9185 | 0.9185 |
| 证据组召回率@3 | 94.44% | 94.44% |
| 完整证据覆盖率@3 | 93.33% | 93.33% |

原40题的2道业务过滤边界仍均返回共享流程条款（2/2），但不存在返回条款跨业务范围的错误。检索拒绝能力与资料/归属安全边界分别统计，不能混为一谈。

## 4. 参数实验与各措施收益

新增配置严格16组，另保留基线和3组已有参数作为参考，没有穷举。初始实验和后续两组均保留完整逐题排名、金标、分数组件与汇总。参数扫描复用真实得分，不发布模拟耗时；候选随后通过实际工具三轮复跑，348项预测/实际排名对照一致。

| 阶段 | 新增配置数 | 观察 |
|---|---:|---|
| 深度10/20/全量 × RRF 5/20，阈值0.55、等权 | 6 | 完整覆盖@3仍25/29；单独改深度/常数无收益 |
| 两个候选分别改BM25:向量为2:1、1:2 | 4 | 1:2补回部分排序，但覆盖仍25/29，Hit@1下降 |
| 最有希望的两组分别用阈值0.40、0.50 | 4 | 最佳覆盖@3达26/29；新口语题改善，多依据仍遗漏 |
| 固定最佳权重/阈值，深度改20、全量 | 2 | 深度20提高条款Recall@3至91.38%；覆盖@3仍26/29，@5为28/29 |

未运行额外过滤组合：已保留正确证据组的最低最大相似度约0.444，而当前误召回无答案题的最低最大相似度约0.501。提高全局相关性阈值会先删除已有正确依据。未使用的两组过滤额度，在查看旧50题之前记录预算补充说明，改用于开发失败指向的深度20/全量对照，总数仍16。

候选参数：每路20、RRF=60、BM25:向量=1:2、余弦阈值0.40；同时尝试Top3/Top5。27/29始终是优化目标，不是通过/失败门槛。

### 开发集同K对照：候选有收益也有退化

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@3 | 35.63% | 39.08% |
| Recall@3 | 83.91% | 91.38% |
| Hit Rate@3 | 86.21% | 93.10% |
| MRR@3 | 0.8621 | 0.8563 |
| 证据组召回率@3 | 86.21% | 91.38% |
| 完整证据覆盖率@3 | 86.21% | 89.66% |

| 指标 | 对照 | 候选/最终 |
|---|---:|---:|
| Precision@5 | 22.76% | 24.83% |
| Recall@5 | 88.51% | 96.55% |
| Hit Rate@5 | 89.66% | 96.55% |
| MRR@5 | 0.8707 | 0.8649 |
| 证据组召回率@5 | 89.66% | 96.55% |
| 完整证据覆盖率@5 | 89.66% | 96.55% |

原40的Hit@1从86.21%降至79.31%，MRR@3从0.8621降至0.8563；多依据完整覆盖@3从4/4降至3/4。补充题完整覆盖@3从11/15至12/15，@5从12/15至13/15；收益主要来自口语召回，多依据/部分答案的缺口没有整体解决。

Top5查询返回文本平均约500字符，旧Top3约303字符，包含更多弱相关材料。候选热查询耗时约3.62ms（P95 4.45ms），低延迟不能证明回答质量更高。@3和@5只与同K对照比较；Top3运行中原始JSON的扩展@5字段只是对实际返回3条计分，不能当作该算法真正Top5能力。本报告的Top5比较只使用实际返回5条的运行。

### 旧50题回归门禁：候选回退

候选、停止条件和回退规则在回归前已留档：若完整证据覆盖@3或@5低于同K旧基线，则回退排序，保留缓存，禁止根据旧50题继续调参。结果：

| 同K完整证据覆盖 | 旧基线 | 参数候选 |
|---|---:|---:|
| @3 | 42/45（93.33%） | 41/45（91.11%） |
| @5 | 44/45（97.78%） | 44/45（97.78%） |

候选补回test_018，但test_032、test_033的必要依据掉出前三，净损失1道完整覆盖。按预先记录的门禁回退，没有据这些题增加规则或再选配置。最终保留每路10、RRF=60、等权、阈值0.55、Top3。

## 5. Reranker对照及成本

只试1个模型、2种候选规模：cross-encoder/mmarco-mMiniLMv2-L12-H384-v1的INT8 ONNX，固定revision 1427fd652930e4ba29e8149678df786c240d8825，使用现有FastEmbed自定义CrossEncoder及ONNX Runtime CPU，4线程，无新增依赖。中文支持来自官方仓库元信息，模型和分词器指纹见原始报告。来源：[模型仓库](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)、[FastEmbed官方接入方式](https://github.com/qdrant/fastembed/blob/main/README.md)。

试验基于首阶段候选（深度10/阈值0.40/权重1:2），不是后来深度20的方案；没有因后续结果追加重排实验。

| 方案 | 原开发覆盖@3/@5 | 补充题覆盖@3/@5 | 原开发平均/P95 | 补充平均/P95 |
|---|---:|---:|---:|---:|
| tuned_top5 | 89.66%/96.55% | 80.00%/86.67% | 3.84/4.52ms | 4.44/5.70ms |
| reranker_10 | 100.00%/100.00% | 80.00%/86.67% | 89.93/114.22ms | 110.30/135.91ms |
| reranker_20 | 96.55%/100.00% | 86.67%/93.33% | 129.43/164.68ms | 166.20/212.43ms |

模型与分词器共129.42MiB，模型初始化968.13ms；预热后进程工作集较加载前增加约372.25MiB（包含ONNX会话、优化及临时分配，不是纯权重大小）。质量收益真实存在，但P95超过100ms预算，额外CPU/内存成本明显，因此本轮不接入默认路径。模型文件仅留在忽略的.cache中供复现，正式配置不加载它。

## 6. 未解决失败与业务含义

| 开发失败 | 原因 | 本轮最终状态 |
|---|---|---|
| 签收一周内能退吗 | BM25无正分；正确条款向量第4、约0.534，被0.55过滤 | 未解决；不能单靠融合调参把单路第4变第1 |
| 包裹三天没动静 | 正确条款向量第2、约0.444，被阈值过滤 | 参数候选可补回，但整体回归退化后未采用 |
| 多笔同款订单的口语选单 | 正确条款BM25第20、向量第5、约0.539；截断及阈值叠加 | 未解决 |
| 修改申请后旧方案是否有效 | 正确条款向量第1、BM25第7，被共同命中的弱相关条款挤出 | 参数候选可改善，但最终回退 |
| 新增多依据/部分有答案 | 各回答点的条款分别处于第11/12名，召回与融合都可能遗漏 | 补充题单独暴露缺口，没有改金标或删题 |

无答案问题常包含“退货、退款、物流、赔偿”等主题词，BM25正分及高向量相似度仍可能命中缺乏具体答案的资料。相关性与答案充分性不同；RRF分数不是置信度。本轮没有可靠且无正常召回损失的拒绝门限。旧50的5道无答案仍5/5误召回，不包装成已解决，也不据此判断模型幻觉。最终仅缓存，没有重新运行真实LLM回答评审或实时数据库流程；检索结果一致不等于端到端回答验收。

## 7. 验证与冻结

相关回归119项通过，14项未受影响的资格边界用例未重跑；覆盖缓存命中/失效、同分与当前对象、来源/版本/业务范围、办理依据隔离、原文绑定、指标和新正式入口的人工审核门禁。8份原始报告离线重算一致；108题默认注册工具返回与留档一致；参数预测/实际工具348项一致；最终324对完整结果一致。未全项目重测，未运行数据库写入或真实模型端到端复测。

最终冻结清单：[rag_hybrid_optimization_freeze_20261129T140520Z_d514fbd8.json](rag_hybrid_optimization_freeze_20261129T140520Z_d514fbd8.json)，SHA256=238cc4eb26688ef52eaab0fedf33e13ed763bedd7a5179a9aa1c279d9d23819e。冻结后仅允许准备新题、人工审核和正式同K对照，不能继续按新题优化。

## 8. 完整原始结果与复现命令

- 缓存消融：[rag_hybrid_optimization_cache_20261129T134720Z_e02d0701.json](rag_hybrid_optimization_cache_20261129T134720Z_e02d0701.json)
- 最终16组参数：[rag_hybrid_optimization_final_sweep_20261129T135801Z_194475d7.json](rag_hybrid_optimization_final_sweep_20261129T135801Z_194475d7.json)
- 最终候选开发对照：[rag_hybrid_optimization_comparison_20261129T135933Z_48e52680.json](rag_hybrid_optimization_comparison_20261129T135933Z_48e52680.json)
- Reranker两组试验：[rag_hybrid_optimization_reranker_20261129T135544Z_73ca762b.json](rag_hybrid_optimization_reranker_20261129T135544Z_73ca762b.json)
- 旧50回归门禁：[rag_hybrid_optimization_regression_20261129T135942Z_2b26d9f9.json](rag_hybrid_optimization_regression_20261129T135942Z_2b26d9f9.json)
- 最终缓存验收：[rag_hybrid_optimization_final_check_20261129T140036Z_1231d34e.json](rag_hybrid_optimization_final_check_20261129T140036Z_1231d34e.json)
- 一致性与重算审计：[rag_optimization_verification_v1.json](rag_optimization_verification_v1.json)
- 缓存资源口径：[rag_optimization_cache_resources_v1.json](rag_optimization_cache_resources_v1.json)

从项目根目录、已有虚拟环境运行；模型及依赖版本见冻结清单。以下命令用于复现已完成实验，不是新增独立证据，不择优挑轮次：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m pytest -q scripts/test_bm25_cache.py scripts/test_rag_optimization.py scripts/test_hybrid_evaluation.py scripts/test_consultation_retrieval.py scripts/test_policy_retrieval_evaluation.py scripts/test_rag_comparison.py -k 'not policy_return and not policy_logistics'
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --cache-check
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --sweep
# 用上一步新输出替换下面的首阶段报告，或使用留档报告复现最后两组：
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --finish-sweep --selection evaluation/rag_hybrid_optimization_sweep_20261129T135147Z_83fa333f.json
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --compare --selection evaluation/rag_hybrid_optimization_final_sweep_20261129T135801Z_194475d7.json
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --regression --selection evaluation/rag_hybrid_optimization_final_sweep_20261129T135801Z_194475d7.json --decision evaluation/rag_optimization_pre_regression_decision_v1.json
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --final-check
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --recompute evaluation/rag_hybrid_optimization_final_check_20261129T140036Z_1231d34e.json
# Reranker模型已准备时，复现限定的两组试验：
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --reranker --selection evaluation/rag_hybrid_optimization_sweep_20261129T135147Z_83fa333f.json
```

Reranker模型不属于最终依赖；首次复现试验时，按原始Reranker报告的reranker_model字段，从固定repository/revision下载列出的5个文件到 .cache/reranker/mmarco-int8/1427fd652930e4ba29e8149678df786c240d8825/，逐文件核对bytes和SHA256，并将repository、revision、files三字段写为同目录download_manifest.json。不要下载main或其他精度版本，不能用下载时间当查询耗时。

在空缓存机器上准备同一Reranker试验模型，可执行下面的公开文件下载与校验命令。它只准备试验缓存，不修改最终运行依赖：

```powershell
@'
import hashlib, json
from pathlib import Path
import httpx
report = json.loads(Path('evaluation/rag_hybrid_optimization_reranker_20261129T135544Z_73ca762b.json').read_text(encoding='utf-8'))
model = report['reranker_model']
root = Path('.cache/reranker/mmarco-int8') / model['revision']
with httpx.Client(follow_redirects=True, timeout=60) as client:
    for name, info in model['files'].items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        valid = target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == info['sha256']
        if not valid:
            url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
            with client.stream('GET', url) as response:
                response.raise_for_status()
                with target.open('wb') as output:
                    for block in response.iter_bytes(1024 * 1024):
                        output.write(block)
        assert target.stat().st_size == info['bytes']
        assert hashlib.sha256(target.read_bytes()).hexdigest() == info['sha256']
manifest = {key: model[key] for key in ('repository', 'revision', 'files')}
(root / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
'@ | & '.\.venv\Scripts\python.exe' -X utf8 -B -
```

## 9. 新50题人工审核与正式评测已完成

用户在当前对话明确确认“已核对，继续”，审核登记时间为 2026-11-29T22:24:37.831037+08:00（北京时间）。仅更新新数据集的annotation_status、reviewed_by、reviewed_at，原始出题数据与待审核事件存入同目录review_history/；题目及金标cases的规范化SHA256保持55154ce6ecac2a8fdfb513b53caf85a7301b3dcfb75991b5a26f243ad7bf5054不变。独立AI原始出题记录和审核文档保持原样，最新审核状态以review_event_v2.json为准。

新50题在最终代码冻结后独立编写、人工审核后首次正式运行。共42道完全有答案、3道部分有答案、5道无答案；两种实现分别执行3轮，共300次真实工具查询、150对结果。正式前后代码、配置、模型、依赖、数据集和审核指纹核对一致，完整工具返回150/150一致，两种实现的每轮排名均稳定，无执行、来源或业务范围错误。正式汇总离线重算一致，没有根据新题继续调参。

### 同一新独立集、同Top3的正式结果

| 指标 | 旧冻结基线Top3 | 最终缓存Top3 |
|---|---:|---:|
| Recall@1 | 65.89% | 65.89% |
| Recall@3 | 85.74% | 85.74% |
| Hit Rate@1 | 91.11% | 91.11% |
| Hit Rate@3 | 95.56% | 95.56% |
| MRR@3 | 0.9333 | 0.9333 |
| Precision@1 | 91.11% | 91.11% |
| Precision@3 | 47.41% | 47.41% |
| 证据组召回率@1 | 75.56% | 75.56% |
| 证据组召回率@3 | 90.74% | 90.74% |
| 完整证据覆盖率@1 | 66.67% | 66.67% |
| 完整证据覆盖率@3 | 82.22% | 82.22% |
| 无答案误召回率 | 100%（5/5） | 100%（5/5） |
| 平均检索耗时 | 13.248ms | 5.012ms |
| P95检索耗时（最近秩） | 15.620ms | 6.532ms |

质量指标分母为45道含可回答部分题，完整覆盖37/45（82.22%）；部分题只计算已知部分，5道无答案单列。平均耗时下降62.17%，P95下降58.18%；只描述本机、小语料、预热后实际检索，不包含首次模型加载及索引准备，不是并发吞吐或完整Agent耗时。

42道完全有答案题完整证据覆盖@3为34/42（80.95%）；3道部分题的已知证据组均召全（3/3），不能因此称其全部问题可完整回答。5道无答案仍全部误召回，未执行这些题的真实LLM回答，因此不把误召回判为模型幻觉。

### 正式失败分析及Top3容量

共有8道含可回答部分题未完整覆盖：2道完全未命中直接依据，另外6道已命中部分依据但不完整。

| 失败题 | 问题概括 | 最少不同条款数 | 失败类型 |
|---|---|---:|---|
| v2_test_014 | 提交无响应时保留编号、查询原结果 | 1 | 直接依据未入Top3 |
| v2_test_017 | 订单查询故障不能当成没有购买或编造订单 | 1 | 直接依据未入Top3 |
| v2_test_024 | 首次新建复核与历史成功查询的区别 | 2 | 已命中部分依据，缺少必要回答点 |
| v2_test_027 | 两笔订单、申请信息、方案核对与正式提交入口 | 4 | 固定Top3容量不足，且存在排序遗漏 |
| v2_test_028 | 物流条件、原因、方案内容、提交复核与结果含义 | 4 | 固定Top3容量不足 |
| v2_test_031 | 换类型时旧方案、旧原因与原因原文 | 3 | 缺少换类型后旧原因不沿用依据 |
| v2_test_032 | 方案有效期、查看复核与首次新建复核 | 2 | 缺少查看方案的直接依据 |
| v2_test_033 | 事务失败、响应丢失、原方案查询与退款状态 | 4 | 固定Top3容量不足 |

对金标证据组进行最小集合覆盖计算：34题至少需1条不同条款、4题需2条、4题需3条、3题需4条。这3道是v2_test_027、v2_test_028、v2_test_033，即使排序完美，固定Top3也无法覆盖其全部必要依据，因此当前新集完整覆盖@3的结构上限为42/45（93.33%）。这只是容量诊断，所有题和原金标继续保留在正式分母中，没有剔除失败、修订金标或改报更高分数。

现有by_evidence.multiple按证据组数量大于1分组，得到33题；一个条款可能同时覆盖多个回答点，因此这33题不能全部解释为“需要多条不同条款”。正式主指标继续使用冻结的证据组OR/AND口径，不新增替代计分。

新集与旧50题的证据结构不同，不能将旧集93.33%与新集82.22%直接解释为算法退化。公平结论来自同一新集：缓存前后质量完全一致，检索提速，无答案与多依据缺口仍存在。本轮专项优化结束，不据这些新失败改变TopK、参数或金标。

### 正式原始结果与复现

- [正式三轮原始报告](rag_hybrid_optimization_formal_20261129T142440Z_fb03ac67.json)：包括300次查询的原题、金标、返回原文/出处、逐题指标、状态和实际耗时。
- [正式核验与容量诊断](rag_optimization_formal_audit_20261129.json)：包含全部核验项、150对一致性及逐题最少条款数。
- [人工审核事件](holdout/rag_optimization_test_v2/review_event_v2.json)：记录用户确认、审核时间及新旧数据指纹。

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --formal --cases evaluation/holdout/rag_optimization_test_v2/rag_test_v2.json --manifest evaluation/rag_hybrid_optimization_freeze_20261129T140520Z_d514fbd8.json --review evaluation/holdout/rag_optimization_test_v2/review_event_v2.json
& '.\.venv\Scripts\python.exe' -X utf8 -B -m scripts.optimize_hybrid_retrieval --recompute evaluation/rag_hybrid_optimization_formal_20261129T142440Z_fb03ac67.json
```

后续重跑仅用于复现，不能再宣称是新的未曝光测试，不择优挑选轮次。此次只登记审核元信息、执行正式检索及离线核验，未修改实现，也未重复运行之前已通过的119项回归；未运行实时数据库或真实LLM回答评审。

## 10. 简历量化描述

推荐：为售后Agent实现按知识内容、业务范围和版本失效的BM25索引缓存；在50道人工审核独立测试题的三轮同Top3对照中，150对完整工具返回一致，混合检索平均耗时由13.25ms降至5.01ms（下降62.2%），P95由15.62ms降至6.53ms。

若补充质量指标，须写明新独立集45道含可回答部分题的Recall@3=85.74%、Hit@3=95.56%、MRR@3=0.9333、完整证据覆盖@3=82.22%，且缓存前后相同。5道无答案仍全部误召回；这不是回答准确率或真实用户流量效果。

此前原40题CPU热态BM25由7.11ms至0.86ms（87.9%）、混合由11.75ms至3.61ms（69.2%）仍是有效开发/消融数据；优先引用本次新独立集的同口径正式性能结果，不混用不同阶段耗时计算提升。

面试补充：本轮完成16组参数与2组INT8重排，回退了多依据覆盖退化或成本不合适的方案。不要写“准确率95.56%”“解决幻觉”“检索质量显著提升”或将Reranker开发集成绩当成最终部署成果。
