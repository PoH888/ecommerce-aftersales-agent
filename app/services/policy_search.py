from collections import Counter
from dataclasses import dataclass
from math import log1p
from operator import itemgetter
from typing import Literal

import jieba

from app.data.loader import POLICIES_FILE, PROJECT_ROOT, PolicyFixture


@dataclass(frozen=True)
class PolicyChunk:
    """保存一条可检索、可引用的政策原文。

    Attributes:
        policy_clause_id: 条款编号，用于识别命中的条款。
        policy_version: 政策版本，用于核对引用是否来自当前版本。
        title: 条款标题，供检索和展示使用。
        business_type: 适用的售后类型，供检索前筛选。
        content: 完整条款原文，供检索和引用。
        source_title: 政策资料的标题，供用户识别出处。
        source_location: 项目相对路径和 JSON 字段位置，供定位原文。
    """
    policy_clause_id: str
    policy_version: int
    title: str
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"]
    content: str
    source_title: str
    source_location: str


def build_policy_chunks(policies: PolicyFixture) -> list[PolicyChunk]:
    """将已校验的政策条款转换为可检索的片段。

    Args:
        policies: load_policies() 返回的政策资料，包含条款、版本和来源标题。

    Returns:
        list[PolicyChunk]: 按原文顺序排列的片段。资料没有条款时返回空列表。
    """
    # 将固定政策文件的路径转换为项目相对路径，统一用 / 分隔
    source_path = POLICIES_FILE.relative_to(PROJECT_ROOT).as_posix()

    # 按原文顺序收集片段。没有条款时，调用方会收到空列表
    chunks: list[PolicyChunk] = []

    for index, clause in enumerate(policies.clauses):
        # 用从 0 开始的条款下标定位正文，方便复核引用
        source_location = f"{source_path}#clauses[{index}].content"

        # 每条原文生成一个片段，让适用条件、例外和出处能一起返回。
        chunks.append(
            PolicyChunk(
                policy_clause_id=clause.id,
                policy_version=policies.policy_version,
                title=clause.title,
                business_type=clause.business_type,
                content=clause.content,
                source_title=policies.source_title,
                source_location=source_location,
            )
        )

    return chunks


@dataclass(frozen=True)
class PolicyCandidateResult:
    """记录政策筛选状态及供排序使用的片段。

    Attributes:
        status: 筛选状态。READY 表示已找到可进入排序的条款。
        candidates: 按原文顺序保留的候选片段。其余状态返回空列表。
    """
    status: Literal[
        "READY",                        # 已就绪
        "POLICY_SOURCE_UNAVAILABLE",    # 策略来源不可用
        "POLICY_VERSION_CONFLICT",      # 策略版本冲突
        "NO_APPLICABLE_POLICY",         # 没有适用的策略
    ]
    candidates: list[PolicyChunk]


def select_policy_candidates(
    policies: PolicyFixture | None,
    *,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
    expected_policy_version: int | None = None,
) -> PolicyCandidateResult:
    """从当前政策快照中选出适用于本次售后的条款。

    Args:
        policies: 程序已加载并校验的政策快照。None 表示来源不可用。
        business_type: 会话中已确认的售后类型，用于筛选条款。
        expected_policy_version: 调用方要求核对的版本。None 表示使用当前快照版本。

    Returns:
        PolicyCandidateResult: 筛选状态及可交给下一步排序的候选片段。
    """
    # 检查本次检索是否有已加载的政策快照。缺少来源时结束筛选
    if policies is None:
        return PolicyCandidateResult(status="POLICY_SOURCE_UNAVAILABLE", candidates=[])

    # 调用方指定版本时，核对快照版本。版本冲突时停止使用这份资料
    if (
        expected_policy_version is not None
        and policies.policy_version != expected_policy_version
    ):
        return PolicyCandidateResult(status="POLICY_VERSION_CONFLICT", candidates=[])

    # 将条款转成带出处的片段，只留下与本次售后类型相同的条款
    candidates = [
        chunk
        for chunk in build_policy_chunks(policies)
        if chunk.business_type == business_type
    ]

    # 检查当前业务是否有可用条款。候选为空时结束本次检索
    if not candidates:
        return PolicyCandidateResult(status="NO_APPLICABLE_POLICY", candidates=[])

    # 将符合条件的片段交给下一步计算相关度
    return PolicyCandidateResult(status="READY", candidates=candidates)


def _tokenize_policy_text(text: str) -> list[str]:
    """把查询或政策文本转换成用于匹配的词。

    Args:
        text: 用户查询，或一条政策的标题和正文。

    Returns:
        list[str]: 按出现顺序排列的词。保留重复词，供统计条款词频。
    """
    # 统一字母大小写并用结巴分词。只保留由文字或数字组成的词
    return [
        word
        # casefold(): 将文本转换为小写形式，比 lower() 更彻底
        # jieba.lcut(...): 使用 jieba 进行中文分词，返回列表
        for word in jieba.lcut(text.casefold()) 
        # isalnum(): 只保留由字母或数字组成的词（包括汉字）
        if word.isalnum()
    ]


def rank_policy_candidates(
    query: str,
    candidates: list[PolicyChunk],
) -> list[PolicyChunk]:
    """用 BM25 对已通过业务和版本筛选的条款排序。

    Args:
        query: 本次要查找的政策问题。
        candidates: select_policy_candidates() 返回的候选条款。

    Returns:
        list[PolicyChunk]: 按相关度从高到低排列的命中条款。同分保留候选顺序。
            没有候选、有效查询词或命中时返回空列表。
    """
    # 检查是否有适用条款。没有候选时直接结束排序
    if not candidates:
        return []

    # 将查询转换成不重复的词，避免重复输入同一个词抬高分数
    # list: 转换为列表 | dict.fromkeys(...): 去重
    # query_terms = list(dict.fromkeys(_tokenize_policy_text(query)))
        # 对问题分词，保留原词供下面判断口语表达。
    query_words = _tokenize_policy_text(query)

    # 查询同时提到物流相关词和“没动静”时，补入政策中的“更新”作为匹配词
    shipping_words = {"包裹", "快递", "物流"}
    if "没动静" in query_words and shipping_words.intersection(query_words):
        query_words.append("更新")

    # 把简称“退”转换成“退货”。跳过两类政策共有的“申请”和“条件”
    normalized_words = [
        "退货" if word == "退" else word
        for word in query_words
        if word not in {"申请", "条件"}
    ]

    # 对转换后的查询词去重，避免相同的词重复加分
    query_terms = list(dict.fromkeys(normalized_words))

    # 查询只含空白或标点时，没有可匹配的词，直接返回空列表
    if not query_terms:
        return []

    # 对每条候选的标题和正文分词，统计各词在该条款中出现的次数
    document_counts = [
        Counter(_tokenize_policy_text(f"{chunk.title} {chunk.content}")) # 统计每个元素出现的次数
        for chunk in candidates
    ]

    # 计算候选条款的平均词数，供后续校正条款长度（长文档通常包含更多词，查询词也更容易重复出现。BM25 需要校正这种优势）
    document_count = len(candidates)
    average_length = sum(counts.total() for counts in document_counts) / document_count

    # 全部候选都没有有效词时结束排序，避免用零做除数
    if average_length == 0:
        return []

    # 计算每个查询词的权重。包含这个词的条款越少，它越能区分条款
    term_weights: dict[str, float] = {}
    for term in query_terms:
        document_frequency = sum(term in counts for counts in document_counts) # True/False 次数求和
        term_weights[term] = log1p(
            (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        # log1p(x) 相当于计算 log(1 + x)
        # 公式计算的是 BM25 的 IDF（逆文档频率）
        # “订单”在全部政策中出现，区分能力弱，权重低。“退货”只在一条政策中出现，区分能力强，权重高。

    # k1 控制重复词增加多少分。b 控制条款长度对得分的影响。
    k1 = 1.2
    b = 0.75

    # 保存分数和对应的原文片段，排序后可以直接返回条款和出处
    scored_chunks: list[tuple[float, PolicyChunk]] = []
    for chunk, counts in zip(candidates, document_counts, strict=True): # 将政策和它对应的词频统计配对
        # 校正条款长度，避免长条款仅凭词多就占优
        length_factor = k1 * (1 - b + b * counts.total() / average_length)

        # 累加查询词的分数。词每多出现一次，新增的分数会逐渐减少
        score = 0.0
        for term, weight in term_weights.items(): # weight: 当前查询词的 IDF 权重
            count = counts[term] # 获取当前查询词在这条政策中出现的次数
            score += weight * (count * (k1 + 1)) / (count + length_factor)
            # 词频贡献：出现次数越多，贡献越大，但增长会逐渐趋缓
            # 将所有查询词对这条政策的贡献累加，得到最终 BM25 分数

        # 检查条款是否命中查询词。只有正分条款进入结果
        if score > 0:
            scored_chunks.append((score, chunk))

    # 按分数从高到低排列。同分沿用候选原来的顺序
    scored_chunks.sort(key=itemgetter(0), reverse=True)
    return [chunk for _, chunk in scored_chunks]