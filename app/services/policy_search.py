from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol, TypeVar

import bm25s
import jieba

from app.data.loader import POLICIES_FILE, PROJECT_ROOT, PolicyFixture


POLICY_SEARCH_TOP_K = 3
BM25_K1 = 1.2
BM25_B = 0.75
BM25_METHOD = "lucene"
BM25_TOKENIZER_VERSION = "jieba-lcut-casefold-isalnum-v1"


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


def select_application_policy(
    policies: PolicyFixture | None,
    *,
    business_type: Literal["RETURN", "LOGISTICS_EXCEPTION"],
) -> PolicyCandidateResult:
    """办理方案按固定条款ID取依据，防止咨询排名改变正式办理依据。"""
    selection = select_policy_candidates(policies, business_type=business_type)
    if selection.status != "READY":
        return selection
    clause_id = {
        "RETURN": "return_001",
        "LOGISTICS_EXCEPTION": "logistics_001",
    }[business_type]
    candidates = [chunk for chunk in selection.candidates if chunk.policy_clause_id == clause_id]
    return PolicyCandidateResult(
        status="READY" if candidates else "NO_APPLICABLE_POLICY",
        candidates=candidates,
    )


class SearchableText(Protocol):
    @property
    def title(self) -> str: ...

    @property
    def content(self) -> str: ...


ChunkT = TypeVar("ChunkT", bound=SearchableText)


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


@lru_cache(maxsize=8)
def _get_bm25_index(
    snapshot: tuple[tuple[str | int | None, ...], ...],
    k1: float,
    b: float,
    method: str,
    tokenizer_version: str,
) -> bm25s.BM25 | None:
    """按有序候选快照缓存索引；版本及范围变化不能沿用旧快照。"""
    corpus_tokens = [
        _tokenize_policy_text(f"{row[0]} {row[1]}") for row in snapshot
    ]
    if not any(corpus_tokens):
        return None
    retriever = bm25s.BM25(k1=k1, b=b, method=method)
    retriever.index(corpus_tokens, show_progress=False)
    return retriever


def rank_policy_candidates(
    query: str,
    candidates: list[ChunkT],
) -> list[ChunkT]:
    """按 BM25 相关度返回全部正分条款，同分保留候选顺序。
    1. 用户问题 + 候选政策条款
    2. 查询分词.去除重复词  & 文档分词.保留真实词频
    3. 按候选快照复用 BM25 索引，首次使用时构建
    4. 按得分降序排序
    5. 过滤得分 ≤ 0 的条款
    6. 返回命中的政策条款
    
    Args:
        query: 本次要查找的政策问题。
        candidates: select_policy_candidates() 返回的候选条款。

    Returns:
        list[PolicyChunk]: 按相关度从高到低排列的命中条款。同分保留候选顺序。
            没有候选、有效查询词或命中时返回空列表。
    """
    if not candidates:
        return []

    # 利用字典的键不能重复的特性去重，同时保留原始顺序
    # 最后使用 list() 将字典的键转换为列表
    # 目的是避免用户重复输入同一个词，导致该词在 BM25 评分中的影响被放大
    query_terms = list(dict.fromkeys(_tokenize_policy_text(query)))
    if not query_terms:
        return []

    # 缓存不保存条款对象，命中后仍用当前快照返回原文和出处。
    # 保留顺序及元数据，避免内容、版本或业务范围变化后索引错位。
    snapshot = tuple(
        (chunk.title, chunk.content, *(
            getattr(chunk, name, None) for name in (
                "policy_clause_id", "business_type", "policy_version",
                "document_type", "document_version", "source_title", "source_location",
            )
        )) for chunk in candidates
    )
    retriever = _get_bm25_index(
        snapshot, BM25_K1, BM25_B, BM25_METHOD, BM25_TOKENIZER_VERSION,
    )
    if retriever is None:
        return []

    # 根据查询词，计算每个候选文档的 BM25 相关度得分
    scores = retriever.get_scores(query_terms)

    ranked = sorted(
        zip(candidates, scores, strict=True), 
        # 将每个候选条款与对应的得分配对 -> [(条款A, 2.8),(条款B, 0.0),(条款C, 1.6),(条款D, 2.1)]
        key=lambda item: item[1], # 指定按照元组的第二个元素（BM25 得分）排序
        reverse=True, # 降序排列，即得分从高到低
    )
    return [chunk for chunk, score in ranked if score > 0]
