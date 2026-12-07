"""为咨询知识提供本地向量检索和 RRF 排序融合。"""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import numpy as np
from fastembed import TextEmbedding
from numpy.typing import NDArray

from app.agent.telemetry import start_agent_span
from app.data.loader import PROJECT_ROOT
from app.services.consultation_search import ConsultationChunk
from app.services.policy_search import rank_policy_candidates


EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_REVISION = "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"
EMBEDDING_MODEL_PATH = (
    PROJECT_ROOT / ".cache" / "fastembed" / "models--Qdrant--bge-small-zh-v1.5"
    / "snapshots" / EMBEDDING_REVISION
)
EMBEDDING_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
RECALL_TOP_K = 10
RRF_K = 60
# 仅依据40题开发集的固定参数网格选择；不保证能拒绝所有无答案问题。
VECTOR_MIN_SCORE: float | None = 0.55


@dataclass(frozen=True)
class RetrievalConfig:
    recall_top_k: int | None = RECALL_TOP_K
    rrf_k: int = RRF_K
    vector_min_score: float | None = VECTOR_MIN_SCORE
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    final_top_k: int = 3
    candidate_min_score: float | None = None

    def __post_init__(self) -> None:
        if (self.recall_top_k is not None and self.recall_top_k < 1) or self.rrf_k < 1:
            raise ValueError("召回数量和RRF常数必须大于0。")
        if self.final_top_k not in (3, 5):
            raise ValueError("最终返回数量只支持3或5。")
        if any(not isfinite(weight) or weight <= 0 for weight in (self.bm25_weight, self.vector_weight)):
            raise ValueError("检索权重必须是有限正数。")
        if self.vector_min_score is not None and not -1 <= self.vector_min_score <= 1:
            raise ValueError("向量阈值必须位于[-1, 1]。")
        if self.candidate_min_score is not None and not -1 <= self.candidate_min_score <= 1:
            raise ValueError("候选相关性阈值必须位于[-1, 1]。")


class VectorSearchError(RuntimeError):
    """表示模型加载或向量计算失败。"""


@lru_cache(maxsize=1) # 缓存装饰器，用于缓存函数的返回结果
def _get_embedding_model(model_name: str) -> TextEmbedding:
    """加载并复用当前进程中的 Embedding 模型。

    Args:
        model_name: FastEmbed 支持的模型名称。

    Returns:
        可复用的文本向量模型。首次使用时可能下载模型文件。
    """
    return TextEmbedding(
        model_name=model_name,
        cache_dir=str(PROJECT_ROOT / ".cache" / "fastembed"),
        providers=["CPUExecutionProvider"],
        # 固定实际文件，避免可变的远端main引用悄悄改变正式实验模型。
        specific_model_path=str(EMBEDDING_MODEL_PATH),
        local_files_only=True,
    )

def _normalize_rows(
    vectors: NDArray[np.float32],
) -> NDArray[np.float32]:
    """将二维矩阵中的每一行归一化为单位向量。

    Args:
        vectors: 形状为“文本数量 x 向量维度”的浮点矩阵。

    Returns:
        行顺序不变、每行长度为 1 的向量矩阵。

    Raises:
        ValueError: 存在零向量或非有限数值。
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Embedding 包含无效向量。")
    return vectors / norms
"""
是利用 NumPy 的广播机制（Broadcasting），将每一行向量除以其对应的长度，实现向量归一化。
假设：
vectors = np.array([
    [3, 4],
    [5, 12]
])
norms = np.array([
    [5],
    [13]
])
执行 vectors / norms：
[
    [3 / 5, 4 / 5],
    [5 / 13, 12 / 13]
]
"""

@lru_cache(maxsize=8)
def _get_document_vectors(
    model_name: str,
    texts: tuple[str, ...],
) -> NDArray[np.float32]:
    """生成并缓存一组知识文本的归一化向量。

    Args:
        model_name: 生成向量时使用的模型名称。
        texts: 按候选顺序排列的“标题 + 正文”文本。

    Returns:
        每行对应一条输入文本的归一化向量矩阵。
    """
    model = _get_embedding_model(model_name)
    vectors = np.stack(
        list(model.passage_embed(texts))
    ).astype(np.float32)
    return _normalize_rows(vectors)
"""
passage_embed(texts)：将每条知识文本转换为向量。
list()：将生成器转换为列表。
np.stack()：将多个向量堆叠成二维矩阵。
astype(np.float32)：统一数据类型，减少内存占用。
"""

def rank_vector_candidates(
    query: str,
    candidates: list[ConsultationChunk],
    *,
    top_k: int = RECALL_TOP_K,
    min_score: float | None = None,
) -> list[tuple[ConsultationChunk, float]]:
    """按余弦相似度召回候选条款。

    Args:
        query: 用户的原始检索问题。
        candidates: 已经过业务类型、来源和版本校验的候选条款。
        top_k: 最多召回的条款数量。
        min_score: 最低余弦相似度；None 表示不进行阈值过滤。

    Returns:
        按相似度降序排列的“条款、分数”列表。同分保留候选顺序；
        查询没有文字或数字，或候选为空时返回空列表。
        由 (知识条款, 相似度分数) 元组组成的列表。

    Raises:
        ValueError: top_k 小于 1，或 min_score 不在 [-1, 1] 内。
        VectorSearchError: 模型加载或向量计算失败。
    """
    if top_k < 1:
        raise ValueError("top_k 必须大于 0。")
    if min_score is not None and not -1 <= min_score <= 1:
        raise ValueError("min_score 必须位于 [-1, 1]。")

    query = query.strip()
    if not candidates or not any(char.isalnum() for char in query):
        return []

    # 遍历所有候选条款，将标题和正文拼接成字符串，再组成元组
    texts = tuple(
        f"{chunk.title} {chunk.content}"
        for chunk in candidates
    )
    try:
        # 调用之前定义的两个带缓存的函数，分别获取：已归一化的知识文本向量矩阵、Embedding 模型实例
        document_vectors = _get_document_vectors( # 文档向量
            EMBEDDING_MODEL, texts # 使用 BGE 模型，将每条知识的标题和正文转换为一个 512 维向量
        )
        model = _get_embedding_model(EMBEDDING_MODEL)

        # BGE 的检索提示只加在问题上，知识正文不添加。
        query_vector = np.asarray( # 使用同一个 BGE 模型，将用户的问题转换为一个 512 维向量（NumPy 数组）
            next( # 取出第一个向量
                model.query_embed( # 生成查询向量的迭代器
                    EMBEDDING_QUERY_PREFIX + query
                )
            ),
            dtype=np.float32, # 指定浮点数类型
        ).reshape(1, -1) # 转换为一行的二维矩阵，列数自动推断
        query_vector = _normalize_rows(query_vector)[0] # 先对查询向量进行归一化，再通过 [0] 取出矩阵的第一行，恢复为一维向量

        # 通过向量点积计算余弦相似度，判断用户问题与每条知识在语义上有多相似
        scores = document_vectors @ query_vector # Python 的矩阵乘法运算符
    except Exception as error:
        # 推理故障与“没有相关知识”含义不同，不能吞掉异常返回空列表
        raise VectorSearchError(
            "模型加载或向量计算失败。"
        ) from error

    indices = np.argsort(-scores, kind="stable")[:top_k] # 降序排序
    return [
        (candidates[int(index)], float(scores[index]))
        for index in indices
        if min_score is None or scores[index] >= min_score
    ]

def reciprocal_rank_fusion(
    candidates: list[ConsultationChunk],
    rankings: list[list[ConsultationChunk]],
    *,
    rank_constant: int = RRF_K,
    weights: tuple[float, ...] | None = None,
) -> list[ConsultationChunk]:
    """按条款编号融合多路排名。

    Args:
        candidates: 原始候选集合，用于保留原文、元数据和同分顺序。
        rankings: 各路从高到低排列的结果，条款须来自 candidates。
        rank_constant: RRF 平滑常数；数值越大，排名间差距越小。

    Returns:
        至少被一路召回的条款，按 RRF 分数降序排列。
        同分保留原始候选顺序。

    Raises:
        ValueError: rank_constant 小于 1。
    """
    if rank_constant < 1:
        raise ValueError("rank_constant 必须大于 0。")
    weights = weights if weights is not None else (1.0,) * len(rankings)
    if len(weights) != len(rankings) or any(not isfinite(w) or w <= 0 for w in weights):
        raise ValueError("每路排名必须对应一个有限正权重。")

    scores: dict[str, float] = {} # 初始化分数字典
    for ranking, weight in zip(rankings, weights, strict=True):
        seen_ids: set[str] = set()
        for rank, chunk in enumerate(ranking, start=1):
            clause_id = chunk.policy_clause_id

            # 同一路重复出现的条款不能获得额外加分
            if clause_id in seen_ids:
                continue
            seen_ids.add(clause_id)

            scores[clause_id] = scores.get(clause_id, 0.0) + (
                weight / (rank_constant + rank)
            )

    # 从原始候选集合中取出至少被一路检索召回的条款，同时保留原始条款对象及其元数据。没有获得 RRF 分数的条款直接排除
    recalled = [
        chunk for chunk in candidates
        if chunk.policy_clause_id in scores
    ]
    # 根据融合分数排序
    return sorted(
        recalled,
        key=lambda chunk: scores[chunk.policy_clause_id],
        reverse=True,
    )

def rank_hybrid_candidates(
    query: str,
    candidates: list[ConsultationChunk],
    *,
    vector_min_score: float | None = VECTOR_MIN_SCORE,
    recall_top_k: int | None = RECALL_TOP_K,
    rank_constant: int = RRF_K,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    candidate_min_score: float | None = None,
) -> list[ConsultationChunk]:
    """通过 BM25、向量召回和 RRF 返回混合排序结果。

    Args:
        query: 用户的原始检索问题。
        candidates: 两路检索共用的已校验候选条款。
        vector_min_score: 向量召回的最低相似度；None 表示不设阈值。

    Returns:
        两路各召回至多 RECALL_TOP_K 条后融合的结果。
        最终返回数量由调用方截取。

    Raises:
        ValueError: vector_min_score 不在 [-1, 1] 内。
        VectorSearchError: 向量检索不可用。
    """
    RetrievalConfig(recall_top_k, rank_constant, vector_min_score, bm25_weight, vector_weight,
                    candidate_min_score=candidate_min_score)
    if not candidates or not any(char.isalnum() for char in query):
        return []

    depth = recall_top_k if recall_top_k is not None else len(candidates)
    with start_agent_span("rag.bm25"):
        bm25_ranking = rank_policy_candidates(
            query, candidates
        )[:depth]

    with start_agent_span("rag.vector"):
        vector_hits = rank_vector_candidates(
            query,
            candidates,
            top_k=len(candidates) if candidate_min_score is not None else depth,
            min_score=None if candidate_min_score is not None else vector_min_score,
        )
    vector_ranking = [
        chunk for chunk, score in vector_hits[:depth]
        if vector_min_score is None or score >= vector_min_score
    ]
    if candidate_min_score is not None:
        # 这是候选相关性过滤，只在开发对照中评估，不作为答案充分性判断。
        eligible = {chunk.policy_clause_id for chunk, score in vector_hits if score >= candidate_min_score}
        bm25_ranking = [chunk for chunk in bm25_ranking if chunk.policy_clause_id in eligible]
        vector_ranking = [chunk for chunk in vector_ranking if chunk.policy_clause_id in eligible]

    with start_agent_span("rag.rrf"):
        return reciprocal_rank_fusion(
            candidates,
            [bm25_ranking, vector_ranking],
            rank_constant=rank_constant,
            weights=(bm25_weight, vector_weight),
        )
