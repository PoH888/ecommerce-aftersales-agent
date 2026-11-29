"""检查混合检索结果，并运行相关回归和开发集评测。"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 直接从 IDE 运行脚本时，也能导入项目中的 app 和 scripts。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.loader import load_demo_data
from app.data.project_rules import load_project_rules
from app.services.consultation_search import select_consultation_candidates
from app.services.hybrid_search import (
    VECTOR_MIN_SCORE,
    rank_hybrid_candidates,
    rank_vector_candidates,
)
from app.services.policy_search import (
    POLICY_SEARCH_TOP_K,
    rank_policy_candidates,
)


def preview_retrieval() -> None:
    """打印典型问题在三种检索方式下的召回结果。

    Raises:
        RuntimeError: 候选条款未通过业务、来源或版本检查。
    """
    data = load_demo_data()
    rules = load_project_rules()
    cases = [
        ("RETURN", "签收一周内能退吗？"),
        ("LOGISTICS_EXCEPTION", "包裹三天没动静"),
        ("RETURN", "天文学"),
    ]

    for business_type, query in cases:
        selection = select_consultation_candidates(
            data.policies,
            rules,
            business_type=business_type,
        )
        if selection.status != "READY":
            raise RuntimeError(
                f"候选条款不可用：{selection.status}"
            )

        candidates = selection.candidates
        bm25_results = rank_policy_candidates(
            query, candidates
        )[:POLICY_SEARCH_TOP_K]
        vector_results = rank_vector_candidates(
            query,
            candidates,
            top_k=POLICY_SEARCH_TOP_K,
            min_score=VECTOR_MIN_SCORE,
        )
        hybrid_results = rank_hybrid_candidates(
            query, candidates
        )[:POLICY_SEARCH_TOP_K]

        print(f"\n问题：{query}")
        print("BM25：", [
            chunk.policy_clause_id
            for chunk in bm25_results
        ])
        print("向量：", [
            (chunk.policy_clause_id, round(score, 4))
            for chunk, score in vector_results
        ])
        print("混合：", [
            chunk.policy_clause_id
            for chunk in hybrid_results
        ])


def run_validation() -> None:
    """运行受影响的回归用例和当前开发集评测。

    Raises:
        subprocess.CalledProcessError: 回归或评测执行失败。
    """
    print("\n运行相关回归……", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "scripts/test_consultation_retrieval.py",
            "-k",
            (
                "real_tool_returns_verifiable_source_types or "
                "application_basis_never_uses_consultation_ranking or "
                "policy_guard_runs_before_workflow_loading"
            ),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("\n运行开发集评测……", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluate_policy_retrieval",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    preview_retrieval()
    run_validation()