"""核对项目语料草案的来源和兼容风险，不将草案接入运行时。"""

import ast
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from app.data.loader import PROJECT_ROOT, PolicyFixture


DRAFT_FILE = PROJECT_ROOT / "evaluation" / "rag_corpus_draft.json"
BUSINESS_TYPES = {"RETURN", "LOGISTICS_EXCEPTION"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_draft(draft: dict) -> dict:
    errors = []
    documents = draft["documents"]
    by_id = {document["id"]: document for document in documents}
    if draft["status"] != "DRAFT_NOT_ACTIVE":
        errors.append("草案不得标为已启用。")
    if len(by_id) != len(documents):
        errors.append("条款ID重复。")
    if len({document["content"].strip() for document in documents}) != len(documents):
        errors.append("不能通过重复正文增加候选。")
    if draft["scope"]["new_business_rules"]:
        errors.append("草案引入了尚未批准的新业务规则。")

    checked_quotes = []
    allowed_roots = {"app", "docs", "fixtures", "evaluation"}
    source_hashes = draft["basis"]["source_sha256"]
    for name, digest in source_hashes.items():
        path = (PROJECT_ROOT / name).resolve()
        if (
            not path.is_relative_to(PROJECT_ROOT.resolve())
            or Path(name).parts[0] not in allowed_roots
            or path.suffix not in {".py", ".md", ".json"}
        ):
            errors.append(f"来源超出项目资料范围：{name}")
        elif sha256(path) != digest:
            errors.append(f"来源指纹发生变化：{name}")

    for document in documents:
        applicable = document["business_types"]
        if not applicable or len(applicable) != len(set(applicable)) or not set(applicable) <= BUSINESS_TYPES:
            errors.append(f"适用类型无效：{document['id']}")
        if document["kind"] not in {"application_basis", "workflow_rule"}:
            errors.append(f"资料用途无效：{document['id']}")
        if not document["evidence"]:
            errors.append(f"缺少来源：{document['id']}")
        for evidence in document["evidence"]:
            name = evidence["path"]
            if name not in source_hashes:
                errors.append(f"引用未登记来源：{document['id']}/{name}")
                continue
            path = (PROJECT_ROOT / name).resolve()
            if not path.is_relative_to(PROJECT_ROOT.resolve()) or Path(name).parts[0] not in allowed_roots:
                errors.append(f"引用超出项目资料范围：{name}")
                continue
            text = path.read_text(encoding="utf-8")
            context = text
            first_line = 1
            if evidence["symbol"]:
                nodes = [
                    node for node in ast.walk(ast.parse(text))
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == evidence["symbol"]
                ]
                if len(nodes) != 1:
                    errors.append(f"来源函数不唯一或不存在：{name}/{evidence['symbol']}")
                    continue
                node = nodes[0]
                context = "".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
                first_line = node.lineno
            quote = evidence["quote"]
            offset = context.find(quote) if quote else -1
            if offset < 0:
                errors.append(f"原文证据不存在：{document['id']}/{name}/{evidence['symbol']}")
            else:
                checked_quotes.append({
                    "document_id": document["id"], "path": name,
                    "symbol": evidence["symbol"],
                    "line": first_line + context[:offset].count("\n"), "quote": quote,
                })

    current = json.loads((PROJECT_ROOT / "fixtures" / "policies.json").read_text(encoding="utf-8"))
    for clause in current["clauses"]:
        retained = by_id.get(clause["id"], {})
        if (
            retained.get("title") != clause["title"]
            or retained.get("content") != clause["content"]
            or retained.get("business_types") != [clause["business_type"]]
            or retained.get("kind") != "application_basis"
        ):
            errors.append(f"原办理条件未原样保留：{clause['id']}")
    if {document["id"] for document in documents if document["kind"] == "application_basis"} != {
        clause["id"] for clause in current["clauses"]
    }:
        errors.append("流程说明不得作为新增的申请资格依据。")

    cases = json.loads((PROJECT_ROOT / draft["basis"]["case_file"]).read_text(encoding="utf-8"))["cases"]
    review = draft["existing_case_review"]
    if set(review["keep_case_ids"]) != {case["id"] for case in cases} or review["changed_case_ids"]:
        errors.append("当前语料的金标复核必须保留全部原开发样本。")
    for example in draft["design_examples_only"]:
        for document_id in example["relevant_document_ids"]:
            if document_id not in by_id or example["business_type"] not in by_id[document_id]["business_types"]:
                errors.append(f"设计样例金标不存在或不适用：{example['id']}/{document_id}")

    baseline = json.loads((PROJECT_ROOT / draft["basis"]["baseline_report"]).read_text(encoding="utf-8"))
    baseline_unchanged = all(
        sha256(PROJECT_ROOT / name) == digest for name, digest in baseline["run"]["sha256"].items()
    )
    if not baseline_unchanged:
        errors.append("原基线对应的数据或运行代码发生变化。")

    try:
        PolicyFixture.model_validate({
            "data_version": current["data_version"], "policy_version": current["policy_version"],
            "source_title": "项目规则草案", "clauses": documents,
        })
        schema_compatible = True
    except ValidationError:
        schema_compatible = False

    return {
        "draft_version": draft["draft_version"],
        "evidence_checks_passed": not errors,
        "errors": errors,
        "document_count": len(documents),
        "application_basis_count": sum(document["kind"] == "application_basis" for document in documents),
        "workflow_rule_count": sum(document["kind"] == "workflow_rule" for document in documents),
        "candidate_counts_if_integrated": {
            business_type: sum(business_type in document["business_types"] for document in documents)
            for business_type in sorted(BUSINESS_TYPES)
        },
        "evidence_quote_count": len(checked_quotes),
        "reviewed_existing_case_count": len(cases),
        "baseline_source_fingerprints_unchanged": baseline_unchanged,
        "direct_replacement_compatible_with_current_loader": schema_compatible,
        "ranking_evaluation_ready_in_current_runtime": False,
        "new_retrieval_metrics_computed": False,
        "requires_user_review_and_scope_approval": True,
        "checked_quotes": checked_quotes,
        "limitations": [
            "原文存在、函数定位和指纹校验不证明改写内容完全正确，也不代替独立人工审核。",
            "候选数仅按草案的适用范围计算；当前生产检索仍为每类一个候选。",
            "四条多依据样例是公开设计素材，不能当作独立保留集。",
            "本轮没有修改正式政策、业务代码或旧开发集，也没有运行新的检索性能对比。",
        ],
    }


def main() -> int:
    draft = json.loads(DRAFT_FILE.read_text(encoding="utf-8"))
    report = validate_draft(draft)
    started_at = datetime.now(UTC)
    report["checked_at_utc"] = started_at.isoformat()
    report["draft_sha256"] = sha256(DRAFT_FILE)
    report_path = PROJECT_ROOT / "evaluation" / (
        f"rag_corpus_review_{started_at:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"
    )
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"checked_quotes", "limitations"}}, ensure_ascii=True, indent=2))
    print(f"Report: {report_path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0 if report["evidence_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
