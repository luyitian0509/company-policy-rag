"""制度条款检索适配层。

两种模式：
1. vector（默认关闭，环境变量 AUDIT_VECTOR=1 开启）：直接复用已上线 RAG 的
   `VectorStore.hybrid_search_with_rerank`（BM25 + 向量 + Rerank），source_filter 限定场景。
2. local（默认）：按章节切分制度 Markdown，用字符 bigram 倒排打分做轻量检索。
   目的是让整条审核链路在 Milvus / 向量模型不可用时依然可运行、可演示。
"""

import os
import re
from functools import lru_cache
from pathlib import Path

from base import logger

from audit_agent.rules import get_scene_spec

DOC_ROOT = Path(__file__).resolve().parent.parent / "rag_qa" / "data" / "company_docs"
_CLAUSE_CACHE: dict[str, list[dict]] = {}
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[A-Za-z0-9]{2,}")


def _tokens(text: str) -> set[str]:
    """中文按 bigram、英文数字按整词构造检索 token。"""
    tokens = {word.lower() for word in _ASCII_WORD.findall(text or "")}
    for run in _CJK_RUN.findall(text or ""):
        for index in range(len(run) - 1):
            tokens.add(run[index:index + 2])
    return tokens


@lru_cache(maxsize=8)
def _split_clauses(doc_path: str) -> tuple[dict, ...]:
    """按 `### 条款` 切分制度文件，并保留所属章节。"""
    path = Path(doc_path)
    if not path.exists():
        logger.warning(f"制度文件不存在: {doc_path}")
        return ()

    chapter = ""
    clauses: list[dict] = []
    current: dict | None = None

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            chapter = stripped[3:].strip()
            continue
        if stripped.startswith("### "):
            if current:
                clauses.append(current)
            heading = stripped[4:].strip()
            clause_id = heading.split(" ", 1)[0]
            current = {
                "clause_id": clause_id,
                "chapter": chapter,
                # 去掉标题里的编号前缀，避免报告里出现 "3.1 3.1 标准流程"
                "heading": heading[len(clause_id):].strip() or heading,
                "lines": [],
            }
            continue
        if current is not None and stripped:
            current["lines"].append(stripped)
    if current:
        clauses.append(current)

    result = []
    for clause in clauses:
        text = "\n".join(clause.pop("lines"))
        result.append({
            **clause,
            "text": text,
            "tokens": _tokens(clause["heading"] + " " + text),
        })
    return tuple(result)


def _local_search(scene: str, query: str, top_k: int) -> list[dict]:
    spec = get_scene_spec(scene)
    doc_path = str(DOC_ROOT / spec.doc_dir / spec.doc_file)
    clauses = _split_clauses(doc_path)
    if not clauses:
        return []

    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    scored = []
    for clause in clauses:
        overlap = query_tokens & clause["tokens"]
        if not overlap:
            continue
        # 命中 token 数 / 查询长度平方根，抑制长条款的天然优势
        score = len(overlap) / (len(query_tokens) ** 0.5)
        scored.append((score, clause))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, clause in scored[:top_k]:
        results.append({
            "clause_id": clause["clause_id"],
            "chapter": clause["chapter"],
            "heading": clause["heading"],
            "text": clause["text"],
            "source_file": spec.doc_file,
            "engine": "local_bigram",
            "score": round(score, 3),
        })
    return results


def _vector_search(scene: str, query: str, top_k: int) -> list[dict]:
    # 延迟导入：避免未启用向量检索时加载 torch / pymilvus
    from rag_qa.core.vector_store import VectorStore

    store = VectorStore()
    docs = store.hybrid_search_with_rerank(query, k=top_k, source_filter=scene)
    results = []
    for doc in docs:
        metadata = doc.metadata or {}
        results.append({
            "clause_id": str(metadata.get("parent_id", ""))[:16],
            "chapter": "",
            "heading": metadata.get("source", scene),
            "text": metadata.get("parent_content") or doc.page_content,
            "source_file": metadata.get("source", scene),
            "engine": "vector_hybrid+rerank",
            "score": 0.0,
        })
    return results


def search_clauses(scene: str, query: str, top_k: int = 4) -> tuple[list[dict], str]:
    """返回（条款列表, 实际使用的检索引擎标识）。向量检索失败时自动降级，不抛异常。"""
    if os.getenv("AUDIT_VECTOR", "0") == "1":
        try:
            clauses = _vector_search(scene, query, top_k)
            if clauses:
                return clauses, "vector_hybrid+rerank"
            logger.warning("向量检索无结果，降级为本地条款检索")
        except Exception:
            logger.exception("向量检索不可用，降级为本地条款检索（不影响审核流程）")

    return _local_search(scene, query, top_k), "local_bigram"


def build_query(scene: str, fields: dict, dimension_keywords: str = "") -> str:
    """检索 Agent 的查询构造：场景 + 费用类型 + 维度关键词扩展。"""
    spec = get_scene_spec(scene)
    parts = [spec.label, str(fields.get("category") or ""), dimension_keywords]
    return " ".join(part for part in parts if part)
