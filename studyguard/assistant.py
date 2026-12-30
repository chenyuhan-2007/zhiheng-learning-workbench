from __future__ import annotations

import re
from typing import Any

from . import db
from .knowledge import split_sentences
from .llm import LLMClient, web_search_tavily
from .questions import generate_questions, knowledge_summary
from .semantic import ngram_jaccard


def _score(query: str, text: str) -> float:
    if not query.strip() or not text.strip():
        return 0.0
    jaccard = ngram_jaccard(query, text, n=2)
    query_terms = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,}", query.lower()))
    text_lower = text.lower()
    overlap = sum(1 for term in query_terms if term in text_lower)
    return jaccard + overlap * 0.12


def search_local_materials(
    query: str, top_k: int = 5, subject_id: int | None = None
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for material in db.list_materials(subject_id=subject_id):
        for sentence in split_sentences(material["content"]):
            candidates.append(
                {
                    "title": material["title"],
                    "kind": material["kind"],
                    "material_id": material["id"],
                    "text": sentence,
                    "score": round(_score(query, sentence), 4),
                }
            )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def search_confirmed_knowledge(
    query: str, top_k: int = 5, subject_id: int | None = None
) -> list[dict[str, Any]]:
    items = db.list_knowledge("已确认", subject_id=subject_id)
    for item in items:
        item["score"] = round(
            _score(
                query,
                " ".join(
                    [
                        str(item.get("term") or ""),
                        str(item.get("explanation") or ""),
                        str(item.get("key_sentence") or ""),
                    ]
                ),
            ),
            4,
        )
    items.sort(key=lambda item: item["score"], reverse=True)
    return items[:top_k]


def build_context(
    query: str,
    *,
    include_materials: bool = True,
    include_knowledge: bool = True,
    subject_id: int | None = None,
) -> str:
    sections: list[str] = []
    if include_materials:
        materials = search_local_materials(query, top_k=4, subject_id=subject_id)
        if materials:
            sections.append("教材与笔记命中片段：")
            for idx, item in enumerate(materials, start=1):
                sections.append(
                    f"[{idx}] 《{item['title']}》/{item['kind']}：{item['text']}"
                )
    if include_knowledge:
        knowledge = search_confirmed_knowledge(
            query, top_k=4, subject_id=subject_id
        )
        if knowledge:
            sections.append("已确认知识点：")
            for idx, item in enumerate(knowledge, start=1):
                sections.append(
                    f"[K{idx}] {item['term']}：{item['explanation']}；原句：{item['key_sentence']}"
                )
    return "\n".join(sections)


def fallback_tool(query: str) -> dict[str, Any]:
    if re.search(r"错题|薄弱|做错", query):
        tool = "list_wrongbook"
    elif re.search(r"疑似|不一致|复核|检查笔记", query):
        tool = "list_suspicious"
    elif re.search(r"出题|生成题|练习|考我", query):
        tool = "generate_questions"
    elif re.search(r"联网|网上|搜索网页|最新资料", query):
        tool = "web_search"
    elif re.search(r"已确认|知识点|术语", query):
        tool = "search_knowledge"
    else:
        tool = "search_materials"
    qtype = "单项选择题"
    if "填空" in query:
        qtype = "填空题"
    elif "简答" in query:
        qtype = "简答题"
    return {
        "tool": tool,
        "query": query,
        "qtype": qtype,
        "reason": "未启用大模型路由，根据关键词选择本地工具。",
    }


def _tool_generate_questions(
    query: str,
    qtype: str,
    variant: int = 1,
    subject_id: int | None = None,
) -> dict[str, Any]:
    candidates = search_confirmed_knowledge(
        query, top_k=3, subject_id=subject_id
    )
    if not candidates:
        return {
            "summary": "没有找到已确认知识点，不能自动出题。",
            "items": [],
            "sources": [],
        }
    chosen = candidates[0]
    if qtype not in {"单项选择题", "填空题", "简答题"}:
        qtype = "单项选择题"
    pool = [
        knowledge_summary(item)
        for item in db.list_knowledge(subject_id=subject_id)
        if item["id"] != chosen["id"]
        and (
            not chosen.get("category")
            or item.get("category") == chosen.get("category")
        )
    ][:10]
    questions = generate_questions(chosen, [qtype], pool, variant=variant)
    return {
        "summary": f"已根据已确认知识点“{chosen['term']}”生成{len(questions)}道{qtype}。",
        "items": questions,
        "sources": [
            {
                "type": "已确认知识点",
                "title": chosen["term"],
                "url": "",
                "text": chosen["key_sentence"],
            }
        ],
    }


def execute_tool(
    plan: dict[str, Any],
    *,
    tavily_api_key: str = "",
    variant: int = 1,
    subject_id: int | None = None,
) -> dict[str, Any]:
    tool = plan.get("tool", "search_materials")
    query = str(plan.get("query") or "")
    qtype = str(plan.get("qtype") or "单项选择题")
    if tool == "search_materials":
        items = search_local_materials(query, top_k=5, subject_id=subject_id)
        return {
            "summary": f"在本地教材与笔记中找到 {len(items)} 条相关内容。",
            "items": items,
            "sources": [
                {
                    "type": item["kind"],
                    "title": item["title"],
                    "url": "",
                    "text": item["text"],
                }
                for item in items
            ],
        }
    if tool == "search_knowledge":
        items = search_confirmed_knowledge(
            query, top_k=5, subject_id=subject_id
        )
        return {
            "summary": f"找到 {len(items)} 条已确认知识点。",
            "items": items,
            "sources": [
                {
                    "type": "已确认知识点",
                    "title": item["term"],
                    "url": "",
                    "text": item["key_sentence"],
                }
                for item in items
            ],
        }
    if tool == "list_wrongbook":
        items = db.list_wrongbook(subject_id=subject_id)[:8]
        return {
            "summary": f"错题本中有 {len(items)} 道当前未掌握的错题。",
            "items": items,
            "sources": [
                {
                    "type": "错题本",
                    "title": str(item["source"] or "题库"),
                    "url": "",
                    "text": item["stem"],
                }
                for item in items
            ],
        }
    if tool == "list_suspicious":
        items = [
            item
            for item in db.list_checks(subject_id=subject_id)
            if item["label"] == 1
        ][:8]
        return {
            "summary": f"当前有 {len(items)} 条疑似不一致记录。",
            "items": items,
            "sources": [
                {
                    "type": "疑似不一致",
                    "title": item["diff_type"],
                    "url": "",
                    "text": f"笔记：{item['note']}；教材：{item['textbook']}",
                }
                for item in items
            ],
        }
    if tool == "generate_questions":
        return _tool_generate_questions(
            query, qtype, variant, subject_id=subject_id
        )
    if tool == "web_search":
        items = web_search_tavily(query, tavily_api_key, max_results=5)
        return {
            "summary": f"联网搜索返回 {len(items)} 条外部资料，仅供补充参考。",
            "items": items,
            "sources": [
                {
                    "type": "外部联网资料",
                    "title": item["title"],
                    "url": item["url"],
                    "text": item["content"],
                }
                for item in items
            ],
        }
    return {
        "summary": "未执行系统工具，可直接根据现有对话回答。",
        "items": [],
        "sources": [],
    }


def sources_to_text(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "无外部资料。"
    lines: list[str] = []
    for source in sources:
        title = source.get("title") or "未命名资料"
        text = source.get("text") or ""
        url = source.get("url") or ""
        url_text = f"（{url}）" if url else ""
        lines.append(f"- [{source.get('type', '来源')}] {title}{url_text}：{text}")
    return "\n".join(lines)


def run_learning_agent(
    query: str,
    llm: LLMClient | None = None,
    tavily_api_key: str = "",
    subject_id: int | None = None,
) -> dict[str, Any]:
    if llm is not None and llm.configured:
        plan = llm.choose_agent_tool(query)
        routing = "大模型规划"
    else:
        plan = fallback_tool(query)
        routing = "规则路由"
    try:
        tool_result = execute_tool(
            plan,
            tavily_api_key=tavily_api_key,
            subject_id=subject_id,
        )
        tool_error = ""
    except Exception as exc:
        tool_result = {
            "summary": f"工具调用失败：{exc}",
            "items": [],
            "sources": [],
        }
        tool_error = str(exc)

    answer = ""
    if llm is not None and llm.configured and not tool_error:
        context = sources_to_text(tool_result.get("sources", []))
        external = ""
        if plan.get("tool") == "web_search":
            external = context
            context = build_context(query, subject_id=subject_id)
        answer = llm.answer_with_context(
            query,
            context,
            external_context=external,
        )
    return {
        "routing": routing,
        "plan": plan,
        "tool_result": tool_result,
        "answer": answer,
    }


def answer_learning_question(
    question: str,
    llm: LLMClient | None = None,
    tavily_api_key: str = "",
    use_web: bool = False,
    subject_id: int | None = None,
) -> dict[str, Any]:
    context = build_context(question, subject_id=subject_id)
    external_results: list[dict[str, Any]] = []
    external_context = ""
    web_error = ""
    if use_web:
        try:
            external_results = web_search_tavily(question, tavily_api_key)
            external_context = "\n".join(
                f"- {item['title']}（{item['url']}）：{item['content']}"
                for item in external_results
            )
        except Exception as exc:
            web_error = str(exc)
    if llm is not None and llm.configured:
        answer = llm.answer_with_context(
            question,
            context,
            external_context=external_context,
        )
    else:
        answer = (
            "当前未配置大模型，因此只展示本地检索证据，不生成自由回答。\n\n"
            + (context or "本地资料中没有检索到相关内容。")
        )
    return {
        "answer": answer,
        "local_context": context,
        "external_results": external_results,
        "web_error": web_error,
    }
