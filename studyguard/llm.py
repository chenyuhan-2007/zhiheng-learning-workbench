from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import BASE_DIR, RUNTIME_DIR, ensure_directories


def _load_local_env() -> None:
    """Load optional project .env values without overriding OS variables."""
    candidates = [
        directory / ".env"
        for directory in (BASE_DIR, *list(BASE_DIR.parents)[:3])
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_local_env()


@dataclass
class LLMConfig:
    api_base: str
    api_key: str
    model: str
    timeout: int = 90
    use_cache: bool = True

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            api_base=os.getenv("LLM_API_BASE", "https://api.openai.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            timeout=int(os.getenv("LLM_TIMEOUT", "90")),
        )


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain text or a fenced code block."""
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {"value": value}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(cleaned[start : end + 1])
                return value if isinstance(value, dict) else {"value": value}
            except json.JSONDecodeError:
                pass
    return {"raw": cleaned}


def _knowledge_text(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("explanation")
        or candidate.get("key_sentence")
        or candidate.get("term")
        or ""
    ).strip()


def _char_bigrams(text: str) -> set[str]:
    value = re.sub(r"[\W_]+", "", str(text or "").lower())
    if len(value) < 2:
        return {value} if value else set()
    return {value[index : index + 2] for index in range(len(value) - 1)}


def _provenance_support(point_text: str, evidence: str) -> float:
    point = re.sub(r"[\W_]+", "", str(point_text or "").lower())
    source = re.sub(r"[\W_]+", "", str(evidence or "").lower())
    if not point or not source:
        return 0.0
    if point in source or source in point:
        return 1.0
    point_grams = _char_bigrams(point)
    source_grams = _char_bigrams(source)
    if not point_grams:
        return 0.0
    return len(point_grams & source_grams) / len(point_grams)


def _safe_knowledge_term(
    value: str,
    fallback: str,
    text: str = "",
    category: str = "",
) -> str:
    term = str(value or "").strip(" ：:，,。；;")
    fallback = str(fallback or "").strip(" ：:，,。；;")
    bad_prefixes = (
        "这",
        "这些",
        "那些",
        "它",
        "其",
        "该",
        "如果",
        "如图",
        "如下",
        "因为",
        "所以",
        "但是",
        "而且",
        "当",
        "用户可",
        "包括以下",
        "各个",
        "一个",
    )
    valid = (
        2 <= len(term) <= 20
        and not term.startswith(bad_prefixes)
        and not re.search(r"[，,。！？?!；;]", term)
        and not re.search(r"(?:会检查|可根据|中每个|中并|并采用)$", term)
        and not re.search(r"[a-z]{1,4}$", term)
    )
    if valid:
        return term
    source = str(text or "")
    lower = source.lower()
    if "单点故障" in source:
        return "Federation单点故障" if "federation" in lower else "单点故障"
    if "吞吐率" in source or "性能更高效" in source:
        return "多NameNode性能优势" if "namenode" in lower else "性能优势"
    if "影响很小" in source or "隔离性" in source:
        return "业务隔离性"
    if "block pool" in lower:
        return "Block Pool"
    if "secondary namenode" in lower:
        return "Secondary NameNode"
    if "挂载点" in source and "命名空间" in source:
        return "命名空间挂载管理"
    if "检查要创建的文件" in source or "检查目录树" in source:
        return "文件创建与权限检查"
    if "master/slave" in lower:
        return "Master/Slave架构"
    if "rpc" in lower:
        return "RPC通信机制"
    if "hdfs" in lower:
        return "HDFS相关机制"
    return fallback[:20] if fallback else "知识要点"


class LLMClient:
    """Minimal OpenAI-compatible chat client using only the standard library."""

    def __init__(self, config: LLMConfig, cache_path: Path | None = None):
        self.config = config
        self.cache_path = cache_path or (RUNTIME_DIR / "llm_cache.json")

    @property
    def configured(self) -> bool:
        return bool(self.config.api_key.strip() and self.config.model.strip())

    def _cache_key(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload = {
            "api_base": self.config.api_base.rstrip("/"),
            "model": self.config.model,
            "temperature": temperature,
            "messages": messages,
            "max_tokens": max_tokens,
            "response_format": response_format,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> str | None:
        if not self.config.use_cache or not self.cache_path.exists():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        value = data.get(key)
        return str(value) if value is not None else None

    def _write_cache(self, key: str, content: str) -> None:
        if not self.config.use_cache:
            return
        ensure_directories()
        data: dict[str, Any] = {}
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        data[key] = content
        self.cache_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        use_cache: bool | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        if not self.configured:
            raise RuntimeError(
                "尚未配置大模型API密钥。请在本页填写，或设置环境变量 LLM_API_KEY。"
            )
        key = self._cache_key(
            messages,
            temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        cache_allowed = self.config.use_cache if use_cache is None else use_cache
        if cache_allowed:
            cached = self._read_cache(key)
            if cached is not None:
                return cached

        url = self.config.api_base.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max(1, int(max_tokens))
        if response_format is not None:
            payload["response_format"] = response_format
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"大模型接口返回HTTP {exc.code}：{detail[:400]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接大模型接口：{exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError("大模型接口请求超时。") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"无法解析大模型响应：{body}") from exc
        content = str(content or "").strip()
        if cache_allowed:
            self._write_cache(key, content)
        return content

    def test_connection(self) -> str:
        return self.chat(
            [
                {
                    "role": "system",
                    "content": "你是接口连通性测试助手，只回复“连接正常”。",
                },
                {"role": "user", "content": "测试"},
            ],
            temperature=0,
            use_cache=False,
        )

    def judge_pair(self, textbook: str, note: str) -> dict[str, Any]:
        system_prompt = """你是一个严谨的学习资料校验助手。
请比较教材原句和笔记句子，判断二者表达的含义是否一致。

注意：
1. 换了说法但含义相同，应判为语义一致。
2. 否定词、比较符号、数字或单位、前提条件、结论方向等发生改变，导致含义不同，应判为疑似不一致。
3. 信息不足时不要武断，应在reason中说明。
4. 只返回JSON对象，不要输出Markdown代码块。

JSON格式：
{"label":0或1,"diff_type":"无或具体差异类型","confidence":0到1之间的小数,"reason":"简洁中文理由"}"""
        user_prompt = f"【教材原句】\n{textbook}\n\n【笔记句子】\n{note}"
        content = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        parsed = extract_json_object(content)
        try:
            label = int(parsed.get("label", 0))
        except (TypeError, ValueError):
            label = 1 if "不一致" in content and "一致" not in content.replace("不一致", "") else 0
        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))
        return {
            "label": 1 if label else 0,
            "diff_type": str(parsed.get("diff_type") or ("无" if not label else "待人工确认")),
            "confidence": round(confidence, 4),
            "reason": str(parsed.get("reason") or parsed.get("raw") or content),
            "raw": content,
        }

    def explain_difference(
        self,
        textbook: str,
        note: str,
        local_result: dict[str, Any],
    ) -> str:
        details = local_result.get("rule", {}).get("details", [])
        system_prompt = """你是学习助教。请根据已经计算出的差异依据，用容易理解的中文解释教材与笔记之间的语义关系。
要求：
1. 不得把“疑似不一致”说成已经确定的笔误。
2. 先说明两句话是否一致，再解释具体差在哪里。
3. 明确提醒可能是笔误、理解错误、简写、遗漏或OCR错误。
4. 回答控制在150字以内。"""
        user_prompt = json.dumps(
            {
                "教材原句": textbook,
                "笔记句子": note,
                "本地判断": {
                    "label": local_result.get("label"),
                    "diff_type": local_result.get("diff_type"),
                },
                "规则依据": details,
            },
            ensure_ascii=False,
            indent=2,
        )
        return self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

    def answer_with_context(
        self,
        question: str,
        context: str,
        *,
        external_context: str = "",
    ) -> str:
        system_prompt = """你是课程学习助手。请只根据提供的资料回答问题，并在关键结论后用【来源】标注依据。
如果资料不足，要明确说明“现有资料不足以确定”，不要自行编造教材结论。
外部联网资料只能作为补充，不得冒充教材或已确认知识点。"""
        sections = [f"【本地教材与知识资料】\n{context or '无'}"]
        if external_context:
            sections.append(f"【外部联网资料，仅供参考】\n{external_context}")
        sections.append(f"【用户问题】\n{question}")
        return self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n\n".join(sections)},
            ],
            temperature=0.2,
        )

    def choose_agent_tool(self, query: str) -> dict[str, Any]:
        system_prompt = """你是学习系统的工具路由器。请从以下工具中选择最适合处理用户请求的一个：
- search_materials：搜索教材、笔记资料
- search_knowledge：搜索已确认知识点
- list_wrongbook：查询错题本和薄弱知识点
- list_suspicious：查询待人工复核的疑似不一致内容
- generate_questions：根据已确认知识点生成练习题
- web_search：联网搜索外部补充资料
- answer：直接回答一般性问题

只返回JSON对象：
{"tool":"工具名","query":"检索词或空","qtype":"单项选择题/填空题/简答题或空","reason":"选择理由"}"""
        content = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ],
            temperature=0,
        )
        parsed = extract_json_object(content)
        allowed = {
            "search_materials",
            "search_knowledge",
            "list_wrongbook",
            "list_suspicious",
            "generate_questions",
            "web_search",
            "answer",
        }
        tool = str(parsed.get("tool") or "search_materials")
        if tool not in allowed:
            tool = "search_materials"
        return {
            "tool": tool,
            "query": str(parsed.get("query") or query),
            "qtype": str(parsed.get("qtype") or "单项选择题"),
            "reason": str(parsed.get("reason") or ""),
        }

    def summarize_knowledge_tree(
        self, candidates: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Optionally polish a rule+BGE knowledge tree with strict provenance.

        Every generated point must cite IDs that exist in the supplied
        candidates. Points with invalid/missing provenance are discarded.
        """
        allowed: dict[str, dict[str, Any]] = {}
        payload: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates, start=1):
            raw_source_ids = candidate.get("source_ids") or []
            if isinstance(raw_source_ids, str):
                try:
                    raw_source_ids = json.loads(raw_source_ids)
                except json.JSONDecodeError:
                    raw_source_ids = [raw_source_ids]
            source_id = (
                str(raw_source_ids[0])
                if raw_source_ids
                else str(candidate.get("id") or f"K{index:03d}")
            )
            allowed[source_id] = candidate
            payload.append(
                {
                    "source_id": source_id,
                    "term": str(candidate.get("term") or ""),
                    "explanation": _knowledge_text(candidate),
                    "category": str(candidate.get("category") or ""),
                    "importance": str(
                        candidate.get("importance") or "一般了解"
                    ),
                }
            )
        if not payload:
            return {"topics": [], "discarded_points": 0}
        system_prompt = """你是严谨的课程知识整理助手。
请对输入候选知识点进行去重、主题归并、标题命名和忠实摘要，不得补充输入中不存在的概念。
term必须是2到20字的简洁知识点名称，不能是截断句子、代词开头或“如图所示”等提示语。
严禁输出“因为hadoop内部”“用户可根据”“包括以下几个内容”“各个深色……”这类残句。
如果候选term不完整，必须依据text改写成完整概念名，例如：
- “多个NameNode分管一部分目录”→“HDFS Federation扩展性”
- “用户可根据需要将不同业务数据交由不同NameNode管理”→“业务隔离性”
- “Federation中每个namenode…”→“Secondary NameNode”
- “namenode/namespace存在单点故障”→“Federation单点故障”
text必须是完整、通顺的知识结论，只能基于对应source_ids的原文改写。
每个要点必须填写真实source_ids；找不到依据就不要输出该要点。
目录树要求：topic.title是章节/主题名，points是该主题下的具体知识卡片。
importance只能是“重点掌握”“一般了解”“基础内容”。
只返回JSON对象，不要Markdown代码块：
{"topics":[{"title":"主题","importance":"一般了解",
"summary":"主题摘要","points":[{"term":"简洁知识点名","text":"完整知识结论",
"source_ids":["K001"],"importance":"一般了解"}]}]}"""
        content = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, indent=2),
                },
            ],
            temperature=0.1,
        )
        parsed = extract_json_object(content)
        topics: list[dict[str, Any]] = []
        discarded = 0
        allowed_importance = {"重点掌握", "一般了解", "基础内容"}
        for topic in parsed.get("topics", []) or []:
            if not isinstance(topic, dict):
                continue
            points: list[dict[str, Any]] = []
            for point in topic.get("points", []) or []:
                if not isinstance(point, dict):
                    discarded += 1
                    continue
                cited = [
                    str(value)
                    for value in (point.get("source_ids") or [])
                    if str(value) in allowed
                ]
                text = str(point.get("text") or "").strip()
                if not text or not cited:
                    discarded += 1
                    continue
                evidence_text = "。".join(
                    _knowledge_text(allowed[source_id])
                    for source_id in cited
                )
                support = max(
                    _provenance_support(text, evidence_text),
                    _provenance_support(
                        f"{point.get('term', '')} {text}", evidence_text
                    ),
                )
                if support < 0.20:
                    discarded += 1
                    continue
                importance = str(point.get("importance") or "一般了解")
                if importance not in allowed_importance:
                    importance = "一般了解"
                points.append(
                    {
                        "term": _safe_knowledge_term(
                            str(point.get("term") or ""),
                            str(allowed[cited[0]].get("term") or ""),
                            text,
                            str(topic.get("title") or ""),
                        ),
                        "text": text,
                        "source_ids": cited,
                        "importance": importance,
                        "support_score": round(support, 4),
                        "evidence": [
                            {
                                "term": allowed[source_id].get("term"),
                                "key_sentence": allowed[source_id].get(
                                    "key_sentence"
                                ),
                            }
                            for source_id in cited
                        ],
                    }
                )
            if not points:
                continue
            importance = str(topic.get("importance") or "一般了解")
            if importance not in allowed_importance:
                importance = "一般了解"
            topics.append(
                {
                    "title": str(topic.get("title") or "知识主题"),
                    "importance": importance,
                    "summary": str(topic.get("summary") or "").strip(),
                    "points": points,
                }
            )
        return {"topics": topics, "discarded_points": discarded}


def web_search_tavily(query: str, api_key: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Optional internet search through Tavily. Returns cited external snippets."""
    if not api_key.strip():
        raise RuntimeError(
            "尚未配置联网搜索密钥。请设置 TAVILY_API_KEY，或在本页填写。"
        )
    payload = {
        "api_key": api_key.strip(),
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": False,
    }
    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"联网搜索失败，HTTP {exc.code}：{detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接联网搜索服务：{exc.reason}") from exc
    results: list[dict[str, Any]] = []
    for item in body.get("results", []):
        results.append(
            {
                "title": str(item.get("title") or "未命名结果"),
                "url": str(item.get("url") or ""),
                "content": str(item.get("content") or ""),
                "score": item.get("score"),
            }
        )
    return results
