import json
import unittest
from unittest.mock import patch

from studyguard.assistant import fallback_tool, run_learning_agent
from studyguard.llm import LLMClient, LLMConfig, extract_json_object


class FakeLLM(LLMClient):
    def __init__(self, responses):
        super().__init__(
            LLMConfig(
                api_base="https://example.invalid/v1",
                api_key="test-key",
                model="fake-model",
                use_cache=False,
            )
        )
        self.responses = list(responses)

    def chat(self, messages, temperature=0.1, use_cache=None):
        return self.responses.pop(0)


class LLMAssistantTest(unittest.TestCase):
    def test_extract_json_from_fenced_response(self):
        parsed = extract_json_object(
            '```json\n{"label": 1, "diff_type": "比较符号变化", "confidence": 0.9}\n```'
        )
        self.assertEqual(parsed["label"], 1)
        self.assertEqual(parsed["diff_type"], "比较符号变化")

    def test_judge_pair_parses_json(self):
        client = FakeLLM(
            [
                json.dumps(
                    {
                        "label": 1,
                        "diff_type": "比较符号变化",
                        "confidence": 0.93,
                        "reason": "教材是大于等于，笔记是大于。",
                    },
                    ensure_ascii=False,
                )
            ]
        )
        result = client.judge_pair("f(x)≥0", "f(x)>0")
        self.assertEqual(result["label"], 1)
        self.assertEqual(result["diff_type"], "比较符号变化")
        self.assertAlmostEqual(result["confidence"], 0.93)

    def test_fallback_router(self):
        self.assertEqual(fallback_tool("查看我的错题本")["tool"], "list_wrongbook")
        self.assertEqual(
            fallback_tool("生成一道填空题")["qtype"], "填空题"
        )
        self.assertEqual(
            fallback_tool("联网搜索二叉搜索树")["tool"], "web_search"
        )

    def test_agent_runs_without_llm(self):
        result = run_learning_agent("查看我的错题本", llm=None)
        self.assertEqual(result["routing"], "规则路由")
        self.assertEqual(result["plan"]["tool"], "list_wrongbook")
        self.assertIn("summary", result["tool_result"])

    def test_agent_llm_plan_and_answer(self):
        client = FakeLLM(
            [
                json.dumps(
                    {
                        "tool": "search_materials",
                        "query": "栈",
                        "qtype": "",
                        "reason": "需要搜索教材。",
                    },
                    ensure_ascii=False,
                ),
                "栈是后进先出的线性表。【来源：教材】",
            ]
        )
        result = run_learning_agent("栈是什么", llm=client)
        self.assertEqual(result["routing"], "大模型规划")
        self.assertEqual(result["plan"]["tool"], "search_materials")
        self.assertIn("后进先出", result["answer"])


if __name__ == "__main__":
    unittest.main()
