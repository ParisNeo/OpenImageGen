
"""Unit tests for hallucinated native tool-call repair."""

from __future__ import annotations

import json

import pytest

from openimagegen.tool_call_repair import repair_hallucinated_tool_calls


def _openai_payload(name: str, arguments: dict) -> str:
    return json.dumps(
        {
            "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments)}}
            ]
        }
    )


def test_openai_tool_call_fenced_is_rewritten_to_execute_code_tag():
    text = f"Sure, running it:\n```json\n{_openai_payload('execute_code', {'lang': 'python', 'code': 'print(1)'})}\n```"
    result = repair_hallucinated_tool_calls(text)
    assert '<execute_code lang="python">' in result
    assert "print(1)" in result
    assert "</execute_code>" in result
    assert "tool_calls" not in result


def test_anthropic_tool_use_is_rewritten_to_read_files_tag():
    payload = {
        "content": [
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "t1", "name": "read_files",
             "input": {"paths": ["a.py", "b.py"]}},
        ]
    }
    result = repair_hallucinated_tool_calls(json.dumps(payload))
    assert "<read_files>" in result
    assert "a.py" in result and "b.py" in result


def test_bare_tool_call_object_without_fence_is_rewritten():
    bare = json.dumps({"tool": "list_personas", "args": {}})
    assert repair_hallucinated_tool_calls(bare) == "<list_personas />"


def test_xml_wrapped_tool_call_is_rewritten():
    inner = json.dumps({"name": "execute_code", "arguments": {"code": "echo hi", "lang": "bash"}})
    text = f"<tool_call>{inner}</tool_call>"
    result = repair_hallucinated_tool_calls(text)
    assert '<execute_code lang="bash">' in result
    assert "echo hi" in result


def test_unknown_tool_name_is_left_untouched():
    payload = json.dumps({"tool_calls": [{"function": {"name": "totally_unknown", "arguments": "{}"}}]})
    fence = f"```json\n{payload}\n```"
    assert repair_hallucinated_tool_calls(fence) == fence


def test_plain_prose_is_untouched():
    prose = "Here is how to run it:\n```python\nprint('hi')\n```\nDone."
    assert repair_hallucinated_tool_calls(prose) == prose


def test_empty_string_passthrough():
    assert repair_hallucinated_tool_calls("") == ""


def test_multiple_calls_are_rewritten_to_multiple_tags():
    payload = {
        "tool_calls": [
            {"function": {"name": "execute_code", "arguments": json.dumps({"code": "ls"})}},
            {"function": {"name": "read_files", "arguments": json.dumps({"path": "x.py"})}},
        ]
    }
    result = repair_hallucinated_tool_calls(f"```json\n{json.dumps(payload)}\n```")
    assert "<execute_code>" in result
    assert "<read_files>" in result


def test_custom_converter_extends_registry():
    class _Conv:
        @staticmethod
        def convert(args):
            return f"<my_tool>{args.get('v')}</my_tool>"

    payload = json.dumps({"tool_calls": [{"function": {"name": "my_tool", "arguments": json.dumps({"v": 7})}}]})
    result = repair_hallucinated_tool_calls(
        f"```json\n{payload}\n```",
        converters={"my_tool": _Conv.convert},
    )
    assert result == "<my_tool>7</my_tool>"
