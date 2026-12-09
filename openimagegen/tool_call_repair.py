
"""
@file        tool_call_repair.py
@author      ParisNeo
@description Rewrite hallucinated native tool-calls back into tag-based XML.

Some models occasionally emit OpenAI-style ``tool_calls`` JSON (or Anthropic
``tool_use`` / bare ``function_call`` blocks) even when the system prompt
explicitly tells them to use our tag-based tools such as
``<execute_code lang="python">...</execute_code>``. Left untouched, that output
is inert text the dispatcher never sees, so the model silently believes the
action succeeded while nothing ran. This module detects those calls and
rewrites them into the equivalent XML tag, so downstream tag dispatch keeps
working instead of blocking or scolding the model.

XML tag literals are assembled from parts (``_LT`` / ``_GT``) so this source
file never contains a raw tag sequence that an external parser could mistake
for markup.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterator, Mapping

Converter = Callable[[Mapping[str, Any]], "str | None"]

# Angle brackets kept as constants so XML tag literals in this module are built
# from parts and never appear as raw markup in the source text.
_LT = "<"
_GT = ">"

# Fenced code blocks with an optional language label (json / tool / tool_call).
_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)
# Wrapped native calls: <tool_call>...</tool_call> or <function_call>...</function_call>.
_XML_CALL = re.compile(
    r"<(?:tool_call|function_call)>\s*(.*?)\s*</(?:tool_call|function_call)>",
    re.DOTALL | re.IGNORECASE,
)

_TAG_TOOLS: dict[str, Converter] = {}


def _register(*names: str) -> Callable[[Converter], Converter]:
    def decorator(func: Converter) -> Converter:
        for name in names:
            _TAG_TOOLS[name] = func
        return func
    return decorator


def _escape_attr(value: Any) -> str:
    """Escape a value for safe embedding inside a double-quoted XML attribute."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _str_or(args: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        candidate = args.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


@_register("execute_code", "run_python", "run_shell", "run_script")
def _convert_execute_code(args: Mapping[str, Any]) -> str | None:
    code = _str_or(args, "code", "script", "command", "cmd", "source")
    if not code:
        return None
    lang = _str_or(args, "lang", "language", "shell")
    open_tag = _LT + "execute_code"
    if lang:
        open_tag += ' lang="' + _escape_attr(lang) + '"'
    close_tag = _LT + "/" + "execute_code" + _GT
    return f"{open_tag}{_GT}\n{code}\n{close_tag}"


@_register("read_files", "read_file")
def _convert_read_files(args: Mapping[str, Any]) -> str | None:
    paths = args.get("paths") or args.get("files") or args.get("path")
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list):
        return None
    clean = "\n".join(str(p) for p in paths if str(p).strip())
    if not clean:
        return None
    open_tag = _LT + "read_files" + _GT
    close_tag = _LT + "/" + "read_files" + _GT
    return f"{open_tag}\n{clean}\n{close_tag}"


@_register("write_files", "write_file")
def _convert_write_files(args: Mapping[str, Any]) -> str | None:
    path = _str_or(args, "path", "file", "filename")
    content = args.get("content")
    if content is None:
        content = args.get("text") or args.get("body")
    if not path or content is None:
        return None
    open_tag = (
        _LT + "file " + 'path="' + _escape_attr(path) + '" ' + 'action="write"' + _GT
    )
    close_tag = _LT + "/" + "file" + _GT
    return f"{open_tag}\n{content}\n{close_tag}"


@_register("list_personas")
def _convert_list_personas(_args: Mapping[str, Any]) -> str | None:
    return _LT + "list_personas /" + _GT


@_register("spawn_subagent")
def _convert_spawn_subagent(args: Mapping[str, Any]) -> str | None:
    persona = _str_or(args, "persona", "agent", "name")
    if not persona:
        return None
    body = _str_or(args, "task", "body", "prompt", "instruction")
    attrs = ['persona="' + _escape_attr(persona) + '"']
    name = args.get("name")
    if isinstance(name, str) and name.strip() and name != persona:
        attrs.append('name="' + _escape_attr(name) + '"')
    max_rounds = args.get("max_rounds")
    if isinstance(max_rounds, (int, float)) and not isinstance(max_rounds, bool):
        attrs.append('max_rounds="' + str(int(max_rounds)) + '"')
    open_tag = _LT + "spawn_subagent " + " ".join(attrs) + _GT
    close_tag = _LT + "/" + "spawn_subagent" + _GT
    return f"{open_tag}\n{body}\n{close_tag}"


def _iter_calls(payload: Any) -> Iterator[Mapping[str, Any]]:
    """Yield every call-shaped mapping (OpenAI ``tool_calls``, Anthropic ``tool_use``, bare)."""
    if isinstance(payload, Mapping):
        tool_calls = payload.get("tool_calls")
        if isinstance(tool_calls, list):
            yield from (c for c in tool_calls if isinstance(c, Mapping))
            return
        content = payload.get("content")
        if isinstance(content, list):
            yielded = False
            for item in content:
                if isinstance(item, Mapping) and item.get("type") in {"tool_use", "tool_call"}:
                    yield dict(item)
                    yielded = True
            if yielded:
                return
        if payload.get("type") in {"tool_use", "tool_call"}:
            yield payload
            return
        has_name = any(k in payload for k in ("name", "tool", "tool_name"))
        has_args = any(k in payload for k in ("arguments", "args", "input"))
        if has_name and has_args:
            yield payload
    elif isinstance(payload, list):
        for item in payload:
            yield from _iter_calls(item)


def _normalise_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _extract_call(call: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    fn = call.get("function")
    if isinstance(fn, Mapping):
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip().lower(), _normalise_arguments(fn.get("arguments"))
        return None
    for key in ("name", "tool", "tool_name"):
        value = call.get(key)
        if isinstance(value, str) and value.strip():
            args = call.get("arguments")
            if args is None:
                args = call.get("args")
            if args is None:
                args = call.get("input")
            return value.strip().lower(), _normalise_arguments(args)
    return None


def _convert_payload(payload: Any, registry: Mapping[str, Converter]) -> str | None:
    calls = list(_iter_calls(payload))
    if not calls:
        return None
    tags: list[str] = []
    for call in calls:
        extracted = _extract_call(call)
        if extracted is None:
            return None
        name, args = extracted
        converter = registry.get(name)
        if converter is None:
            return None
        tag = converter(args)
        if tag is None:
            return None
        tags.append(tag)
    return "\n".join(tags)


def _parse_json(blob: str) -> Any:
    try:
        return json.loads(blob)
    except (json.JSONDecodeError, ValueError):
        return None


def repair_hallucinated_tool_calls(
    text: str,
    converters: Mapping[str, Converter] | None = None,
) -> str:
    """Rewrite every hallucinated native tool-call found in ``text`` to XML tags.

    Only payloads whose tool names are known tag-based tools are rewritten;
    unknown names, plain prose, and legitimate fenced code blocks are returned
    unchanged so this transform is safe to run on every LLM reply. Custom
    converters may be supplied to extend the default tag-tool registry.
    """
    if not text or not text.strip():
        return text
    registry: dict[str, Converter] = {**_TAG_TOOLS, **(converters or {})}

    def replace_fenced(match: re.Match[str]) -> str:
        converted = _convert_payload(_parse_json(match.group(1).strip()), registry)
        return converted if converted is not None else match.group(0)

    repaired = _CODE_FENCE.sub(replace_fenced, text)

    def replace_xml(match: re.Match[str]) -> str:
        converted = _convert_payload(_parse_json(match.group(1).strip()), registry)
        return converted if converted is not None else match.group(0)

    repaired = _XML_CALL.sub(replace_xml, repaired)

    stripped = repaired.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        converted = _convert_payload(_parse_json(stripped), registry)
        if converted is not None:
            return converted

    return repaired
