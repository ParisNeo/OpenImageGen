
"""Tests for the OpenAI-compatible prompt cleaner."""

from openimagegen.nodes.openai_compatible import (
    _CLIP_MAX_WORDS,
    _clean_prompt_text as _clean,
    _truncate_for_clip,
)


def test_strips_truncated_json_reasoning_debris():
    raw = (
        "A rabbit in a blue velvet tuxedo in a ballroom, cinematic lighting, 8k."
        '"} , "thought": "the user wants to adapt the man to a rabbit."}'
    )
    assert _clean(raw) == (
        "A rabbit in a blue velvet tuxedo in a ballroom, cinematic lighting, 8k."
    )


def test_unwraps_fenced_json_prompt_object():
    raw = '```json\n{"thought": "reasoning", "prompt": "a red fox in a tuxedo, cinematic"}\n```'
    assert _clean(raw) == "a red fox in a tuxedo, cinematic"


def test_leaves_clean_prompt_untouched():
    raw = "a simple mountain landscape, watercolor"
    assert _clean(raw) == raw


def test_long_prompt_is_truncated_to_clip_budget():
    long_prompt = " ".join(
        ["a detailed cinematic scene,", "warm light,", "rich color,"] * 40
    )
    out = _truncate_for_clip(long_prompt)
    assert len(out.split()) <= _CLIP_MAX_WORDS
    assert not out.endswith((",", ";", ".", "-"))


def test_short_prompt_is_not_truncated():
    raw = "a red fox in a snowy forest, watercolor"
    assert _truncate_for_clip(raw) == raw
