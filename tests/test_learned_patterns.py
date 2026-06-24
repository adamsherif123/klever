"""Tests for _LEARNED_PATTERNS constant and its injection into the discovery system prompt."""

from __future__ import annotations

from core.discovery_agent import (
    DiscoveryState,
    _LEARNED_PATTERNS,
    _build_system_prompt,
)


class TestLearnedPatternsConstant:
    def test_learned_patterns_is_nonempty_list(self):
        assert isinstance(_LEARNED_PATTERNS, list)
        assert len(_LEARNED_PATTERNS) > 0

    def test_learned_patterns_has_seven_items(self):
        assert len(_LEARNED_PATTERNS) == 7

    def test_every_item_is_nonempty_string(self):
        for item in _LEARNED_PATTERNS:
            assert isinstance(item, str)
            assert item.strip() != ""

    def test_item_6_contains_flag_vs_score_zero(self):
        assert "FLAG vs SCORE ZERO" in _LEARNED_PATTERNS[5]

    def test_item_7_contains_sample_files(self):
        assert "SAMPLE FILES" in _LEARNED_PATTERNS[6]


class TestLearnedPatternsInPrompt:
    def test_system_prompt_contains_learned_patterns_header(self):
        prompt = _build_system_prompt(DiscoveryState())
        assert "LEARNED PATTERNS" in prompt

    def test_system_prompt_contains_flag_vs_score_zero(self):
        prompt = _build_system_prompt(DiscoveryState())
        assert "FLAG vs SCORE ZERO" in prompt

    def test_system_prompt_contains_sample_files(self):
        prompt = _build_system_prompt(DiscoveryState())
        assert "SAMPLE FILES" in prompt

    def test_system_prompt_contains_pattern_1_keyword(self):
        prompt = _build_system_prompt(DiscoveryState())
        assert "exact column names" in prompt

    def test_system_prompt_contains_pattern_4_keyword(self):
        prompt = _build_system_prompt(DiscoveryState())
        assert "exact names" in prompt

    def test_learned_patterns_section_appears_before_available_task_types(self):
        prompt = _build_system_prompt(DiscoveryState())
        learned_pos = prompt.index("LEARNED PATTERNS")
        task_types_pos = prompt.index("AVAILABLE TASK TYPES")
        assert learned_pos < task_types_pos

    def test_new_pattern_appears_in_built_prompt(self):
        sentinel = "SENTINEL_TEST_PATTERN_XYZ"
        _LEARNED_PATTERNS.append(sentinel)
        try:
            prompt = _build_system_prompt(DiscoveryState())
            assert sentinel in prompt
        finally:
            _LEARNED_PATTERNS.pop()
