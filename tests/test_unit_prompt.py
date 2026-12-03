from __future__ import annotations

from chronokv import PromptFraming, build_prompt_framing
import pytest

from chronokv_server.engine.prompt import build_query_prompt

BOS = "<|begin_of_text|>"
QWEN_ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n"
LLAMA_USER = "<|start_header_id|>user<|end_header_id|>\n\n"
LLAMA_ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def test_qwen_prompt_starts_with_close_prefix_and_uses_chatml_turns() -> None:
    framing = build_prompt_framing("qwen3-chatml")
    prompt = build_query_prompt(framing, "What is the quota?")

    assert prompt.startswith("<|im_end|>\n<|im_start|>user\n")
    assert prompt.endswith(QWEN_ASSISTANT)
    assert BOS not in prompt


def test_llama_prompt_uses_header_tokens_without_bos() -> None:
    framing = build_prompt_framing("llama-3.1-instruct")
    prompt = build_query_prompt(framing, "What is the quota?")

    assert prompt.startswith("<|eot_id|>" + LLAMA_USER)
    assert prompt.endswith(LLAMA_ASSISTANT)
    assert BOS not in prompt


@pytest.mark.parametrize("family", ["qwen3-chatml", "llama-3.1-instruct"])
def test_sink_plus_query_has_exactly_one_bos_and_one_system_turn(family: str) -> None:
    framing = build_prompt_framing(family)
    combined = framing.sink_text + "page tokens here" + build_query_prompt(framing, "Q?")

    assert combined.count(BOS) == (1 if "llama" in family else 0)
    assert combined.count("<|im_start|>system") + combined.count("<|start_header_id|>system") == 1


def test_include_bos_true_returns_standalone_llama_prompt() -> None:
    framing = build_prompt_framing("llama-3.1-instruct")
    prompt = build_query_prompt(framing, "Q?", include_bos=True)

    assert prompt.startswith(BOS + LLAMA_USER)
    assert prompt.count(BOS) == 1
    assert not prompt.startswith(framing.close_system_prefix)


def test_include_bos_true_rejected_for_qwen() -> None:
    framing = build_prompt_framing("qwen3-chatml")
    with pytest.raises(ValueError, match="llama"):
        build_query_prompt(framing, "Q?", include_bos=True)


@pytest.mark.parametrize("family", ["qwen3-chatml", "llama-3.1-instruct"])
def test_system_instruction_appears_once_before_question(family: str) -> None:
    framing = build_prompt_framing(family)
    prompt = build_query_prompt(framing, "What is Entity_2 quota?", system_instruction="Be accurate.")

    assert prompt.count("Be accurate.") == 1
    assert prompt.index("Be accurate.") < prompt.index("# Question:")


@pytest.mark.parametrize("family", ["qwen3-chatml", "llama-3.1-instruct"])
@pytest.mark.parametrize("instruction", ["", "   \n", "\t"])
def test_empty_system_instruction_is_omitted(family: str, instruction: str) -> None:
    framing = build_prompt_framing(family)
    with_empty = build_query_prompt(framing, "Q?", system_instruction=instruction)
    without = build_query_prompt(framing, "Q?")

    assert with_empty == without
    assert "# Question:" in without


@pytest.mark.parametrize("family", ["qwen3-chatml", "llama-3.1-instruct"])
def test_query_text_appears_exactly_once(family: str) -> None:
    framing = build_prompt_framing(family)
    query = "Which tier includes SLA-99.9% & <support>?"
    prompt = build_query_prompt(framing, f"  {query}  ")

    assert prompt.count(query) == 1


def test_unsupported_family_raises() -> None:
    framing = PromptFraming(prompt_family="mistral-v0.3", sink_text="", close_system_prefix="")
    with pytest.raises(ValueError, match="unsupported prompt family"):
        build_query_prompt(framing, "Q?")
