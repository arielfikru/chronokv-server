from __future__ import annotations

from chronokv import PromptFraming, format_qa_prompt


def build_query_prompt(
    framing: PromptFraming,
    user_query: str,
    *,
    system_instruction: str = "",
    include_bos: bool = False,
) -> str:
    """Build the text that follows the memory pages in the single-BOS layout.

    Default output starts with framing.close_system_prefix, which closes the system
    turn opened by the sink. include_bos=True is llama-only and returns a standalone
    prompt with its own BOS, for use without a sink.

    The system instruction goes into the user turn: the system turn already holds
    the memory pages and is closed before this text starts.
    """
    family = str(framing.prompt_family).lower()
    if "llama" not in family and "qwen" not in family:
        raise ValueError(f"unsupported prompt family: {framing.prompt_family!r}")
    if include_bos and "llama" not in family:
        raise ValueError("include_bos=True is only valid for llama-family prompts")

    instruction = system_instruction.strip()
    context_prefix = f"{instruction}\n\n" if instruction else ""
    body = format_qa_prompt(
        user_query,
        framing.prompt_family,
        include_bos=include_bos,
        extra_context_prefix=context_prefix,
    )
    if include_bos:
        return body
    return framing.close_system_prefix + body
