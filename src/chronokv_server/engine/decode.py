from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from chronokv import sanitize_page_tokens

from chronokv_server.engine.sampling import select_next_token


def decode_tokens(
    system: Any,
    cache: Any,
    first_logits: torch.Tensor,
    start_pos: int,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_ids: Iterable[int],
    generator: torch.Generator | None,
) -> Iterator[int]:
    """Yield generated token ids one at a time.

    first_logits are the logits at the last prefix position; start_pos is the position of
    the first generated token. A stop id ends the stream and is not yielded. The step
    forward mirrors ChronoKVSystem._greedy_decode_from_cache, so temperature 0 matches it.
    """
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
    stops = frozenset(int(t) for t in stop_ids)
    cur_pos = int(start_pos)
    produced = 0
    nxt = select_next_token(first_logits, temperature=temperature, top_p=top_p, generator=generator)

    while produced < max_tokens:
        if nxt in stops:
            return
        yield nxt
        produced += 1
        if produced >= max_tokens:
            return

        # No grad around the yield: a suspended generator must not leave grad mode disabled.
        with torch.no_grad():
            out = system.llm(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=system.device),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=system.device),
                cache_position=torch.tensor([cur_pos], dtype=torch.long, device=system.device),
                past_key_values=cache,
                use_cache=True,
                **system._logits_keep_kwarg,
            )
        cache = out.past_key_values
        cur_pos += 1
        nxt = select_next_token(
            out.logits[0, -1], temperature=temperature, top_p=top_p, generator=generator
        )


def prefill_raw(
    system: Any,
    page_token_ids_list: list[list[int]],
    prompt_ids: list[int],
) -> tuple[Any, torch.Tensor, int]:
    """Prefill [SINK | sanitized pages | prompt] as raw tokens.

    Returns (cache, first_logits, total_len). total_len is the position of the first
    generated token, so it is the start_pos for decode_tokens.
    """
    seq = list(system.sink_ids)
    for page_ids in page_token_ids_list:
        seq.extend(
            sanitize_page_tokens(
                page_ids,
                system.tokenizer,
                max_len=system.cfg.page_size,
                ensure_sep=True,
            )
        )
    seq.extend(int(t) for t in prompt_ids)
    input_ids = torch.tensor([seq], dtype=torch.long, device=system.device)
    with torch.no_grad():
        out = system.llm(input_ids=input_ids, use_cache=True, **system._logits_keep_kwarg)
    return out.past_key_values, out.logits[0, -1], len(seq)
