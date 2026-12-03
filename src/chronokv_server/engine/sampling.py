from __future__ import annotations

import math

import torch


def select_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> int:
    """Pick one token id from a single-position logits vector.

    temperature == 0 is argmax; ties resolve to the lowest index, matching torch.argmax.
    """
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")

    if logits.dim() == 2 and logits.shape[0] == 1:
        logits = logits[0]
    if logits.dim() != 1 or logits.shape[0] == 0:
        raise ValueError(f"logits must have shape (V,) or (1, V), got {tuple(logits.shape)}")
    if torch.isnan(logits).any():
        raise ValueError("logits contain NaN")

    if temperature == 0.0:
        return int(torch.argmax(logits).item())

    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        # Skipped at top_p == 1: float cumsum can reach 1.0 before the tail and drop valid tokens.
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        # Exclusive prefix mass: a token stays while the mass before it is below top_p,
        # so the top-1 token (prefix mass 0) is always kept.
        prefix_mass = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(prefix_mass >= top_p, 0.0)
        choice = torch.multinomial(sorted_probs, 1, generator=generator)
        return int(sorted_idx[choice].item())

    return int(torch.multinomial(probs, 1, generator=generator).item())
