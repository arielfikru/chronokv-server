from __future__ import annotations

import math

import pytest
import torch

from chronokv_server.engine.sampling import select_next_token


def _logits_from_probs(probs: list[float]) -> torch.Tensor:
    return torch.log(torch.tensor(probs, dtype=torch.float32))


def _draws(logits: torch.Tensor, *, temperature: float, top_p: float, n: int, seed: int = 0) -> set[int]:
    gen = torch.Generator().manual_seed(seed)
    return {
        select_next_token(logits, temperature=temperature, top_p=top_p, generator=gen)
        for _ in range(n)
    }


def test_temperature_zero_is_argmax() -> None:
    logits = torch.tensor([0.1, 2.5, -1.0, 2.4, 0.0])
    assert select_next_token(logits, temperature=0.0, top_p=1.0) == int(torch.argmax(logits))
    assert select_next_token(logits, temperature=0.0, top_p=0.01) == 1


def test_temperature_zero_ties_pick_lowest_index() -> None:
    logits = torch.tensor([1.0, 3.0, 3.0, 0.0])
    assert select_next_token(logits, temperature=0.0, top_p=1.0) == 1


def test_top_p_one_keeps_every_token() -> None:
    probs = [0.97, 0.02, 0.009, 0.001]
    seen = _draws(_logits_from_probs(probs), temperature=1.0, top_p=1.0, n=4000)
    assert seen == {0, 1, 2, 3}


def test_tiny_top_p_keeps_only_top_one() -> None:
    logits = _logits_from_probs([0.2, 0.5, 0.3])
    seen = _draws(logits, temperature=1.0, top_p=1e-9, n=500)
    assert seen == {1}


def test_nucleus_drops_tail_beyond_top_p() -> None:
    # Prefix mass before token 2 is 0.9 >= 0.7, so only tokens 0 and 1 survive.
    logits = _logits_from_probs([0.6, 0.3, 0.1])
    seen = _draws(logits, temperature=1.0, top_p=0.7, n=2000)
    assert seen == {0, 1}


def test_nucleus_keeps_token_that_crosses_threshold() -> None:
    # Token 1 has prefix mass 0.6: dropped at top_p=0.5, kept at top_p=0.65.
    logits = _logits_from_probs([0.6, 0.3, 0.1])
    assert _draws(logits, temperature=1.0, top_p=0.5, n=500) == {0}
    assert _draws(logits, temperature=1.0, top_p=0.65, n=2000) == {0, 1}


def test_fixed_seed_is_deterministic() -> None:
    logits = torch.randn(64)
    first = select_next_token(logits, temperature=0.8, top_p=0.9, generator=torch.Generator().manual_seed(7))
    second = select_next_token(logits, temperature=0.8, top_p=0.9, generator=torch.Generator().manual_seed(7))
    assert first == second

    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)
    run_a = [select_next_token(logits, temperature=1.0, top_p=1.0, generator=gen_a) for _ in range(20)]
    run_b = [select_next_token(logits, temperature=1.0, top_p=1.0, generator=gen_b) for _ in range(20)]
    assert run_a == run_b


def test_shape_one_by_v_matches_shape_v() -> None:
    logits = torch.tensor([0.5, 1.5, -0.5, 1.0])
    assert select_next_token(logits, temperature=0.0, top_p=1.0) == select_next_token(
        logits.unsqueeze(0), temperature=0.0, top_p=1.0
    )
    gen_a = torch.Generator().manual_seed(5)
    gen_b = torch.Generator().manual_seed(5)
    assert select_next_token(logits, temperature=1.0, top_p=0.9, generator=gen_a) == select_next_token(
        logits.unsqueeze(0), temperature=1.0, top_p=0.9, generator=gen_b
    )


def test_masked_logits_are_never_sampled() -> None:
    logits = torch.tensor([-math.inf, 0.0, -math.inf, 0.0])
    seen = _draws(logits, temperature=1.0, top_p=1.0, n=500)
    assert seen == {1, 3}


@pytest.mark.parametrize("temperature", [-0.1, math.nan, math.inf, -math.inf])
def test_invalid_temperature_raises(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        select_next_token(torch.zeros(4), temperature=temperature, top_p=1.0)


@pytest.mark.parametrize("top_p", [0.0, -0.5, 1.5, math.nan])
def test_invalid_top_p_raises(top_p: float) -> None:
    with pytest.raises(ValueError, match="top_p"):
        select_next_token(torch.zeros(4), temperature=1.0, top_p=top_p)


@pytest.mark.parametrize(
    "logits",
    [
        torch.zeros(2, 3),
        torch.zeros(3, 1),
        torch.zeros(1, 1, 4),
        torch.zeros(0),
        torch.tensor([0.0, math.nan]),
    ],
)
def test_invalid_logits_raise(logits: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        select_next_token(logits, temperature=1.0, top_p=1.0)
    with pytest.raises(ValueError):
        select_next_token(logits, temperature=0.0, top_p=1.0)


def test_returns_python_int() -> None:
    result = select_next_token(torch.zeros(5), temperature=1.0, top_p=0.5, generator=torch.Generator().manual_seed(1))
    assert type(result) is int
