import pytest

from evaluation.cost import estimate_cost_usd, summarize_cost

MODEL = "jp.anthropic.claude-haiku-4-5-20251001-v1:0"


def _usage(input_tokens, output_tokens, attempts=1):
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "attempts": attempts}


def test_estimate_cost_uses_input_and_output_prices():
    # 1M input at $1.10 + 1M output at $5.50
    assert estimate_cost_usd(MODEL, _usage(1_000_000, 1_000_000)) == pytest.approx(6.60)


def test_estimate_cost_unknown_model_or_no_usage_is_none():
    assert estimate_cost_usd("some.other-model", _usage(10, 10)) is None
    assert estimate_cost_usd(MODEL, None) is None


def test_summarize_cost_counts_retries_and_ignores_results_without_usage():
    results = [
        {"usage": _usage(1000, 50), "cost_usd": 0.001375},
        {"usage": _usage(2000, 100, attempts=2), "cost_usd": 0.00275},
        {"usage": None, "cost_usd": None},
    ]
    cost = summarize_cost(results)
    assert cost["cases"] == 2
    assert cost["api_calls"] == 3
    assert cost["retries"] == 1
    assert cost["input_tokens"] == 3000
    assert cost["cost_usd"] == pytest.approx(0.004125)
    assert cost["cost_usd_per_case"] == pytest.approx(0.0020625)


def test_summarize_cost_with_no_usage_has_no_total():
    cost = summarize_cost([{"usage": None, "cost_usd": None}])
    assert cost["cases"] == 0 and cost["cost_usd"] is None
