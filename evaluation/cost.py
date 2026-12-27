"""Estimate the Bedrock cost of an evaluation run from the token usage of each call.

Prices are USD per 1M tokens and CHANGE over time: verify against the AWS Bedrock pricing
page before quoting a number, and update PRICES_AS_OF when you do.
"""

# Source: AWS Pricing Calculator (Claude Haiku 4.5, Geo region, Tokyo), checked 2026-12.
PRICES_AS_OF = "2026-12"  # when the prices below were last checked

# model ID -> (input price, output price) in USD per 1M tokens.
# The JP cross-region inference profile is billed about 10% above global inference.
PRICE_PER_MILLION_TOKENS = {
    "jp.anthropic.claude-haiku-4-5-20251001-v1:0": (1.10, 5.50),
}


def estimate_cost_usd(model_id: str | None, usage: dict | None) -> float | None:
    """Return the estimated cost in USD, or None when the model has no known price."""
    if not usage or model_id not in PRICE_PER_MILLION_TOKENS:
        return None
    input_price, output_price = PRICE_PER_MILLION_TOKENS[model_id]
    return (
        usage["input_tokens"] * input_price + usage["output_tokens"] * output_price
    ) / 1_000_000


def summarize_cost(results: list[dict]) -> dict:
    """Total tokens, retries and estimated cost over all results that have usage."""
    with_usage = [r for r in results if r.get("usage")]
    costs = [r["cost_usd"] for r in with_usage if r.get("cost_usd") is not None]
    calls = sum(r["usage"]["attempts"] for r in with_usage)
    cases = len(with_usage)
    total_cost = sum(costs) if costs else None
    return {
        "cases": cases,
        "api_calls": calls,
        "retries": calls - cases,
        "input_tokens": sum(r["usage"]["input_tokens"] for r in with_usage),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in with_usage),
        "cost_usd": total_cost,
        "cost_usd_per_case": (total_cost / cases) if total_cost is not None and cases else None,
        "prices_as_of": PRICES_AS_OF,
    }
