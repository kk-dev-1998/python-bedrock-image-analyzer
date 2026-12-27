import io
import json
from unittest.mock import MagicMock

import pytest
from PIL import Image

from app import bedrock

VALID = {
    "name_of_item": "Mug", "brand": "NA", "color": "White",
    "serial_number": "NA", "detail": "NA",
}
TOO_LONG = {**VALID, "detail": "x" * 51}


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


def _converse_response(payload) -> dict:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {"output": {"message": {"content": [{"text": text}]}}}


@pytest.fixture
def client(monkeypatch):
    mock_client = MagicMock()
    monkeypatch.setattr(bedrock.boto3, "client", lambda *a, **kw: mock_client)
    return mock_client


def test_clean_response_text_strips_code_fence():
    assert bedrock.clean_response_text('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert bedrock.clean_response_text('  {"a": 1}  ') == '{"a": 1}'


def test_valid_output_calls_bedrock_once(client):
    client.converse.return_value = _converse_response(VALID)
    result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["analysis"].name_of_item == "Mug"
    assert client.converse.call_count == 1


def test_detail_too_long_is_retried_once(client):
    client.converse.side_effect = [_converse_response(TOO_LONG), _converse_response(VALID)]
    result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["analysis"].detail == "NA"
    assert client.converse.call_count == 2


def test_invalid_json_is_retried_once(client):
    client.converse.side_effect = [_converse_response("not json"), _converse_response(VALID)]
    result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["success"] is True
    assert client.converse.call_count == 2


def test_gives_up_after_max_attempts(client):
    client.converse.side_effect = [_converse_response(TOO_LONG)] * bedrock.MAX_ATTEMPTS
    with pytest.raises(ValueError, match="50 characters"):
        bedrock.analyze_image(_png_bytes(), "png")
    assert client.converse.call_count == bedrock.MAX_ATTEMPTS


def test_api_errors_are_not_retried_here(client):
    client.converse.side_effect = RuntimeError("ThrottlingException")
    with pytest.raises(RuntimeError):
        bedrock.analyze_image(_png_bytes(), "png")
    assert client.converse.call_count == 1


def _with_usage(response: dict, input_tokens: int, output_tokens: int, latency_ms: int = 100) -> dict:
    response["usage"] = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": input_tokens + output_tokens,
    }
    response["metrics"] = {"latencyMs": latency_ms}
    return response


def test_usage_is_returned_and_logged(client, caplog):
    client.converse.return_value = _with_usage(_converse_response(VALID), 1500, 60)
    with caplog.at_level("INFO", logger="app.bedrock"):
        result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["usage"] == {
        "input_tokens": 1500, "output_tokens": 60, "total_tokens": 1560,
        "latency_ms": 100, "attempts": 1,
    }
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("bedrock_usage"))
    logged = json.loads(line.removeprefix("bedrock_usage "))
    assert logged["input_tokens"] == 1500 and logged["succeeded"] is True
    assert "Mug" not in line  # the model output must not be logged


def test_usage_adds_up_over_a_retry(client):
    client.converse.side_effect = [
        _with_usage(_converse_response(TOO_LONG), 1500, 70, 200),
        _with_usage(_converse_response(VALID), 1500, 60, 150),
    ]
    result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["usage"]["input_tokens"] == 3000
    assert result["usage"]["output_tokens"] == 130
    assert result["usage"]["latency_ms"] == 350
    assert result["usage"]["attempts"] == 2


def test_failed_request_still_reports_billed_usage(client):
    client.converse.side_effect = [
        _with_usage(_converse_response(TOO_LONG), 1500, 70),
        _with_usage(_converse_response(TOO_LONG), 1500, 70),
    ]
    with pytest.raises(ValueError) as error:
        bedrock.analyze_image(_png_bytes(), "png")
    assert error.value.usage["input_tokens"] == 3000
    assert error.value.usage["attempts"] == 2


def test_missing_usage_in_response_counts_as_zero(client):
    client.converse.return_value = _converse_response(VALID)  # no "usage" key
    result = bedrock.analyze_image(_png_bytes(), "png")
    assert result["usage"]["input_tokens"] == 0
    assert result["usage"]["attempts"] == 1


def test_logs_do_not_contain_model_output(client, caplog):
    secret = "SECRET-TEXT-READ-FROM-IMAGE"
    too_long = {**VALID, "detail": secret * 3}
    client.converse.side_effect = [
        _converse_response(too_long), _converse_response(too_long),
        _converse_response(f"not json {secret}"), _converse_response(f"not json {secret}"),
    ]
    with caplog.at_level("DEBUG"):
        with pytest.raises(ValueError) as validation_error:
            bedrock.analyze_image(_png_bytes(), "png")
        with pytest.raises(ValueError) as json_error:
            bedrock.analyze_image(_png_bytes(), "png")
    assert secret not in caplog.text
    assert secret not in str(validation_error.value)
    assert secret not in str(json_error.value)
    assert "detail" in str(validation_error.value)  # the failing field is still reported
