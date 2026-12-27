import pytest
import io
from PIL import Image
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from app.main import app

client = TestClient(app)

# Dummy images
def make_dummy_image_bytes(format: str = "JPEG", size=(10, 10)) -> bytes:
    img = Image.new("RGB", size, color=(255, 0, 0))
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return buffer.getvalue()

# Dummy response from Bedrock for testing
MOCK_BEDROCK_RESPONSE = {
    "success": True,
    "analysis": {
        "name_of_item": "Laptop",
        "brand": "Apple",
        "color": "Silver",
        "serial_number": "NA",
        "detail": "Dog stecker with a silver body"
    },
    "model_used": "jp.anthropic.claude-haiku-4-5-20251001-v1:0"
}

def test_analyze_invalid_file_type():
    response = client.post(
        "/analyze",
        files={"file": ("test.pdf", make_dummy_image_bytes("JPEG"), "application/pdf")}
    )
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_FILE_TYPE"
    assert response.json()["success"] is False

def test_analyze_valid_jpeg(tmp_path):
    with patch("app.main.analyze_image", return_value=MOCK_BEDROCK_RESPONSE):
       dummy_image = make_dummy_image_bytes(format="JPEG")
       respnse = client.post(
            "/analyze",
            files={"file": ("test.jpg", dummy_image, "image/jpeg")}
        )
       assert respnse.status_code == 200
       assert respnse.json()["success"] is True

def test_analyze_valid_png(tmp_path):
    with patch("app.main.analyze_image", return_value=MOCK_BEDROCK_RESPONSE):
       dummy_image = make_dummy_image_bytes(format="PNG")
       respnse = client.post(
            "/analyze",
            files={"file": ("test.png", dummy_image, "image/png")}
        )
       assert respnse.status_code == 200
       assert respnse.json()["success"] is True

def test_analyze_valid_webp(tmp_path):
    with patch("app.main.analyze_image", return_value=MOCK_BEDROCK_RESPONSE):
       dummy_image = make_dummy_image_bytes(format="WEBP")
       respnse = client.post(
            "/analyze",
            files={"file": ("test.webp", dummy_image, "image/webp")}
        )
       assert respnse.status_code == 200
       assert respnse.json()["success"] is True

def test_analyze_file_too_large():
    large_file = b"0" * (5 * 1024 * 1024 + 1)
    response = client.post(
        "/analyze",
        files={"file": ("large.jpg", large_file, "image/jpeg")}
    )
    assert response.status_code == 400
    assert response.json()["error_code"] == "FILE_TOO_LARGE"

def test_analyze_file_exact_limit():
    with patch("app.main.analyze_image", return_value=MOCK_BEDROCK_RESPONSE):
        exact_file = b"0" * (5 * 1024 * 1024)
        response = client.post(
            "/analyze",
            files={"file": ("exact.jpg", exact_file, "image/jpeg")}
        )
        assert response.status_code == 200

def test_analyze_bedrock_invalid_json():
    with patch("app.bedrock.boto3.client") as mock_boto3:
        mock_client = MagicMock()
        mock_boto3.return_value = mock_client
        mock_client.converse.side_effect = ValueError("Bedrock returned invalid JSON")
        response = client.post(
            "/analyze",
            files={"file": ("test.jpg", make_dummy_image_bytes("JPEG"), "image/jpeg")}
        )
        assert response.status_code == 422
        assert response.json()["error_code"] == "INVALID_JSON"

def test_analyze_internal_error():
    with patch("app.bedrock.boto3.client") as mock_boto3:
        mock_client = MagicMock()
        mock_boto3.return_value = mock_client
        mock_client.converse.side_effect = Exception("Unexpected error")
        response = client.post(
            "/analyze",
            files={"file": ("test.jpg", make_dummy_image_bytes("JPEG"), "image/jpeg")}
        )
        assert response.status_code == 500
        assert response.json()["error_code"] == "INTERNAL_ERROR"

from app.main import detect_image_format

def test_detect_jpeg():
    assert detect_image_format("image/jpeg") == "jpeg"

def test_detect_jpg():
    assert detect_image_format("image/jpg") == "jpeg"

def test_detect_png():
    assert detect_image_format("image/png") == "png"

def test_detect_webp():
    assert detect_image_format("image/webp") == "webp"

from app.bedrock import parse_and_validate_response

def test_parse_valid_json():
    valid_json = '''{
        "name_of_item": "Laptop",
        "brand": "Apple",
        "color": "Silver",
        "serial_number": "",
        "detail": "Dog stecker with a silver body"
    }'''
    result = parse_and_validate_response(valid_json)
    assert result.name_of_item == "Laptop"
    assert result.brand == "Apple"
    assert result.color == "Silver"
    assert result.serial_number == "NA"
    assert result.detail == "Dog stecker with a silver body"

def test_parse_detail_max_length():
    valid_json = '''{
        "name_of_item": "Laptop",
        "brand": "Apple",
        "color": "Silver",
        "serial_number": "",
        "detail": "''' + "A" * 50 + '''"
    }'''
    result = parse_and_validate_response(valid_json)
    assert len(result.detail) == 50

def test_parse_invalid_json():
    with pytest.raises(ValueError, match="Bedrock returned invalid JSON"):
        parse_and_validate_response("invalid json")

def test_parse_missing_field():
    invalid_json = '''{
        "name_of_item": "Laptop",
        "brand": "Apple"
    }'''
    with pytest.raises(ValueError, match="Response validation failed"):
        parse_and_validate_response(invalid_json)

def test_parse_detail_too_long():
    invalid_json = '''{
        "name_of_item": "Laptop",
        "brand": "Apple",
        "color": "Silver",
        "serial_number": "",
        "detail": "''' + "A" * 51 + '''"
    }'''
    with pytest.raises(ValueError, match="detail must be 50 characters or fewer"):
        parse_and_validate_response(invalid_json)

# --- error responses and image validation (security hardening) ---

import json
from app import bedrock

SECRET = "SECRET-TEXT-READ-FROM-IMAGE"


def _converse_with_text(text: str) -> dict:
    return {"output": {"message": {"content": [{"text": text}]}}}


def _post(image_bytes: bytes, content_type: str):
    return client.post("/analyze", files={"file": ("upload", image_bytes, content_type)})


def test_internal_error_does_not_leak_exception_message():
    with patch("app.bedrock.boto3.client") as mock_boto3:
        mock_boto3.return_value.converse.side_effect = Exception(
            "User: arn:aws:sts::123456789012:assumed-role/secret-role is not authorized"
        )
        response = _post(make_dummy_image_bytes("JPEG"), "image/jpeg")
    assert response.status_code == 500
    assert "123456789012" not in response.text
    assert "secret-role" not in response.text


def test_rejected_model_output_is_not_echoed_to_the_client():
    too_long = json.dumps({
        "name_of_item": "Mug", "brand": "NA", "color": "White",
        "serial_number": "NA", "detail": SECRET * 3,
    })
    with patch("app.bedrock.boto3.client") as mock_boto3:
        mock_boto3.return_value.converse.return_value = _converse_with_text(too_long)
        response = _post(make_dummy_image_bytes("JPEG"), "image/jpeg")
    assert response.status_code == 422
    assert response.json()["error_code"] == "INVALID_JSON"
    assert SECRET not in response.text


def test_request_validation_error_lists_fields_only():
    response = client.post("/analyze", data={"file": SECRET})  # a text field instead of a file upload
    assert response.status_code == 422
    assert response.json()["error_code"] == "VALIDATION_FAILED"
    assert "file" in response.json()["error_message"]
    assert SECRET not in response.text


def test_tiff_labelled_as_png_is_rejected_by_content():
    with patch("app.bedrock.boto3.client") as mock_boto3:
        response = _post(make_dummy_image_bytes("TIFF"), "image/png")
        assert mock_boto3.return_value.converse.call_count == 0
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_garbage_bytes_labelled_as_jpeg_are_rejected():
    with patch("app.bedrock.boto3.client") as mock_boto3:
        response = _post(b"this is not an image", "image/jpeg")
        assert mock_boto3.return_value.converse.call_count == 0
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_truncated_image_is_rejected_not_a_500():
    truncated = make_dummy_image_bytes("PNG", size=(200, 200))[:-80]
    with patch("app.bedrock.boto3.client") as mock_boto3:
        # larger than TARGET_MAX_DIMENSION would be resized (decoded); force the decode path
        with patch.object(bedrock, "TARGET_MAX_DIMENSION", 50):
            response = _post(truncated, "image/png")
        assert mock_boto3.return_value.converse.call_count == 0
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_image_with_too_many_pixels_is_rejected_before_decoding():
    with patch("app.bedrock.boto3.client") as mock_boto3, patch.object(bedrock, "MAX_PIXELS", 50):
        response = _post(make_dummy_image_bytes("PNG", size=(10, 10)), "image/png")  # 100 px > 50
        assert mock_boto3.return_value.converse.call_count == 0
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_image_with_too_long_side_is_rejected():
    with patch("app.bedrock.boto3.client"), patch.object(bedrock, "MAX_DIMENSION", 5):
        response = _post(make_dummy_image_bytes("PNG", size=(10, 2)), "image/png")
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_IMAGE"


def test_format_sent_to_bedrock_comes_from_the_content_not_the_header():
    valid = json.dumps({
        "name_of_item": "Mug", "brand": "NA", "color": "White",
        "serial_number": "NA", "detail": "NA",
    })
    with patch("app.bedrock.boto3.client") as mock_boto3:
        mock_boto3.return_value.converse.return_value = _converse_with_text(valid)
        response = _post(make_dummy_image_bytes("PNG"), "image/jpeg")  # PNG bytes, labelled JPEG
        sent = mock_boto3.return_value.converse.call_args.kwargs["messages"][0]["content"][1]["image"]
    assert response.status_code == 200
    assert sent["format"] == "png"
