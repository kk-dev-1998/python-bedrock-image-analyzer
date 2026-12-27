import boto3
import os
import logging
import json
from dotenv import load_dotenv
from pathlib import Path
from PIL import Image
from pydantic import ValidationError
import io

from app.schemas import ImageAnalysisResult

MAX_DIMENSION = 8000  # Bedrock limit (longest side, in pixels)
MAX_PIXELS = 50_000_000  # reject huge images before decoding (decompression bombs); Pillow's own limit is ~89M
ALLOWED_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}  # Pillow format name -> Bedrock format
TARGET_MAX_DIMENSION = 1568  # Claude's recommended max (balance of image recognition accuracy and cost)
MAX_ATTEMPTS = 2  # 1 retry when the model output fails JSON parsing / validation

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class InvalidImageError(ValueError):
    """The uploaded bytes are not a supported, reasonably sized image. The message is safe to show to clients."""


def validate_image(image_data: bytes) -> str:
    """Check the file by its content (not the client-supplied Content-Type) and return its Bedrock format.

    Image.open only reads the header, so the size checks happen before any pixel data is decoded.
    """
    try:
        img = Image.open(io.BytesIO(image_data))
    except Exception:  # unidentified image, decompression bomb, truncated header, ...
        raise InvalidImageError("File content is not a supported image (JPEG, PNG or WebP).") from None

    image_format = ALLOWED_FORMATS.get(img.format)
    if image_format is None:
        raise InvalidImageError("File content is not a supported image (JPEG, PNG or WebP).")

    width, height = img.size
    if max(width, height) > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise InvalidImageError("Image dimensions are too large.")
    return image_format


def resize_image_if_needed(image_data: bytes, image_format: str) -> bytes:
    """Resize the image if it exceeds Bedrock's limit or is otherwise too large"""
    img = Image.open(io.BytesIO(image_data))
    width, height = img.size

    if max(width, height) <= TARGET_MAX_DIMENSION:
        return image_data

    scale = TARGET_MAX_DIMENSION / max(width, height)
    new_size = (int(width * scale), int(height * scale))
    resized_img = img.resize(new_size, Image.LANCZOS)

    buffer = io.BytesIO()
    save_format = "JPEG" if image_format in ("jpeg", "jpg") else image_format.upper()
    resized_img.save(buffer, format=save_format)
    return buffer.getvalue()

def load_prompt() -> str:
    prompt_path = Path(__file__).parent / "prompts" / "analyze_image.txt"
    if not prompt_path.exists():
        logger.warning(f"Prompt file not found at {prompt_path}. Using default prompt.")
        return "Analyze the following image and provide insights."
    
    return prompt_path.read_text(encoding="utf-8")

def clean_response_text(response_text: str) -> str:
    """Strip surrounding whitespace and a Markdown code fence, if present."""
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        clean_text = clean_text.split("\n", 1)[1]
    if clean_text.endswith("```"):
        clean_text = clean_text.rsplit("```", 1)[0]
    return clean_text.strip()

def parse_and_validate_response(response_text: str) -> ImageAnalysisResult:
    # The model output can contain text read from the image (names, serial numbers, ...):
    # never put it in logs or error messages, only its length and the failing field names.
    try:
        data = json.loads(response_text.strip())
        return ImageAnalysisResult(**data)
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON response (length {len(response_text)})")
        raise ValueError("Bedrock returned invalid JSON") from None
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in e.errors(include_input=False, include_url=False)
        )
        logger.error(f"Validation error: {problems}")
        raise ValueError(f"Response validation failed: {problems}") from None
    except Exception as e:
        logger.error(f"Validation error: {type(e).__name__}")
        raise ValueError("Response validation failed") from None


def add_usage(total: dict, response: dict) -> None:
    """Add one Converse response's token usage and latency to the running total."""
    usage = response.get("usage", {})
    total["input_tokens"] += usage.get("inputTokens", 0)
    total["output_tokens"] += usage.get("outputTokens", 0)
    total["total_tokens"] += usage.get("totalTokens", 0)
    total["latency_ms"] += response.get("metrics", {}).get("latencyMs", 0)
    total["attempts"] += 1

def log_usage(model_id: str, usage: dict, image_bytes: int, succeeded: bool) -> None:
    """Log one structured line per request (token counts only: no image data, no model output)."""
    logger.info("bedrock_usage %s", json.dumps({
        "model_id": model_id,
        "image_bytes": image_bytes,
        "succeeded": succeeded,
        **usage,
    }))

def analyze_image(image_data: bytes, image_format: str) -> dict:
    # Trust the file content, not the Content-Type the client sent (image_format is only a hint).
    image_format = validate_image(image_data)
    try:
        image_data = resize_image_if_needed(image_data, image_format)
    except Exception:  # corrupt or truncated pixel data
        raise InvalidImageError("Image could not be decoded.") from None
    
    bedrock_client = boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_DEFAULT_REGION", "ap-northeast-1")
    )

    model_id = os.getenv("BEDROCK_MODEL_ID", "jp.anthropic.claude-haiku-4-5-20251001-v1:0")

    #generate request
    message ={
        "role": "user",
        "content": [
            {
                "text": load_prompt()
            },
            {
                "image": {
                    "source": {
                        "bytes": image_data
                    },
                    "format": image_format
                }
            }
     ]
    }

    messages = [message]

    inference_config = {
        "topP": 0.8
    }

    # The model occasionally breaks the output contract (e.g. "detail" over 50 chars).
    # Retry once so a one-off format slip does not surface as an error to the caller.
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_ms": 0, "attempts": 0}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = bedrock_client.converse(
            modelId = model_id,
            messages = messages,
            inferenceConfig = inference_config
        )
        add_usage(usage, response)  # every attempt is billed, including rejected ones
        clean_text = clean_response_text(response["output"]["message"]["content"][0]["text"])
        try:
            validated_result = parse_and_validate_response(clean_text)
            break
        except ValueError as e:
            if attempt == MAX_ATTEMPTS:
                log_usage(model_id, usage, len(image_data), succeeded=False)
                # Rejected attempts are still billed: let the caller (e.g. the evaluation) see them.
                e.usage, e.model_id = usage, model_id
                raise
            logger.warning(f"Output rejected (attempt {attempt}/{MAX_ATTEMPTS}), retrying: {e}")

    log_usage(model_id, usage, len(image_data), succeeded=True)
    return {
        "success": True,
        "analysis": validated_result,
        "model_used": model_id,
        "usage": usage
    }
