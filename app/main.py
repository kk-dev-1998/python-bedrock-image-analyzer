import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from app.bedrock import analyze_image, InvalidImageError
from app.schemas import AnalysisResponse
from mangum import Mangum
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from app.constants import ErrorCode
from app.schemas import ErrorResponse

logger = logging.getLogger(__name__)

app =FastAPI(
    title = "Bedrock Image Analyzer",
    description = "Image analysis using AWS Bedrock API",
    version = "1.0.0"
)

def detect_image_format(content_type: str) -> str:
    format_map = {
        "image/jpeg": "jpeg",
        "image/jpg": "jpeg",
        "image/png": "png",
        "image/webp": "webp"
    }
    return format_map.get(content_type)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error_code=ErrorCode.VALIDATION_FAILED,
            # Field names only: str(exc) would echo the submitted values back.
            error_message="Invalid request format: " + ", ".join(
                ".".join(str(part) for part in err["loc"]) for err in exc.errors()
            )
        ).model_dump()
    )

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(
    file: UploadFile = File(...),
):
    #check file type
    supported_types = ["image/jpeg", "image/jpg", "image/png", "image/webp"]
    if file.content_type not in supported_types:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error_code=ErrorCode.INVALID_FILE_TYPE,
                error_message=f"Unsupported file type: {file.content_type}. Supported types are: {', '.join(supported_types)}"
            ).model_dump()
        )
    
    #check file size
    image_bytes = await file.read()
    if len(image_bytes) > 5 * 1024 * 1024:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error_code=ErrorCode.FILE_TOO_LARGE,
                error_message="File size exceeds the 5MB limit."
            ).model_dump()
        )
    
    image_format = detect_image_format(file.content_type)
    
    try:
        result = analyze_image(image_bytes, image_format)
        return AnalysisResponse(**result)
    except InvalidImageError as image_error:  # its message is fixed text, safe to return
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error_code=ErrorCode.INVALID_IMAGE,
                error_message=str(image_error)
            ).model_dump()
        )
    except ValueError:
        # Details (which may contain text read from the image) stay in the server log.
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error_code=ErrorCode.INVALID_JSON,
                error_message="The model output could not be validated. Please try again."
            ).model_dump()
        )
    except Exception:
        # AWS errors can contain role ARNs and account IDs: log them, do not return them.
        logger.exception("Unexpected error while analyzing an image")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error_code=ErrorCode.INTERNAL_ERROR,
                error_message="An unexpected error occurred."
            ).model_dump()
        )

handler = Mangum(app)