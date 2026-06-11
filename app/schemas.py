from pydantic import BaseModel


class TryOnResponse(BaseModel):
    request_id: str
    status: str
    image_base64: str        # base64-encoded PNG — use directly in <img src="data:image/png;base64,...">
    processing_time_seconds: float


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    pipeline_ready: bool


class ErrorResponse(BaseModel):
    error: str
    status_code: int
