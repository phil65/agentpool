"""Errors as Open Responses (and OpenAI's API) send them: ``{"error": {...}}``.

``type`` is one of the spec's error types (``invalid_request``, ``not_found``,
``server_error``, ``model_error``, ``too_many_requests``); ``code`` and ``param`` are
optional details.
"""

from typing import TYPE_CHECKING, Literal

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


if TYPE_CHECKING:
    from fastapi import FastAPI, Request


type ErrorType = Literal[
    "invalid_request", "not_found", "server_error", "model_error", "too_many_requests"
]


class ApiError(StarletteHTTPException):
    """An HTTP error with the spec's error object."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: ErrorType | None = None,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(status_code, message)
        self.message = message
        self.error_type: ErrorType = error_type or error_type_for(status_code)
        self.code = code
        self.param = param


def error_type_for(status_code: int) -> ErrorType:
    """The spec's error type of an HTTP status."""
    match status_code:
        case 404:
            return "not_found"
        case 429:
            return "too_many_requests"
        case code if code >= 500:  # noqa: PLR2004
            return "server_error"
        case _:
            return "invalid_request"


def error_body(
    message: str, error_type: ErrorType, *, code: str | None = None, param: str | None = None
) -> dict[str, dict[str, str | None]]:
    """The error object of a response."""
    return {"error": {"message": message, "type": error_type, "param": param, "code": code}}


def install_error_handlers(app: FastAPI) -> None:
    """Send every error of ``app`` as an error object (FastAPI's own: ``{"detail": ...}``)."""

    async def http_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        if isinstance(exc, ApiError):
            body = error_body(exc.message, exc.error_type, code=exc.code, param=exc.param)
        else:
            body = error_body(str(exc.detail), error_type_for(exc.status_code))
        return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)

    async def validation_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = [str(part) for part in first.get("loc", ()) if part != "body"]
        message = str(first.get("msg", "Invalid request"))
        param = ".".join(location) or None
        text = f"{param}: {message}" if param else message
        return JSONResponse(error_body(text, "invalid_request", param=param), status_code=400)

    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
