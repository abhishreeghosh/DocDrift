from __future__ import annotations

from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from docdrift.project import check_project

_STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="DocDrift local UI",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost"],
)
app.mount("/assets", StaticFiles(directory=_STATIC_DIR), name="assets")


class CheckRequest(BaseModel):
    project_path: str = Field(min_length=1, max_length=4096)
    docs: list[Annotated[str, Field(min_length=1, max_length=512)]] = Field(
        default_factory=lambda: ["README.md"],
        min_length=1,
        max_length=20,
    )

    @field_validator("project_path")
    @classmethod
    def project_path_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Project folder path cannot be blank.")
        return normalized


@app.middleware("http")
async def require_same_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin is not None:
        parsed_origin = urlsplit(origin)
        if (
            parsed_origin.scheme != request.url.scheme
            or parsed_origin.netloc != request.headers.get("host")
            or parsed_origin.path
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin requests are not allowed."},
            )
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/check")
def run_check(payload: CheckRequest) -> dict[str, object]:
    try:
        findings = check_project(Path(payload.project_path).expanduser(), payload.docs)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=400, detail=f"Could not inspect project: {error}") from error

    return {
        "count": len(findings),
        "findings": [finding.to_dict() for finding in findings],
    }
