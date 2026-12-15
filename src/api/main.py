"""FastAPI backend for Text-to-ERD."""

from __future__ import annotations

from functools import lru_cache
import hmac
import math
import os
import threading
import time
from typing import Any, Literal
from urllib.parse import urlparse

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from src.engine import (
    generate_relational_schema,
    to_conceptual_mermaid_erd,
    to_mermaid_erd,
    to_sql_ddl,
)
from src.engine.schema_generator import apply_cardinality_overrides

from src.inference.pipeline import (
    TextToERDPipeline,
    resolve_effective_runtime_config,
)

CORS_ORIGINS_ENV_VAR = "TEXT_TO_ERD_CORS_ORIGINS"
DEFAULT_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

INTERNAL_API_SECRET_ENV_VAR = "TEXT_TO_ERD_INTERNAL_SECRET"
INTERNAL_API_SECRET_HEADER = "X-Internal-API-Secret"
BACKEND_CPU_MS_HEADER = "X-Backend-CPU-Ms"

MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB
MAX_REBUILD_ENTITIES = 60
MAX_REBUILD_ATTRIBUTES = 250
MAX_REBUILD_RELATIONSHIPS = 150
MAX_REBUILD_AMBIGUITIES = 150
MAX_REBUILD_OVERRIDES = 150
MAX_REBUILD_RAW_TEXT_CHARS = 5000

# Serializes ONNX/PyTorch inference within a single Python process so process-level
# CPU time (including ONNX Runtime C++ worker threads) is attributed accurately to
# the active request without cross-request double-counting or CPU/RAM thrashing.
_inference_lock = threading.Lock()


def _process_cpu_seconds() -> float:
    """Return cumulative user + system CPU seconds for the current process."""
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return float(usage.ru_utime + usage.ru_stime)
    return float(time.process_time())


def resolve_cors_origins(raw_origins: str | None = None) -> list[str]:
    """Parse and validate comma-separated CORS origins from TEXT_TO_ERD_CORS_ORIGINS."""
    raw = (
        raw_origins
        if raw_origins is not None
        else os.environ.get(CORS_ORIGINS_ENV_VAR, "")
    ).strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)

    origins: list[str] = []
    for item in raw.split(","):
        origin = item.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            raise ValueError(
                f"Wildcard '*' is not allowed in {CORS_ORIGINS_ENV_VAR}; "
                "specify explicit http:// or https:// origins."
            )
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"Invalid origin {origin!r} in {CORS_ORIGINS_ENV_VAR}; "
                "each origin must be a valid http:// or https:// origin."
            )
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError(
                f"Origin {origin!r} in {CORS_ORIGINS_ENV_VAR} must not include a path, query, or fragment."
            )
        origins.append(f"{parsed.scheme}://{parsed.netloc}")

    if not origins:
        raise ValueError(
            f"{CORS_ORIGINS_ENV_VAR} did not contain any valid origins."
        )
    return origins


class BodySizeLimitMiddleware:
    """Pure ASGI middleware enforcing a strict raw request-body byte limit (HTTP 413)."""

    def __init__(self, app: Any, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "")).upper()
        if method in ("POST", "PUT", "PATCH"):
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            content_length_raw = headers.get("content-length")
            if content_length_raw is not None:
                try:
                    content_length = int(content_length_raw.strip())
                except ValueError:
                    response = JSONResponse(
                        status_code=400,
                        content={"detail": "Invalid Content-Length header."},
                    )
                    await response(scope, receive, send)
                    return
                if content_length > self.max_body_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request body exceeds the {self.max_body_bytes // 1024} KB size limit."
                            )
                        },
                    )
                    await response(scope, receive, send)
                    return

            # Enforce limit on actual streamed bytes (handles chunked bodies without Content-Length)
            chunks: list[bytes] = []
            received_bytes = 0
            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    return
                if msg_type != "http.request":
                    continue
                body_chunk = message.get("body", b"") or b""
                received_bytes += len(body_chunk)
                if received_bytes > self.max_body_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request body exceeds the {self.max_body_bytes // 1024} KB size limit."
                            )
                        },
                    )
                    await response(scope, receive, send)
                    return
                chunks.append(body_chunk)
                if not message.get("more_body", False):
                    break

            full_body = b"".join(chunks)
            body_sent = False

            async def replay_receive() -> dict[str, Any]:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": full_body, "more_body": False}
                return {"type": "http.request", "body": b"", "more_body": False}

            await self.app(scope, replay_receive, send)
            return

        await self.app(scope, receive, send)


def verify_internal_api_secret(request: Request) -> None:
    """Validate X-Internal-API-Secret using constant-time comparison before model access."""
    expected = os.environ.get(INTERNAL_API_SECRET_ENV_VAR, "").strip()
    if not expected:
        if os.environ.get("VERCEL_ENV", "").strip().lower() == "production":
            raise HTTPException(
                status_code=503,
                detail="Backend authentication is not configured.",
            )
        return

    provided = request.headers.get(INTERNAL_API_SECRET_HEADER, "")
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: valid internal authentication is required.",
        )


app = FastAPI(
    title="Text-to-ERD API",
    version="0.1.0",
    description="Hybrid local DistilBERT + Deterministic Schema Engine API.",
)

# Register body-size middleware inside CORSMiddleware so CORS headers still apply to 413 responses.
app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=MAX_REQUEST_BODY_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=resolve_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateERDRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)


class RebuildSchemaRequest(BaseModel):
    extracted_facts: dict[str, Any]
    cardinality_overrides: dict[
        str, Literal["1:1", "1:N", "N:1", "M:N", "UNKNOWN"]
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bounds(self) -> RebuildSchemaRequest:
        facts = self.extracted_facts
        if not isinstance(facts, dict):
            raise ValueError("extracted_facts must be a JSON object.")

        list_limits: tuple[tuple[str, int], ...] = (
            ("entities", MAX_REBUILD_ENTITIES),
            ("attributes", MAX_REBUILD_ATTRIBUTES),
            ("relationships", MAX_REBUILD_RELATIONSHIPS),
            ("ambiguities", MAX_REBUILD_AMBIGUITIES),
        )
        for key, limit in list_limits:
            if key not in facts:
                continue
            value = facts[key]
            if not isinstance(value, list):
                raise ValueError(f"extracted_facts.{key} must be a list.")
            if len(value) > limit:
                raise ValueError(
                    f"extracted_facts.{key} exceeds maximum allowed count ({limit})."
                )
            for idx, item in enumerate(value):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"extracted_facts.{key}[{idx}] must be an object."
                    )

        input_block = facts.get("input")
        if input_block is not None:
            if not isinstance(input_block, dict):
                raise ValueError("extracted_facts.input must be an object.")
            raw_text = input_block.get("raw_text")
            if raw_text is not None:
                if not isinstance(raw_text, str):
                    raise ValueError("extracted_facts.input.raw_text must be a string.")
                if len(raw_text) > MAX_REBUILD_RAW_TEXT_CHARS:
                    raise ValueError(
                        f"extracted_facts.input.raw_text exceeds {MAX_REBUILD_RAW_TEXT_CHARS} characters."
                    )

        if len(self.cardinality_overrides) > MAX_REBUILD_OVERRIDES:
            raise ValueError(
                f"cardinality_overrides exceeds maximum allowed entries ({MAX_REBUILD_OVERRIDES})."
            )
        for rel_id in self.cardinality_overrides:
            if not isinstance(rel_id, str) or not rel_id.strip() or len(rel_id) > 128:
                raise ValueError(
                    "Each cardinality_overrides key must be a non-empty string up to 128 characters."
                )

        return self


@lru_cache(maxsize=1)
def get_pipeline() -> TextToERDPipeline:
    return TextToERDPipeline()


@app.get("/api/health")
def health() -> dict[str, object]:
    """Lightweight health check that reports the actual active architecture, runtime,
    and effective cardinality policy without triggering model loading."""
    models_loaded = bool(get_pipeline.cache_info().currsize > 0)
    if models_loaded:
        pipe = get_pipeline()
        rel_runtime = (
            pipe.factored_rel_runtime
            if pipe.rel_architecture == "factored"
            else pipe.inference_backend
        )
        return {
            "status": "ok",
            "inference_backend": pipe.inference_backend,
            "rel_architecture": pipe.rel_architecture,
            "rel_runtime": rel_runtime,
            "cardinality_policy": pipe.effective_cardinality_policy,
            "models_loaded": True,
            "ner_model": str(pipe.ner_model_dir),
            "rel_model": str(pipe.rel_model_dir),
        }

    try:
        cfg = resolve_effective_runtime_config()
    except ValueError as exc:
        return {
            "status": "configuration_error",
            "detail": str(exc),
        }

    backend = str(cfg["inference_backend"])
    rel_arch = str(cfg["rel_architecture"])
    rel_runtime = str(cfg["rel_runtime"])
    eff_policy = str(cfg["cardinality_policy"])
    ner_dir = cfg["ner_model_dir"]
    rel_dir = cfg["rel_model_dir"]

    if backend == "onnx":
        ner_exists = (ner_dir / "model.onnx").exists() and (ner_dir / "config.json").exists()
    else:
        ner_exists = ner_dir.exists()

    if rel_arch == "factored":
        if rel_runtime == "onnx":
            rel_exists = (
                (rel_dir / "model.onnx").exists()
                and (rel_dir / "factored_config.json").exists()
                and (rel_dir / "config.json").exists()
            )
        else:
            rel_exists = (
                (rel_dir / "factored_model.pt").exists()
                and (rel_dir / "factored_config.json").exists()
                and (rel_dir / "config.json").exists()
            )
    else:
        if backend == "onnx":
            rel_exists = (rel_dir / "model.onnx").exists() and (rel_dir / "config.json").exists()
        else:
            rel_exists = rel_dir.exists() and (rel_dir / "config.json").exists()

    if not (ner_exists and rel_exists):
        return {
            "status": "missing_models",
            "inference_backend": backend,
            "rel_architecture": rel_arch,
            "rel_runtime": rel_runtime,
            "cardinality_policy": eff_policy,
            "ner_model_present": ner_exists,
            "rel_model_present": rel_exists,
            "ner_model": str(ner_dir),
            "rel_model": str(rel_dir),
        }

    return {
        "status": "ok",
        "inference_backend": backend,
        "rel_architecture": rel_arch,
        "rel_runtime": rel_runtime,
        "cardinality_policy": eff_policy,
        "models_loaded": False,
        "ner_model": str(ner_dir),
        "rel_model": str(rel_dir),
    }


@app.post("/api/generate-erd")
def generate_erd(
    req: GenerateERDRequest,
    response: Response,
    _auth: None = Depends(verify_internal_api_secret),
) -> dict[str, object]:
    cpu_elapsed_ms = 0
    with _inference_lock:
        cpu_start = _process_cpu_seconds()
        try:
            pipe = get_pipeline()
            result = pipe.run(req.text)
        except (FileNotFoundError, RuntimeError) as exc:
            cpu_elapsed_ms = max(
                1, math.ceil((_process_cpu_seconds() - cpu_start) * 1000.0)
            )
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={BACKEND_CPU_MS_HEADER: str(cpu_elapsed_ms)},
            ) from exc
        except ValueError as exc:
            cpu_elapsed_ms = max(
                1, math.ceil((_process_cpu_seconds() - cpu_start) * 1000.0)
            )
            raise HTTPException(
                status_code=400,
                detail=str(exc),
                headers={BACKEND_CPU_MS_HEADER: str(cpu_elapsed_ms)},
            ) from exc
        else:
            cpu_elapsed_ms = max(
                1, math.ceil((_process_cpu_seconds() - cpu_start) * 1000.0)
            )

    response.headers[BACKEND_CPU_MS_HEADER] = str(cpu_elapsed_ms)
    schema = result["relational_schema"]
    return {
        "extracted_facts": result["extracted_facts"],
        "relational_schema": schema,
        "sql_ddl": result["sql_ddl"],
        "mermaid_erd": result["mermaid_erd"],
        "conceptual_mermaid_erd": result["conceptual_mermaid_erd"],
        "unresolved_items": schema["unresolved_items"],
        "diagnostics": schema["diagnostics"],
    }


@app.post("/api/rebuild-schema")
def rebuild_schema(
    req: RebuildSchemaRequest,
    _auth: None = Depends(verify_internal_api_secret),
) -> dict[str, object]:
    try:
        updated_facts = apply_cardinality_overrides(
            req.extracted_facts, req.cardinality_overrides
        )
        schema = generate_relational_schema(updated_facts)
        sql_ddl = to_sql_ddl(schema)
        mermaid_erd = to_mermaid_erd(schema)
        conceptual_mermaid_erd = to_conceptual_mermaid_erd(schema)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "extracted_facts": updated_facts,
        "relational_schema": schema,
        "sql_ddl": sql_ddl,
        "mermaid_erd": mermaid_erd,
        "conceptual_mermaid_erd": conceptual_mermaid_erd,
        "unresolved_items": schema["unresolved_items"],
        "diagnostics": schema["diagnostics"],
    }
