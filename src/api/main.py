"""FastAPI backend for Text-to-ERD."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference.pipeline import (
    DEFAULT_NER_MODEL_DIR,
    DEFAULT_REL_MODEL_DIR,
    TextToERDPipeline,
)

app = FastAPI(
    title="Text-to-ERD API",
    version="0.1.0",
    description="Hybrid local DistilBERT + Deterministic Schema Engine API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateERDRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)


@lru_cache(maxsize=1)
def get_pipeline() -> TextToERDPipeline:
    return TextToERDPipeline()


@app.get("/api/health")
def health() -> dict[str, object]:
    ner_exists = DEFAULT_NER_MODEL_DIR.exists()
    rel_exists = DEFAULT_REL_MODEL_DIR.exists()
    if not (ner_exists and rel_exists):
        return {
            "status": "missing_models",
            "ner_model_present": ner_exists,
            "rel_model_present": rel_exists,
        }
    pipe = get_pipeline()
    return {
        "status": "ok",
        "device": str(pipe.device),
        "ner_model": str(DEFAULT_NER_MODEL_DIR),
        "rel_model": str(DEFAULT_REL_MODEL_DIR),
    }


@app.post("/api/generate-erd")
def generate_erd(req: GenerateERDRequest) -> dict[str, object]:
    try:
        pipe = get_pipeline()
        result = pipe.run(req.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    schema = result["relational_schema"]
    return {
        "extracted_facts": result["extracted_facts"],
        "relational_schema": schema,
        "sql_ddl": result["sql_ddl"],
        "mermaid_erd": result["mermaid_erd"],
        "unresolved_items": schema["unresolved_items"],
        "diagnostics": schema["diagnostics"],
    }
