"""
FastAPI Gateway.

API layer chỉ nhận HTTP request, validate input và gọi PyTriton client.
Nó không load SentenceTransformer/FAISS trực tiếp, giúp gateway nhẹ và scale nhiều node dễ hơn.
"""

import asyncio
from functools import lru_cache
from typing import Dict

import requests
from fastapi import FastAPI, HTTPException
from loguru import logger

from app.client.client import VectorSearchClient
from app.common.config import (
    DEFAULT_FEATURE_NAME,
    FASTAPI_GPU_CALL_CONCURRENCY,
    FASTAPI_INFERENCE_TIMEOUT_S,
    FASTAPI_INIT_TIMEOUT_S,
    TRITON_GRPC_PORT,
    TRITON_HOST,
    TRITON_HTTP_PORT,
    get_model_name_by_feature,
    config,
)
from app.common.schemas import SearchRequest

app = FastAPI(title="PyTriton FAISS Vector Search API", version="1.0.0")

# Giới hạn số request đồng thời đi vào PyTriton từ mỗi API process.
# Nếu GPU server khỏe, bạn có thể tăng lên 4/8 sau khi benchmark.
gpu_call_semaphore = asyncio.Semaphore(FASTAPI_GPU_CALL_CONCURRENCY)


@lru_cache(maxsize=1)
def feature_model_map() -> Dict[str, str]:
    """Mapping feature endpoint -> model name PyTriton."""
    return get_model_name_by_feature()


@lru_cache(maxsize=32)
def get_client(model_name: str) -> VectorSearchClient:
    """
    Tạo/reuse VectorSearchClient theo model_name.

    lru_cache giúp mỗi model chỉ tạo client một lần trong một FastAPI process.
    """
    return VectorSearchClient(
        model_name=model_name,
        triton_host=TRITON_HOST,
        triton_port=TRITON_GRPC_PORT,
        inference_timeout_s=FASTAPI_INFERENCE_TIMEOUT_S,
        init_timeout_s=FASTAPI_INIT_TIMEOUT_S,
    )


@app.get("/health")
def health() -> dict:
    """
    Health check của FastAPI gateway.

    Kiểm tra được:
    - API process còn sống.
    - Mapping model hiện tại.
    - Triton HTTP health nếu gọi được.
    """
    triton_http_url = f"http://{TRITON_HOST}:{TRITON_HTTP_PORT}/v2/health/ready"
    triton_ready = False
    triton_error = None
    try:
        resp = requests.get(triton_http_url, timeout=2)
        triton_ready = resp.status_code == 200
    except Exception as exc:
        triton_error = str(exc)

    return {
        "status": "ok",
        "triton_host": TRITON_HOST,
        "triton_grpc_port": TRITON_GRPC_PORT,
        "triton_ready": triton_ready,
        "triton_error": triton_error,
        "default_feature_name": DEFAULT_FEATURE_NAME,
        "feature_model_map": feature_model_map(),
        "config": {
            "fastapi": config.get("fastapi", {}),
            "server": config.get("server", {}),
            "embedding": config.get("embedding", {}),
            "faiss": config.get("faiss", {}),
        },
    }


@app.post("/search")
async def search_default(req: SearchRequest) -> dict:
    """
    Search mặc định, dùng feature trong DEFAULT_FEATURE_NAME.

    Mặc định DEFAULT_FEATURE_NAME=data1.
    """
    return await search_by_feature(DEFAULT_FEATURE_NAME, req)


@app.post("/search/{feature_name}")
async def search_by_feature(feature_name: str, req: SearchRequest) -> dict:
    """
    Search theo feature/model.

    feature_name:
        Ví dụ `data1` hoặc `data2`.
        API sẽ map sang model PyTriton tương ứng, ví dụ `faiss_data1`.

    req:
        Request body chứa data1/top_k/include_text.
    """
    mapping = feature_model_map()
    logger.info(f"mapping : {mapping}")
    if feature_name not in mapping:
        raise HTTPException(
            status_code=404,
            detail={
                "error": f"Unknown feature_name={feature_name}",
                "available_features": list(mapping.keys()),
            },
        )

    model_name = mapping[feature_name]
    client = get_client(model_name)

    try:
        async with gpu_call_semaphore:
            # PyTriton ModelClient là blocking client, nên chạy trong threadpool để không block event loop.
            result = await asyncio.to_thread(
                client.search,
                query=req.data1,
                top_k=req.top_k,
                include_text=req.include_text,
            )
        return result
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
