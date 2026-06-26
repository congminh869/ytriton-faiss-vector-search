"""
config.py

Đọc cấu hình từ file YAML, sau đó override bằng biến môi trường.
Style này giống file config.py trong hệ thống OCR hiện tại của bạn:
- yaml.safe_load(...) để có config mặc định.
- ENV_OVERRIDES map biến môi trường vào path trong config.
- apply_env_override(...) tự tạo nested dict nếu thiếu key.

Lợi ích:
- Chạy local chỉ cần sửa config.yaml.
- Deploy Docker/Swarm/K8s chỉ cần truyền biến môi trường.
- Không cần rebuild image khi đổi IP Triton, port, GPU id, model path, index path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import yaml
from loguru import logger


def str_to_bool(value: Any) -> bool:
    """
    Convert biến môi trường dạng string sang bool.

    value:
        Có thể là "1", "true", "yes", "y" để hiểu là True.
        Các giá trị khác hoặc None hiểu là False.
    """
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def apply_env_override(
    config_data: Dict[str, Any],
    path: Tuple[str, ...],
    raw_value: str | None,
    caster: Callable[[str], Any] = str,
) -> None:
    """
    Override một field trong config bằng biến môi trường.

    config_data:
        Dict config đã đọc từ YAML.

    path:
        Đường dẫn nested key cần sửa.
        Ví dụ: ("server", "triton_host") tương ứng config["server"]["triton_host"].

    raw_value:
        Giá trị string lấy từ os.environ. Nếu None thì bỏ qua.

    caster:
        Hàm ép kiểu, ví dụ int, str_to_bool, json.loads.
    """
    if raw_value is None:
        return

    try:
        value = caster(raw_value)
    except Exception:
        logger.warning(
            f"Cannot cast env value path={path} raw_value={raw_value!r}; fallback raw string"
        )
        value = raw_value

    d = config_data
    for key in path[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    d[path[-1]] = value


def _project_root() -> Path:
    """Trả về root project. Trong Docker là /workspace."""
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> Path:
    """
    Path mặc định của config.yaml.

    Có thể override bằng biến môi trường CONFIG_PATH.
    """
    env_path = os.environ.get("CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().with_name("config.yaml")


def load_yaml_config() -> Dict[str, Any]:
    """Đọc config YAML từ CONFIG_PATH hoặc app/config/config.yaml."""
    path = _default_config_path()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    logger.info(f"Loaded config from {path}")
    return data


# Map biến môi trường -> path trong config.yaml.
# Format giống code mẫu bạn gửi: ENV_NAME: ((path, to, key), caster)
ENV_OVERRIDES: Dict[str, Tuple[Tuple[str, ...], Callable[[str], Any]]] = {
    # Triton/API
    "TRITON_HOST": (("server", "triton_host"), str),
    "TRITON_GRPC_PORT": (("server", "triton_grpc_port"), int),
    "TRITON_HTTP_PORT": (("server", "triton_http_port"), int),
    "TRITON_METRICS_PORT": (("server", "triton_metrics_port"), int),
    "DEFAULT_FEATURE_NAME": (("server", "default_feature_name"), str),
    "FASTAPI_HOST": (("fastapi", "host"), str),
    "FASTAPI_PORT": (("fastapi", "port"), int),
    "FASTAPI_WORKERS": (("fastapi", "workers"), int),
    "GPU_CALL_CONCURRENCY": (("fastapi", "gpu_call_concurrency"), int),
    "INFERENCE_TIMEOUT_S": (("fastapi", "inference_timeout_s"), int),
    "INIT_TIMEOUT_S": (("fastapi", "init_timeout_s"), int),

    # Embedding/FAISS
    "EMBEDDING_MODEL_NAME": (("embedding", "model_name"), str),
    "EMBEDDING_BATCH_SIZE": (("embedding", "batch_size"), int),
    "FAISS_USE_GPU": (("faiss", "use_gpu"), str_to_bool),
    "FAISS_GPU_ID": (("faiss", "gpu_id"), int),
    "FAISS_INDEX_ROOT": (("faiss", "index_root"), str),

    # Override nhanh cho model data1
    "DATA1_ENABLE": (("vector_models", "data1", "enable"), str_to_bool),
    "DATA1_MODEL_NAME": (("vector_models", "data1", "model_name"), str),
    "DATA1_CSV_PATH": (("vector_models", "data1", "csv_path"), str),
    "DATA1_INDEX_PATH": (("vector_models", "data1", "index_path"), str),
    "DATA1_LOOKUP_PATH": (("vector_models", "data1", "lookup_path"), str),

    # Override nhanh cho model data2
    "DATA2_ENABLE": (("vector_models", "data2", "enable"), str_to_bool),
    "DATA2_MODEL_NAME": (("vector_models", "data2", "model_name"), str),
    "DATA2_CSV_PATH": (("vector_models", "data2", "csv_path"), str),
    "DATA2_INDEX_PATH": (("vector_models", "data2", "index_path"), str),
    "DATA2_LOOKUP_PATH": (("vector_models", "data2", "lookup_path"), str),
}


def apply_all_env_overrides(config_data: Dict[str, Any]) -> None:
    """Apply toàn bộ ENV_OVERRIDES vào config_data."""
    for env_name, (path, caster) in ENV_OVERRIDES.items():
        apply_env_override(config_data, path, os.environ.get(env_name), caster)

    # Override toàn bộ vector_models bằng JSON nếu cần scale nhiều model linh hoạt.
    # Ví dụ:
    # export VECTOR_MODELS_JSON='{"data3":{"enable":true,"model_name":"faiss_data3",...}}'
    raw_models_json = os.environ.get("VECTOR_MODELS_JSON")
    if raw_models_json:
        config_data["vector_models"] = json.loads(raw_models_json)


config: Dict[str, Any] = load_yaml_config()
apply_all_env_overrides(config)


@dataclass
class VectorModelConfig:
    """
    Cấu hình cho một FAISS model/search feature.

    feature_name:
        Tên endpoint logic, ví dụ data1 hoặc data2.

    model_name:
        Tên model bind trong PyTriton.

    csv_path:
        CSV input dùng khi build FAISS index offline.

    index_path:
        File FAISS index.

    lookup_path:
        CSV lookup map faiss_id -> order_no/data1.

    text_col:
        Cột text dùng để encode khi build index.

    order_col:
        Cột order_no dùng để trace kết quả search.
    """

    feature_name: str
    model_name: str
    csv_path: str
    index_path: str
    lookup_path: str
    text_col: str = "data1"
    order_col: str = "order_no"
    enable: bool = True


def parse_vector_models() -> List[VectorModelConfig]:
    """
    Parse config['vector_models'] thành list VectorModelConfig.

    Chỉ trả về model có enable=true.
    """
    raw = config.get("vector_models", {}) or {}
    models: List[VectorModelConfig] = []

    for feature_name, item in raw.items():
        if not isinstance(item, dict):
            continue
        if not bool(item.get("enable", True)):
            continue
        models.append(
            VectorModelConfig(
                feature_name=str(feature_name),
                model_name=str(item["model_name"]),
                csv_path=str(item.get("csv_path", "")),
                index_path=str(item["index_path"]),
                lookup_path=str(item["lookup_path"]),
                text_col=str(item.get("text_col", "data1")),
                order_col=str(item.get("order_col", "order_no")),
                enable=True,
            )
        )

    if not models:
        raise RuntimeError("No enabled vector model found in config['vector_models']")
    return models


def get_model_name_by_feature() -> Dict[str, str]:
    """Mapping feature_name -> PyTriton model_name."""
    return {m.feature_name: m.model_name for m in parse_vector_models()}


# Các biến tắt để code cũ import dễ hơn.
EMBEDDING_MODEL_NAME = str(config["embedding"]["model_name"])
EMBEDDING_BATCH_SIZE = int(config["embedding"].get("batch_size", 64))
TRITON_HOST = str(config["server"]["triton_host"])
TRITON_GRPC_PORT = int(config["server"]["triton_grpc_port"])
TRITON_HTTP_PORT = int(config["server"].get("triton_http_port", 8000))
TRITON_METRICS_PORT = int(config["server"].get("triton_metrics_port", 8002))
DEFAULT_FEATURE_NAME = str(config["server"].get("default_feature_name", "data1"))
FAISS_USE_GPU = bool(config["faiss"].get("use_gpu", True))
FAISS_GPU_ID = int(config["faiss"].get("gpu_id", 0))
FASTAPI_GPU_CALL_CONCURRENCY = int(config["fastapi"].get("gpu_call_concurrency", 4))
FASTAPI_INFERENCE_TIMEOUT_S = int(config["fastapi"].get("inference_timeout_s", 30))
FASTAPI_INIT_TIMEOUT_S = int(config["fastapi"].get("init_timeout_s", 60))
