"""
infer.py

PyTriton infer wrapper.
Nó nhận batch request từ Triton, gọi VectorSearchModel.search cho từng sample,
rồi trả về JSON bytes.
"""

import json
import traceback
from typing import List

import numpy as np
from loguru import logger
from pytriton.decorators import batch

from app.server.Model import VectorSearchModel


class VectorSearchInferWrapper:
    """
    Wrapper callable được truyền vào `triton.bind(infer_func=...)`.

    PyTriton sẽ gọi object này khi có request inference.
    Decorator `@batch` cho phép Triton gom nhiều request thành batch.
    """

    def __init__(self, model: VectorSearchModel) -> None:
        self._model = model

    @batch
    def __call__(self, data: np.ndarray, top_k: np.ndarray, include_text: np.ndarray) -> dict:
        """
        Hàm inference chính của PyTriton.

        data:
            Batch bytes array chứa query string.
            Mỗi sample là UTF-8 bytes của data1.

        top_k:
            Batch int32 array. Mỗi sample chứa số top_k.

        include_text:
            Batch int32 array. 1 nghĩa là trả thêm text, 0 là không.

        Return:
            Dict có key `response`, value là numpy object array chứa JSON bytes.
        """
        responses: List[bytes] = []

        batch_size = len(data)
        logger.info(f"Received batch size={batch_size} model={self._model.model_name}")

        for i in range(batch_size):
            try:
                query_bytes = data[i][0] if np.ndim(data[i]) > 0 else data[i]
                if isinstance(query_bytes, str):
                    query = query_bytes
                else:
                    query = query_bytes.decode("utf-8")

                k_value = int(np.ravel(top_k[i])[0])
                include_value = bool(int(np.ravel(include_text[i])[0]))

                result = self._model.search(
                    query=query,
                    top_k=k_value,
                    include_text=include_value,
                )
            except Exception as exc:
                logger.error(traceback.format_exc())
                result = {
                    "query": "",
                    "top_k": 0,
                    "model_name": self._model.model_name,
                    "used_gpu_faiss": self._model.used_gpu_faiss,
                    "error": str(exc),
                    "results": [],
                }

            responses.append(json.dumps(result, ensure_ascii=False).encode("utf-8"))

        return {"response": np.asarray(responses, dtype=object).reshape(-1, 1)}


def build_infer_func(model: VectorSearchModel) -> VectorSearchInferWrapper:
    """
    Factory function tạo infer wrapper cho một VectorSearchModel.

    Tách thành hàm riêng để TritonServer.py dễ đọc và dễ mở rộng nhiều model.
    """
    return VectorSearchInferWrapper(model=model)
