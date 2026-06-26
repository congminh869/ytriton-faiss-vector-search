"""
client.py

Client cụ thể cho vector search.
FastAPI sẽ dùng class này để gọi PyTriton server.
"""

import json
from typing import Any, Dict

import numpy as np

from app.client.baseClient import BaseTritonClient


class VectorSearchClient(BaseTritonClient):
    """
    PyTriton client cho model FAISS vector search.
    """

    def search(self, query: str, top_k: int = 5, include_text: bool = False) -> Dict[str, Any]:
        """
        Gửi query string sang PyTriton server.

        query:
            Chuỗi data1 đã merge feature.

        top_k:
            Số kết quả cần lấy.

        include_text:
            Nếu true, server trả thêm text gốc trong response.

        Return:
            Dict parse từ JSON bytes do PyTriton server trả về.
        """
        data_arr = np.asarray([query.encode("utf-8")], dtype=object)
        top_k_arr = np.asarray([int(top_k)], dtype=np.int32)
        include_text_arr = np.asarray([1 if include_text else 0], dtype=np.int32)

        result = self.infer_with_retry(data_arr, top_k_arr, include_text_arr)
        response_arr = result["response"]
        response_value = response_arr[0]

        if isinstance(response_value, np.ndarray):
            response_value = response_value[0]

        if isinstance(response_value, bytes):
            response_json = response_value.decode("utf-8")
        else:
            response_json = str(response_value)

        return json.loads(response_json)
