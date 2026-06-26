"""
baseClient.py

Base client gọi PyTriton bằng gRPC.
File này viết theo style BaseClient cũ của bạn nhưng đơn giản hóa cho vector search.
"""

import json
import threading
import time
import traceback
from typing import Any, Dict

import numpy as np
from loguru import logger
from pytriton.client import ModelClient

class BaseTritonClient:
    """
    Base PyTriton client có retry và recreate client khi lỗi kết nối.

    model_name:
        Tên model PyTriton cần gọi, ví dụ `faiss_data1`.

    triton_host:
        Hostname/IP của PyTriton server.

    triton_port:
        gRPC port của PyTriton server, mặc định 8001.

    inference_timeout_s:
        Timeout cho một request inference.

    init_timeout_s:
        Timeout chờ model ready khi khởi tạo client.
    """

    def __init__(
        self,
        model_name: str,
        triton_host: str = "localhost",
        triton_port: int = 8001,
        inference_timeout_s: int = 30,
        init_timeout_s: int = 30,
        n_retry: int = 3,
        sleep_retry: float = 0.3,
    ) -> None:
        self.model_name = model_name
        self.triton_host = triton_host
        self.triton_port = triton_port
        self.inference_timeout_s = inference_timeout_s
        self.init_timeout_s = init_timeout_s
        self.n_retry = n_retry
        self.sleep_retry = sleep_retry

        # Lock để tránh một thread đang infer thì thread khác close/recreate client.
        self._lock = threading.RLock()

        self.retry_errors = [
            "UNAVAILABLE",
            "Connection reset by peer",
            "DEADLINE_EXCEEDED",
            "NOT_FOUND",
            "not healthy",
            "INTERNAL",
            "Socket closed",
            "Broken pipe",
        ]

        self.client = None # type: ignore
        self.create_client()

    @property
    def url(self) -> str:
        """URL gRPC PyTriton."""
        return f"grpc://{self.triton_host}:{self.triton_port}"

    def create_client(self) -> None:
        """
        Tạo ModelClient.

        Không nên tạo client mới mỗi request vì sẽ tăng latency.
        Client được reuse và chỉ recreate khi lỗi retryable.
        """
        logger.info(f"Creating ModelClient url={self.url} model={self.model_name}")
        self.client:ModelClient = ModelClient(
            self.url,
            self.model_name,
            inference_timeout_s=self.inference_timeout_s,
            init_timeout_s=self.init_timeout_s,
        )

    def recreate_client(self) -> None:
        """
        Đóng client cũ và tạo client mới.

        Dùng khi gặp lỗi connection/socket/stub not healthy.
        """
        with self._lock:
            try:
                if self.client is not None:
                    self.client.close()
            except Exception:
                pass
            self.create_client()

    def should_retry(self, error_text: str) -> bool:
        """
        Kiểm tra lỗi có nên retry/recreate client không.
        """
        return any(err in error_text for err in self.retry_errors)

    def infer_raw(self, *inputs: Any) -> Dict[str, Any]:
        """
        Gọi infer_sample trực tiếp.

        inputs:
            Danh sách numpy input truyền vào PyTriton model.
        """
        with self._lock:
            return self.client.infer_sample(*inputs)

    def infer_with_retry(self, *inputs: Any) -> Dict[str, Any]:
        """
        Gọi Triton có retry.

        Nếu lỗi retryable, client sẽ recreate và thử lại.
        """
        last_error = None
        for attempt in range(self.n_retry):
            try:
                return self.infer_raw(*inputs)
            except Exception:
                error_text = traceback.format_exc()
                last_error = error_text
                logger.warning(
                    f"Triton infer failed model={self.model_name} "
                    f"attempt={attempt + 1}/{self.n_retry}\n{error_text}"
                )
                if self.should_retry(error_text):
                    self.recreate_client()
                    time.sleep(self.sleep_retry)
                    continue
                break

        raise RuntimeError(f"Triton inference failed: {last_error}")

    def close(self) -> None:
        """Đóng client khi service shutdown."""
        with self._lock:
            try:
                if self.client is not None:
                    self.client.close()
            except Exception:
                pass
