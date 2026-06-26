"""
Model.py

Module này chứa class VectorSearchModel.
Nhiệm vụ chính:
1. Load SentenceTransformer một lần khi PyTriton server start.
2. Load FAISS index từ file `.index`.
3. Thử chuyển FAISS index lên GPU bằng `faiss.index_cpu_to_gpu`.
4. Load lookup CSV để map FAISS id -> order_no/data1.
5. Nhận query string, encode thành vector, search top_k và trả JSON dict.
"""

import os
import time
from typing import Any, Dict, List

import faiss
import numpy as np
import pandas as pd
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer


class VectorSearchModel:
    """
    FAISS vector search model cho một feature cụ thể, ví dụ data1 hoặc data2.

    model_name:
        Tên model PyTriton, ví dụ `faiss_data1`.

    embedding_model_name:
        Tên/path model SentenceTransformer.
        Ví dụ `sentence-transformers/all-MiniLM-L6-v2` hoặc `/workspace/models/eb`.

    index_path:
        Đường dẫn file FAISS index CPU đã build sẵn.
        Khi start server, index này sẽ được load và thử chuyển lên GPU.

    lookup_path:
        Đường dẫn CSV chứa metadata: faiss_id, order_no, data1.

    gpu_id:
        GPU id muốn dùng. Mặc định 0.
    """

    def __init__(
        self,
        model_name: str,
        embedding_model_name: str,
        index_path: str,
        lookup_path: str,
        gpu_id: int = 0,
        use_gpu: bool = True,
    ) -> None:
        self.model_name = model_name
        self.embedding_model_name = embedding_model_name
        self.index_path = index_path
        self.lookup_path = lookup_path
        self.gpu_id = gpu_id
        self.use_gpu = use_gpu

        # Device của SentenceTransformer. Nếu torch thấy CUDA thì encode chạy GPU.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.embedding_model: SentenceTransformer | None = None
        self.index = None
        self.lookup_df: pd.DataFrame | None = None
        self.used_gpu_faiss = False
        self.index_total = 0
        self.dimension = 0

        self._load_all()

    def _load_all(self) -> None:
        """
        Load toàn bộ tài nguyên cần cho inference.

        Hàm này chỉ chạy một lần khi PyTriton server khởi tạo model.
        Không được load model/index trong từng request vì sẽ rất chậm và tốn GPU memory.
        """
        self._load_embedding_model()
        self._load_faiss_index()
        self._load_lookup_data()
        self._warmup()

    def _load_embedding_model(self) -> None:
        """
        Load SentenceTransformer.

        Model này dùng để biến string `data1` thành vector embedding.
        Vector được normalize để search bằng cosine similarity với FAISS IndexFlatIP.
        """
        logger.info(
            f"Loading SentenceTransformer model={self.embedding_model_name} device={self.device}"
        )
        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            device=self.device,
        )
        logger.info("SentenceTransformer loaded")

    def _load_faiss_index(self) -> None:
        """
        Load FAISS index từ disk và thử chuyển lên GPU.

        FAISS index lưu trên disk thường là CPU index.
        Khi server start, ta đọc CPU index trước:
            cpu_index = faiss.read_index(index_path)

        Sau đó thử chuyển lên GPU:
            gpu_index = faiss.index_cpu_to_gpu(resources, gpu_id, cpu_index)

        Nếu environment không có FAISS GPU hoặc không có GPU, hệ thống fallback CPU.
        """
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        logger.info(f"Loading FAISS CPU index from {self.index_path}")
        cpu_index = faiss.read_index(self.index_path)
        self.index_total = int(cpu_index.ntotal)
        self.dimension = int(cpu_index.d)

        if not self.use_gpu:
            logger.info("FAISS GPU disabled by config. Using CPU index.")
            self.index = cpu_index
            self.used_gpu_faiss = False
            return

        try:
            logger.info("Trying to move FAISS index to GPU...")
            resources = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(resources, self.gpu_id, cpu_index)
            self.used_gpu_faiss = True
            logger.info(
                f"FAISS GPU enabled. gpu_id={self.gpu_id}, ntotal={self.index_total}, dim={self.dimension}"
            )
        except Exception as exc:
            logger.warning(
                f"Cannot use FAISS GPU. Fallback to CPU. reason={repr(exc)}"
            )
            self.index = cpu_index
            self.used_gpu_faiss = False

    def _load_lookup_data(self) -> None:
        """
        Load lookup CSV.

        FAISS chỉ trả về index_id dạng int.
        File lookup giúp map index_id về order_no/data1 gốc để response dễ debug.
        """
        if not os.path.exists(self.lookup_path):
            raise FileNotFoundError(f"Lookup CSV not found: {self.lookup_path}")

        logger.info(f"Loading lookup CSV from {self.lookup_path}")
        self.lookup_df = pd.read_csv(self.lookup_path)
        logger.info(f"Lookup loaded rows={len(self.lookup_df)}")

    def _warmup(self) -> None:
        """
        Warmup model embedding và FAISS search.

        Lần inference đầu tiên thường chậm do CUDA/model lazy init.
        Warmup giúp request đầu tiên sau khi server ready ổn định hơn.
        """
        try:
            logger.info("Warmup VectorSearchModel...")
            _ = self.search("warmup query", top_k=1, include_text=False)
            logger.info("Warmup done")
        except Exception as exc:
            logger.warning(f"Warmup failed: {repr(exc)}")

    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode list string thành matrix vector float32.

        texts:
            Danh sách chuỗi data1 cần encode.

        batch_size:
            Batch size cho SentenceTransformer. Tăng batch_size có thể tăng throughput nhưng tốn GPU memory hơn.

        Return:
            numpy array shape=(n_texts, dim), dtype=float32, đã normalize.
        """
        if self.embedding_model is None:
            raise RuntimeError("Embedding model is not loaded")

        vectors = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype="float32")

    def search(self, query: str, top_k: int = 5, include_text: bool = False) -> Dict[str, Any]:
        """
        Search top_k vector gần nhất với query.

        query:
            Chuỗi data1 đã merge feature.

        top_k:
            Số kết quả cần trả.

        include_text:
            Nếu true, trả thêm data1 gốc của kết quả.

        Return:
            Dict JSON serializable theo format API yêu cầu.
        """
        if self.index is None:
            raise RuntimeError("FAISS index is not loaded")
        if self.lookup_df is None:
            raise RuntimeError("Lookup data is not loaded")

        started = time.time()
        safe_top_k = max(1, min(int(top_k), int(self.index_total)))

        query_vector = self.encode_texts([query])
        scores, ids = self.index.search(query_vector, safe_top_k)

        results: List[Dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), start=1):
            idx_int = int(idx)
            item: Dict[str, Any] = {
                "rank": rank,
                "score": float(score),
                "index_id": idx_int,
                "order_no": "N/A",
            }

            if 0 <= idx_int < len(self.lookup_df):
                row = self.lookup_df.iloc[idx_int]
                item["order_no"] = str(row.get("order_no", "N/A"))
                if include_text:
                    item["text"] = str(row.get("data1", ""))
            elif include_text:
                item["text"] = ""

            results.append(item)

        return {
            "query": query,
            "top_k": safe_top_k,
            "model_name": self.model_name,
            "used_gpu_faiss": self.used_gpu_faiss,
            "use_gpu_config": self.use_gpu,
            "device": self.device,
            "latency_ms": round((time.time() - started) * 1000, 3),
            "results": results,
        }

    def health(self) -> Dict[str, Any]:
        """
        Trả thông tin trạng thái model/index.

        Dùng cho endpoint /health và debug production.
        """
        return {
            "model_name": self.model_name,
            "embedding_model_name": self.embedding_model_name,
            "index_path": self.index_path,
            "lookup_path": self.lookup_path,
            "index_total": self.index_total,
            "dimension": self.dimension,
            "used_gpu_faiss": self.used_gpu_faiss,
            "use_gpu_config": self.use_gpu,
            "device": self.device,
        }
