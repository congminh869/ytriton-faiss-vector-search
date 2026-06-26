"""
TritonServer.py

Start PyTriton server và bind nhiều FAISS vector-search model.
Mỗi model có thể tương ứng một feature khác nhau: data1, data2, ...
"""

from loguru import logger
from pytriton.model_config import ModelConfig
from pytriton.triton import Triton, TritonConfig

from app.common.config import (
    EMBEDDING_MODEL_NAME,
    FAISS_GPU_ID,
    FAISS_USE_GPU,
    TRITON_GRPC_PORT,
    TRITON_HTTP_PORT,
    TRITON_METRICS_PORT,
    parse_vector_models,
)
from app.server.Model import VectorSearchModel
from app.server.infer import build_infer_func
from app.server.utils import inputs, outputs


class TritonServer:
    """
    Class server chính, style tương tự file TritonServer.py cũ của bạn.
    """

    def __init__(self) -> None:
        self.model_configs = parse_vector_models()
        self.models = []

    def __call__(self) -> None:
        """
        Start PyTriton server.

        Với mỗi config trong VECTOR_MODELS:
        1. Load VectorSearchModel.
        2. Tạo infer wrapper.
        3. Bind vào Triton với model_name riêng.
        4. Gọi triton.serve().
        """
        logger.info("Starting PyTriton FAISS Vector Search server")
        logger.info(f"Embedding model: {EMBEDDING_MODEL_NAME}")

        triton_config = TritonConfig(
            grpc_port=TRITON_GRPC_PORT,
            http_port=TRITON_HTTP_PORT,
            metrics_port=TRITON_METRICS_PORT,
        )

        with Triton(config=triton_config) as triton:
            for cfg in self.model_configs:
                logger.info(
                    f"Binding model feature={cfg.feature_name} model_name={cfg.model_name} "
                    f"index={cfg.index_path} lookup={cfg.lookup_path}"
                )

                model = VectorSearchModel(
                    model_name=cfg.model_name,
                    embedding_model_name=EMBEDDING_MODEL_NAME,
                    index_path=cfg.index_path,
                    lookup_path=cfg.lookup_path,
                    gpu_id=FAISS_GPU_ID,
                    use_gpu=FAISS_USE_GPU,
                )
                self.models.append(model)

                triton.bind(
                    model_name=cfg.model_name,
                    infer_func=build_infer_func(model),
                    inputs=inputs,
                    outputs=outputs,
                    config=ModelConfig(
                        batching=True,
                        max_batch_size=16,
                    ),
                )

            logger.info("All FAISS models bound. Serving...")
            triton.serve()


def main() -> None:
    """Entry point khi chạy `python -m app.server.TritonServer`."""
    TritonServer()()


if __name__ == "__main__":
    main()
