"""
Build toàn bộ FAISS index được khai báo trong app/config/config.yaml.

Luồng:
1. Đọc config.yaml.
2. Lấy danh sách vector_models enable=true.
3. Với mỗi model, build index từ csv_path -> index_path + lookup_path.

Có thể override bằng biến môi trường giống server/API:
- EMBEDDING_MODEL_NAME
- DATA1_CSV_PATH
- DATA1_INDEX_PATH
- DATA2_CSV_PATH
- VECTOR_MODELS_JSON
"""
from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from app.common.config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL_NAME, parse_vector_models
from scripts.build_faiss_index import build_faiss_index


def main() -> None:
    """Entry point build all vector indexes."""
    for cfg in parse_vector_models():
        if not cfg.csv_path:
            raise ValueError(f"csv_path is empty for feature={cfg.feature_name}")

        print("=" * 80)
        print(f"Build feature={cfg.feature_name} model={cfg.model_name}")
        print(f"csv_path={cfg.csv_path}")
        print(f"index_path={cfg.index_path}")
        print(f"lookup_path={cfg.lookup_path}")

        build_faiss_index(
            csv_path=cfg.csv_path,
            index_path=cfg.index_path,
            lookup_path=cfg.lookup_path,
            text_col=cfg.text_col,
            order_col=cfg.order_col,
            embedding_model_name=EMBEDDING_MODEL_NAME,
            batch_size=EMBEDDING_BATCH_SIZE,
        )


if __name__ == "__main__":
    main()
