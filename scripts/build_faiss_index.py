"""
Build FAISS index từ CSV.

Script này là offline pipeline nhỏ:
CSV -> SentenceTransformer embedding -> normalize -> FAISS IndexFlatIP -> save index + lookup.
"""

import argparse
import os
from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from app.common.config import EMBEDDING_MODEL_NAME


def build_faiss_index(
    csv_path: str,
    index_path: str,
    lookup_path: str,
    text_col: str = "data1",
    order_col: str = "order_no",
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 64,
) -> None:
    """
    Build FAISS IndexFlatIP từ file CSV.

    csv_path:
        Đường dẫn CSV input. Cần có cột `data1`.

    index_path:
        Đường dẫn output FAISS index.

    lookup_path:
        Đường dẫn output lookup CSV.

    text_col:
        Cột text dùng để encode. Mặc định `data1`.

    order_col:
        Cột order_no dùng để trace kết quả search.

    embedding_model_name:
        Model SentenceTransformer dùng để encode text.

    batch_size:
        Batch size khi encode. Tăng batch_size sẽ nhanh hơn nhưng tốn RAM/GPU memory hơn.
    """
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df.rename(columns={
        order_col: "order_no"
    })
    df = df.rename(columns={
        text_col: "data1"
    })
    order_col= "order_no"
    text_col= "data1"
    df["label"] = 1
    if text_col not in df.columns:
        raise ValueError(f"CSV missing text column: {text_col}")

    if order_col not in df.columns:
        df[order_col] = [f"ROW{i:06d}" for i in range(len(df))]

    texts = df[text_col].fillna("").astype(str).tolist()
    print(f"Total texts: {len(texts)}")

    print(f"Loading SentenceTransformer: {embedding_model_name}")
    model = SentenceTransformer(embedding_model_name)

    print("Encoding embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(embeddings, dtype="float32")
    print(f"Vector shape: {vectors.shape}")

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    print(f"FAISS index ntotal={index.ntotal}, dim={dim}")

    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"Saved FAISS index: {index_path}")

    lookup_cols = [order_col, text_col]
    for extra_col in ["label"]:
        if extra_col in df.columns:
            lookup_cols.append(extra_col)

    lookup_df = df[lookup_cols].copy()
    lookup_df.rename(columns={text_col: "data1", order_col: "order_no"}, inplace=True)
    lookup_df["faiss_id"] = np.arange(len(lookup_df), dtype=np.int64)
    Path(lookup_path).parent.mkdir(parents=True, exist_ok=True)
    lookup_df.to_csv(lookup_path, index=False)
    print(f"Saved lookup CSV: {lookup_path}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", default="workspace/data/ngu-thi-vao.xxx_user_data_KY_data1.csv")
    parser.add_argument("--index-path", default="workspace/models/faiss/xxx_user_data_KY.index")
    parser.add_argument("--lookup-path", default="workspace/models/faiss/xxx_user_data_KY.csv")
    parser.add_argument("--text-col", default="cls_ocr.user_eb.data1")
    parser.add_argument("--order-col", default="cls_ocr.user_transition.order_no")
    parser.add_argument("--embedding-model-name", default=os.environ.get("EMBEDDING_MODEL_NAME", EMBEDDING_MODEL_NAME))
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    build_faiss_index(
        csv_path=args.csv_path,
        index_path=args.index_path,
        lookup_path=args.lookup_path,
        text_col=args.text_col,
        order_col=args.order_col,
        embedding_model_name=args.embedding_model_name,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
