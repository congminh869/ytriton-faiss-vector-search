"""
Pydantic schemas dùng cho FastAPI.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class SearchRequest(BaseModel):
    """
    Request body cho API search.

    data1:
        Chuỗi feature đã merge giống logic `_merge_cols_to_data1` trong code training cũ.
        Dù endpoint là `/search/data2`, field input vẫn đặt là `data1` để giữ format request đơn giản.

    top_k:
        Số lượng kết quả gần nhất muốn lấy từ FAISS.

    include_text:
        Nếu true, response trả thêm text/data1 gốc trong lookup CSV.
        Nếu false, response chỉ trả score/id/order_no để nhẹ payload.
    """

    data1: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    include_text: bool = False


class SearchResultItem(BaseModel):
    """Một kết quả trong top_k."""

    rank: int
    score: float
    index_id: int
    order_no: str
    text: Optional[str] = None


class SearchResponse(BaseModel):
    """Response chuẩn trả về từ API search."""

    query: str
    top_k: int
    model_name: str
    used_gpu_faiss: bool
    results: List[SearchResultItem]
