"""
Khai báo input/output Tensor cho PyTriton model.

Mình dùng output duy nhất là `response` dạng bytes chứa JSON string.
Cách này giúp response linh hoạt, dễ thêm field mà không phải đổi nhiều Tensor output.
"""

import numpy as np
from pytriton.model_config import Tensor

# Input:
# - data: chuỗi data1 encode UTF-8, dtype bytes.
# - top_k: int32, số kết quả cần lấy.
# - include_text: int32, 1=true, 0=false.
inputs = [
    Tensor(name="data", dtype=bytes, shape=(-1,)),
    Tensor(name="top_k", dtype=np.int32, shape=(-1,)),
    Tensor(name="include_text", dtype=np.int32, shape=(-1,)),
]

# Output:
# - response: JSON bytes. Mỗi sample trả về một JSON string.
outputs = [
    Tensor(name="response", dtype=bytes, shape=(-1,)),
]
