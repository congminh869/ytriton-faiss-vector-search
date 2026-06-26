# PyTriton FAISS Vector Search

Project local hoàn chỉnh để chạy vector search bằng FAISS GPU/CPU fallback theo kiến trúc:

```text
FastAPI Gateway
  -> PyTriton Client gRPC
    -> PyTriton Server
      -> SentenceTransformer encode string data1
      -> FAISS IndexFlatIP search top_k
```

## Điểm chính

- Input API là string `data1` đã merge feature.
- Server PyTriton load `SentenceTransformer` và FAISS index một lần khi start.
- FAISS index lưu trên disk là CPU index, khi server start sẽ thử chuyển lên GPU bằng `faiss.index_cpu_to_gpu`.
- Nếu không có GPU hoặc FAISS GPU lỗi, tự fallback CPU.
- Cấu hình đọc từ `app/config/config.yaml`, sau đó override bằng biến môi trường giống style config OCR của bạn.
- Có sẵn demo CSV, chỉ cần chạy `bash run.sh`.

## Cấu trúc thư mục

```text
app/
  api/main.py              FastAPI gateway
  client/baseClient.py     Base PyTriton client có retry/recreate client
  client/client.py         Client gọi model FAISS search
  config/config.yaml       Config mặc định
  config/config.py         Đọc YAML + override bằng env
  common/config.py         Wrapper tương thích import cũ
  server/Model.py          Load SentenceTransformer + FAISS GPU/CPU
  server/infer.py          PyTriton batch infer wrapper
  server/TritonServer.py   Bind nhiều model FAISS vào PyTriton
  server/utils.py          Tensor input/output
scripts/
  generate_demo_data.py    Tạo demo CSV data1/data2
  build_faiss_index.py     Build một FAISS index từ CSV
  build_all_indexes.py     Build toàn bộ index khai báo trong config.yaml
  test_api.py              Test API
Dockerfile.api             Image cho FastAPI gateway
Dockerfile.server          Image cho PyTriton server/index builder
build_api.sh               Build + tag + push API image
build_server.sh            Build + tag + push server image
run_api.sh                 Chạy API container riêng
run_server.sh              Chạy server container riêng
run.sh                     Build demo data + index + start full stack
```

## Chạy nhanh local

```bash
unzip pytriton-faiss-vector-search-config.zip
cd pytriton-faiss-vector-search-config
bash run.sh
```

Sau khi chạy xong:

```bash
curl http://localhost:8000/health
```

Test search mặc định `data1`:

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"data1":"bank=A,amount=1000000,is_valid_font=1,crypto_address_count=2,total_bet_amount=500000","top_k":5,"include_text":true}'
```

Test search model `data2`:

```bash
curl -X POST http://localhost:8000/search/data2 \
  -H 'Content-Type: application/json' \
  -d '{"data1":"device=android,ip_risk=high,withdraw_count_1h=10,amount_ratio=4.2,blacklist_hit=1","top_k":5,"include_text":true}'
```

## Config YAML

File chính:

```text
app/config/config.yaml
```

Ví dụ:

```yaml
server:
  triton_host: triton-server
  triton_grpc_port: 8001
  default_feature_name: data1

embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2

faiss:
  use_gpu: true
  gpu_id: 0

vector_models:
  data1:
    enable: true
    model_name: faiss_data1
    csv_path: /workspace/data/demo_data1.csv
    index_path: /workspace/models/faiss/data1.index
    lookup_path: /workspace/models/faiss/data1_lookup.csv
    text_col: data1
    order_col: order_no
```

## Override bằng biến môi trường

Ví dụ chạy server dùng CPU:

```bash
FAISS_USE_GPU=false bash run.sh
```

Đổi model embedding:

```bash
EMBEDDING_MODEL_NAME=/workspace/models/eb bash run.sh
```

Đổi IP Triton khi chạy API ở node khác:

```bash
TRITON_HOST=10.8.1.10 bash run_api.sh
```

Một số env có sẵn:

```text
CONFIG_PATH
TRITON_HOST
TRITON_GRPC_PORT
TRITON_HTTP_PORT
DEFAULT_FEATURE_NAME
GPU_CALL_CONCURRENCY
INFERENCE_TIMEOUT_S
INIT_TIMEOUT_S
EMBEDDING_MODEL_NAME
EMBEDDING_BATCH_SIZE
FAISS_USE_GPU
FAISS_GPU_ID
DATA1_MODEL_NAME
DATA1_CSV_PATH
DATA1_INDEX_PATH
DATA1_LOOKUP_PATH
DATA2_MODEL_NAME
DATA2_CSV_PATH
DATA2_INDEX_PATH
DATA2_LOOKUP_PATH
VECTOR_MODELS_JSON
```

## Thêm model data3

Sửa `app/config/config.yaml`:

```yaml
vector_models:
  data3:
    enable: true
    model_name: faiss_data3
    csv_path: /workspace/data/demo_data3.csv
    index_path: /workspace/models/faiss/data3.index
    lookup_path: /workspace/models/faiss/data3_lookup.csv
    text_col: data1
    order_col: order_no
```

Sau đó build index và start lại:

```bash
bash run.sh
```

Endpoint mới sẽ là:

```text
POST /search/data3
```

## Build/push image

Không hardcode password trong script. Truyền qua env:

```bash
export HARBOR_USER='cw-ai-prod'
export HARBOR_PASSWORD='your-password'

bash build_api.sh v1.0.0
bash build_server.sh v1.0.0
```

Có thể đổi registry/project/image name:

```bash
REGISTRY=cw-aiharbor-aws.pzvtudj.com \
HARBOR_PROJECT=classify_ocr \
API_IMAGE_NAME=faiss-vector-api \
bash build_api.sh v1.0.0
```

## Chạy riêng server và API

Trước tiên cần có demo CSV và index:

```bash
docker compose build
docker compose run --rm index-builder python scripts/generate_demo_data.py
docker compose run --rm index-builder python scripts/build_all_indexes.py
```

Chạy server:

```bash
bash run_server.sh
```

Terminal khác chạy API:

```bash
TRITON_HOST=faiss-vector-server bash run_api.sh
```

## Response mẫu

```json
{
  "query": "bank=A,amount=1000000,...",
  "top_k": 5,
  "model_name": "faiss_data1",
  "used_gpu_faiss": true,
  "device": "cuda",
  "latency_ms": 5.123,
  "results": [
    {
      "rank": 1,
      "score": 0.98,
      "index_id": 123,
      "order_no": "DEMO000123",
      "text": "..."
    }
  ]
}
```
