# Multimodal Embeddings AI Inference

**API tạo embedding ảnh và văn bản, với mã nguồn và tài liệu của dự án được cấp phép MIT.** Xây dựng tính năng tìm kiếm ngữ nghĩa, tìm ảnh bằng văn bản và tìm ảnh tương đồng với [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) và [tencent/WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B).

[![CI](https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference/actions/workflows/ci.yml) [![Version](https://img.shields.io/badge/version-1.0.0-2563EB)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/license-MIT-16A34A)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-inference-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/) [![Modal L40S](https://img.shields.io/badge/Modal-NVIDIA%20L40S-111827)](https://modal.com/) [![Image and text](https://img.shields.io/badge/input-image%20%2B%20text-0F766E)](docs/API_CONTRACT.vi.md)

🌐 Ngôn ngữ / Language: [English](README.md) | **Tiếng Việt**

**Truy cập nhanh:** [Chạy thử mock](#thử-api-cục-bộ) · [Mở Demo trên Colab](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/main/notebooks/multimodal_embeddings_api_demo.ipynb) · [Mở Benchmark trên Colab](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/main/notebooks/multimodal_embeddings_benchmark.ipynb) · [Triển khai Modal](#triển-khai-trên-modal)

**Trang chủ deployment:** Truy cập `/` để xem trang giới thiệu API tự triển khai bằng tiếng Anh/Việt. `GET /health` và `GET /v1/models` công khai; metadata riêng từng model, jobs và inference vẫn yêu cầu Bearer token. Truy cập các trang này không khởi động GPU inference.

**Kiểm thử và xác minh:** Xem [chiến lược kiểm thử](docs/TESTING.vi.md) về coverage CPU, giới hạn của evidence, đánh giá chất lượng retrieval và phép thử GPU tùy chọn.

**Chọn notebook:** Demo minh họa ba cặp ảnh–văn bản và ma trận cosine 3 × 3; Benchmark đo độ trễ phục vụ API và request đồng thời có giới hạn, không đo độ chính xác tìm kiếm.

Bạn có thể sử dụng dự án trong ứng dụng của mình, tùy chỉnh theo nhu cầu và đóng góp cải tiến cho cộng đồng. Dự án gồm dịch vụ FastAPI, cấu hình triển khai trên Modal với một NVIDIA L40S worker riêng cho mỗi model, ví dụ HTTP client và notebook song ngữ cho Google Colab, Kaggle.

## Tính năng nổi bật

- API FastAPI thống nhất cho embedding văn bản và hình ảnh, hỗ trợ request đơn, batch và async jobs.
- Hai model độc lập với số chiều tùy chỉnh, checkpoint revision ghim và GPU worker có thể scale-to-zero.
- PostgreSQL lưu trạng thái/kết quả bền vững; Redis kiểm soát hạn mức phân tán. Request ID ổn định hỗ trợ polling và khôi phục chỉ đọc.
- API key theo client, cấu hình deployment qua biến môi trường, tài liệu và notebook song ngữ EN/VI.

## Tại sao sử dụng PostgreSQL và Redis?

PostgreSQL và Redis giải quyết những yêu cầu bổ trợ cho nhau về độ tin cậy và khả năng mở rộng của dịch vụ inference.

- **Lưu trữ kết quả bền vững:** Truy xuất kết quả embedding bất đồng bộ đã lưu thành công, độc lập với việc container khởi động lại hoặc client mất kết nối, tùy theo chính sách lưu giữ và backup.
- **Quản lý job bằng transaction:** Duy trì tính nhất quán giữa trạng thái job, quyền sử dụng tài nguyên và kết quả inference, giảm nguy cơ race condition.
- **Xử lý request theo nguyên tắc idempotency:** Request ID ổn định giúp tránh dispatch GPU trùng lặp và chi phí inference không cần thiết. Khôi phục request chưa rõ kết quả bằng truy vấn chỉ đọc thay vì tự động gửi lại.
- **Kiểm soát lưu lượng phân tán:** Redis chia sẻ hạn mức tốc độ và giới hạn request đồng bộ đang xử lý giữa các gateway containers.
- **Khả năng mở rộng theo chiều ngang:** Nhiều gateway instances có thể dùng chung cơ chế tiếp nhận; vẫn cần cấu hình capacity và ngân sách của nhà cung cấp.
- **Tính linh hoạt của hạ tầng:** Giao diện PostgreSQL và Redis tiêu chuẩn giảm sự phụ thuộc vào hệ thống lưu trữ riêng của nhà cung cấp; điều phối GPU vẫn dùng Modal.

Các thành phần này cải thiện độ tin cậy và khả năng điều phối tài nguyên mà không thay đổi model embedding, số chiều vector hay thuật toán tính độ tương đồng. Chúng không trực tiếp tăng tốc tính toán GPU hoặc nâng cao chất lượng embedding. Độ trễ end-to-end phụ thuộc deployment và cần được đo thực tế.

## Bắt đầu

| Bạn muốn | Bắt đầu tại | Cần chuẩn bị |
| --- | --- | --- |
| Khám phá API trên máy của mình | [Chạy thử cục bộ](#thử-api-cục-bộ) | Python 3.11–3.13, Git, curl và Bash; không cần GPU hay tài khoản Modal |
| Kết nối ứng dụng hoặc notebook | [Ví dụ HTTP](#gọi-api) hoặc [notebook tương tác](#trải-nghiệm-notebook) | URL và token của API đã triển khai |
| Vận hành dịch vụ inference riêng | [Triển khai trên Modal](#triển-khai-trên-modal) và [checklist lần đầu](docs/OPERATIONS.vi.md#triển-khai-lần-đầu-điều-kiện-và-trình-tự) | Tài khoản Modal có quota GPU/lưu trữ, PostgreSQL và Redis TLS |

![Thư viện ảnh mẫu và báo cáo cosine trong notebook](docs/assets/notebook-preview.svg)

*Bố cục notebook minh họa; không phải kết quả inference đo thực tế.*

## Thử API cục bộ

Trong Bash terminal, hoặc WSL trên Windows:

```bash
git clone https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference.git
cd Multimodal-Embeddings-AI-Inference
git checkout v1.0.0
bash scripts/setup.sh --quick
bash scripts/quickstart_mock.sh
```

Script khởi động API cục bộ tạm thời, gửi request có xác thực rồi tắt dịch vụ. Khi thành công, kết quả có `"pass": true` và `"backend": "mock"`. Chế độ này dùng vector mô phỏng để bạn khám phá API mà không cần tải model. Để tạo embedding bằng model, kết nối tới [deployment Modal](#triển-khai-trên-modal).

Để tự gửi request cục bộ, làm theo [hướng dẫn giữ mock server chạy](docs/CLIENT_INTEGRATION.vi.md#mock-server-cục-bộ).

## Bạn có thể xây dựng gì?

- **Tìm ảnh bằng văn bản:** tra cứu ảnh phù hợp với mô tả bằng ngôn ngữ tự nhiên.
- **Tìm ảnh tương đồng:** tìm các hình ảnh liên quan trong bộ sưu tập của bạn.
- **Ứng dụng đa phương thức:** bổ sung tìm kiếm ảnh và văn bản cho backend, thư viện ảnh hoặc quy trình RAG.

Lưu vector trong chỉ mục tìm kiếm hoặc cơ sở dữ liệu vector bạn chọn. Các vector dùng để so sánh cần được tạo từ cùng model, revision và cấu hình mã hóa tương thích.

## Model được hỗ trợ

| Tên đầy đủ trên Hugging Face | Mã API | Tham số | Số chiều hỗ trợ |
| --- | --- | ---: | --- |
| [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) | `qwen3-vl-embedding-8b` | 8B | 64–4096 |
| [tencent/WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B) | `wemm-embedding-9b` | 9B | 64, 128, 256, 512, 1024, 2048, 4096 |

Cả hai model mặc định trả về **1.024 chiều**. Không gian vector của chúng độc lập: không trộn embedding giữa các model, revision hoặc quy tắc tiền xử lý khác nhau.

## Kiến trúc

```text
Ứng dụng HTTPS ---> FastAPI Gateway (CPU / Bearer) ---> Redis (hạn mức)
                           |                 |
                     API đồng bộ       gửi/poll job async
                           |                 |
                           |            PostgreSQL (job/vector)
                           |                 |
                           |            CPU coordinator (heartbeat)
                           |                 |
                           +--------+--------+
                                    |
                               chọn model
                                    |
               +--------------------+---------------------+
               |                                          |
           Qwen GPU                                   WeMM GPU
               |                                          |
          Qwen Volume                                WeMM Volume
               |                                          |
  Qwen/Qwen3-VL-Embedding-8B                  tencent/WeMM-Embedding-9B
```

Mỗi GPU worker chỉ nạp model được phân công và scale-to-zero độc lập. Async jobs dùng CPU coordinator, trạng thái/kết quả PostgreSQL và recovery function có giới hạn. Redis kiểm soát hạn mức phân tán; sync và async dùng chung admission gate.

## Trải nghiệm notebook

[Mở trên Google Colab](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/main/notebooks/multimodal_embeddings_api_demo.ipynb) · [Tải hoặc xem notebook](notebooks/multimodal_embeddings_api_demo.ipynb) · [Hướng dẫn notebook](docs/NOTEBOOK_GUIDE.vi.md)

Chọn model, xem ba cặp dữ liệu mẫu rồi kết nối API để tạo embedding. Notebook chạy trên CPU và hiển thị báo cáo song ngữ với ma trận cosine 3 × 3: **hàng là ảnh, cột là văn bản**. Bạn có thể xem ảnh nhúng sẵn **không cần URL API hoặc token**. Ma trận ví dụ trong notebook không thay đổi; sau khi inference, cell Results hiển thị một ma trận kết quả riêng bên dưới. Đường dẫn ảnh tùy chỉnh thay đổi đầu vào inference. Bật `PREVIEW_CUSTOM_IMAGES=True` nếu muốn hiển thị thêm các ảnh đó trong output notebook. Người dùng Kaggle có thể import cùng file notebook này.

**Hai snapshot notebook:** Các liên kết nhanh phía trên mở notebook trên nhánh `main`. Để dùng snapshot mã nguồn được ghim tại `v1.0.0`, hãy mở [Demo](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/v1.0.0/notebooks/multimodal_embeddings_api_demo.ipynb) hoặc [Benchmark](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/v1.0.0/notebooks/multimodal_embeddings_benchmark.ipynb). Ở thời điểm phát hành này, tag và `main` chứa nội dung notebook giống nhau; nhánh `main` có thể thay đổi về sau.

**Run All an toàn:** Với `RUN_API_DEMO=False`, Demo Notebook chỉ preview, không chờ nhập, gửi HTTP hay chạy GPU, **kể cả khi đã cấu hình API credential**. Bật `RUN_API_DEMO=True` trong **Model configuration** để gọi API và GPU thực tế có thể phát sinh phí; nhập URL/token qua prompt ẩn hoặc dùng biến môi trường. Chạy lại sẽ dùng vector cache đã xác minh hoặc tiếp tục job cũ nếu có.

## Gọi API

Mọi ngôn ngữ hỗ trợ HTTP và JSON đều có thể sử dụng dịch vụ. Đặt `VISION_EMBEDDINGS_API_TOKEN` trong biến môi trường hoặc nơi quản lý secret. Ví dụ sau dùng API đồng bộ **để tương thích**; khi GPU cold-start nên dùng [API async](#tránh-gpu-inference-trùng-với-job-bất-đồng-bộ) bên dưới:

```bash
curl --fail-with-body --silent --show-error -X POST 'https://YOUR_DEPLOYMENT.modal.run/v1/embeddings' \
  -H "Authorization: Bearer $VISION_EMBEDDINGS_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"wemm-embedding-9b","text":"a mountain landscape","dimension":1024}'
```

Để gửi ảnh PNG trên máy (thay cho văn bản), truyền các byte Base64 thuần, không có tiền tố `data:`. Thay `example.png` bằng đường dẫn tới ảnh của bạn:

```bash
python3 - <<'PYTHON' | curl --fail-with-body --silent --show-error \
  'https://YOUR_DEPLOYMENT.modal.run/v1/embeddings' \
  -H "Authorization: Bearer $VISION_EMBEDDINGS_API_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path

print(json.dumps({
    "model": "wemm-embedding-9b",
    "image_base64": base64.b64encode(Path("example.png").read_bytes()).decode("ascii"),
    "dimension": 1024,
}))
PYTHON
```

Để ghi đè cấu hình theo model và từng request, truyền object JSON model_config. Các option được công bố tại GET /v1/models/{model_id}. Xem [hướng dẫn cấu hình model](docs/MODEL_CONFIGURATION.vi.md), [hướng dẫn client Python, Node.js và C#/.NET](docs/CLIENT_INTEGRATION.vi.md) và [hợp đồng API](docs/API_CONTRACT.vi.md). Giá trị mặc định 1024 chiều vẫn được giữ nguyên.

### Ví dụ response rút gọn

JSON minh họa đã rút gọn, không phải phản hồi đo thực tế. Các giá trị vector và độ trễ là ví dụ; vector thật có đủ 1.024 phần tử.

```json
{
  "model": "wemm-embedding-9b",
  "revision": "<checkpoint-revision>",
  "dimension": 1024,
  "vector": [0.0123, -0.0456, 0.0789],
  "normalized": true,
  "input_sha256": "<computed SHA-256 of the input>",
  "elapsed_ms": 152.4,
  "embedding_metadata": {
    "config_sha256": "<embedding configuration SHA-256>"
  }
}
```

Xem [schema API đầy đủ](docs/API_CONTRACT.vi.md).

## Tránh GPU inference trùng với job bất đồng bộ

Khi GPU cold-start, gửi [`POST /v1/embeddings/async`](docs/API_CONTRACT.vi.md#gpu-job-bất-đồng-bộ-cold-start-và-khôi-phục)
với `request_id` ổn định, rồi GET trạng thái bằng `job_id` trả về.
Notebook demo dùng chế độ này với Modal; `RUN_API_DEMO=True` cho phép gọi API/GPU thực tế có thể phát sinh phí, không cần công tắc phê duyệt thứ hai.

Có thể lấy lại kết quả khi checkpoint cục bộ đã xác minh hoặc bản ghi backend
vẫn còn. Runtime PostgreSQL lưu bản ghi bền vững; khả năng truy xuất phụ thuộc chính sách lưu giữ và backup của người vận hành. Bản ghi Modal Dict legacy có thể hết hạn khi không hoạt động. Nếu mất phản hồi submit **trước khi nhận job
ID**, hãy dùng endpoint chỉ đọc
`GET /v1/embeddings/jobs/by-request/{request_id}` bằng API key còn hiệu lực của cùng client ID ban đầu,
kể cả sau khi xoay key.
Nếu đã lưu job ID, tiếp tục GET trạng thái như thường lệ. Cả hai thao tác
đều không gọi GPU. Với `INDETERMINATE`, kiểm tra job và deployment log.
**Không tự POST lại**, kể cả cùng request ID, vì record hết hạn có thể
gây GPU work tính phí mới. Xem [hướng dẫn khôi phục](docs/OPERATIONS.vi.md#đối-soát-thủ-công-các-job-async-quá-hạn) và [độ tin cậy của job async](docs/ASYNC_RELIABILITY.vi.md).
Giữ cache chứa vector riêng tư.
API đồng bộ vẫn hoạt động để tương thích.

## Triển khai trên Modal

Chọn Workspace/Environment của bạn và dùng account PostgreSQL hiện có; không cần role/password mới. L40S là GPU mặc định có thể cấu hình. Local mock không cần PostgreSQL hoặc Redis.

1. Cài môi trường Python và Modal CLI:
```bash
source .venv/bin/activate
python -m pip install -e '.[modal]'
modal setup
```

2. Chọn [Workspace và Environment](docs/OPERATIONS.vi.md#chọn-workspace-và-environment-nhất-quán); nạp cấu hình riêng tư (DATABASE_URL, REDIS_URL, token ứng dụng) và các override tài nguyên/model.
3. [Khởi tạo database và tạo ba Secrets](docs/OPERATIONS.vi.md#cấu-hình-xác-thực), [tải hai checkpoint](docs/OPERATIONS.vi.md#tải-và-cố-định-checkpoint). Chỉ dùng `--fresh-install` nếu chưa có lịch sử.
4. [Deploy](docs/OPERATIONS.vi.md#triển-khai) bằng environment đã chọn:
```bash
modal deploy --env "$MODAL_ENVIRONMENT" modal_app.py
```

5. [Kiểm tra deployment](docs/OPERATIONS.vi.md#kiểm-tra-deployment) và dùng URL HTTPS trả về với client hoặc notebook.

Xem [quy trình triển khai đầy đủ](docs/OPERATIONS.vi.md#triển-khai-lần-đầu-điều-kiện-và-trình-tự) và [cấu hình lưu trữ/migration](docs/DURABLE_PRODUCTION.vi.md) nếu nâng cấp từ deployment có job lịch sử. Kiểm tra budget trước các thao tác cloud có phí.

## Đo hiệu năng phục vụ API

[Mở Benchmark trên Google Colab](https://colab.research.google.com/github/dangkhoa2016/Multimodal-Embeddings-AI-Inference/blob/main/notebooks/multimodal_embeddings_benchmark.ipynb) · [Notebook hiệu năng](notebooks/multimodal_embeddings_benchmark.ipynb) đo độ trễ warm, cold-start tùy chọn, định tuyến model và các đợt request đồng thời có giới hạn trên deployment của bạn. Kết quả được xuất thành báo cáo JSON để so sánh giữa các lần chạy.

**Full Benchmark:** [Báo cáo tiếng Việt](benchmarks/results/full-2026-11-19.vi.md) · [English report](benchmarks/results/full-2026-11-19.md) · [JSON gốc](benchmarks/results/full-2026-11-19.json) · [provenance và SHA-256](benchmarks/results/full-2026-11-19.provenance.json). Một phiên `full` liên tục hoàn tất 65/69 HTTP POST được phép, tạo 68 embedding items và xác nhận đủ năm nhóm phép đo. JSON lưu revision/configuration hashes của hai model, nhưng `client_source_commit` và `server_source_commit` vẫn không có và **chưa được chứng thực độc lập**. [Tải ZIP bằng chứng Full Benchmark](https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference/releases/download/v1.0.0/multimodal_embeddings_benchmark_evidence_2026-11-19.zip). Các lượt đo cũ vẫn được lưu độc lập trong repository.

**Lượt benchmark trước:** [Báo cáo tiếng Việt](benchmarks/results/full-2026-11-17.vi.md) · [English report](benchmarks/results/full-2026-11-17.md) · [dữ liệu JSON](benchmarks/results/full-2026-11-17.json) · [provenance](benchmarks/results/full-2026-11-17.provenance.json). Lần chạy đã hoàn tất 65 POST và 68 embedding item. Git SHA được đối chiếu với lịch sử deploy Modal; đây không phải chứng thực độc lập cho phần cứng GPU. Snapshot source của deployment lịch sử không được phân phối trong Release. Provenance công bố đã che URL deployment trực tiếp; bản gốc chưa chỉnh sửa được lưu ngoài repository.

[Các kết quả đo GPU trước đó](benchmarks/results/README.vi.md) gồm 35 POST benchmark và một lượt kiểm tra quá tải riêng với mười request. Báo cáo mô tả deployment đã được đo và liên kết tới dữ liệu JSON gốc.

Mặc định là `RUN_BENCHMARK=False`. Khi bật với cấu hình mặc định, notebook gửi **24 POST request**, gồm cả warm-up. Xem [hướng dẫn benchmark](benchmarks/README.vi.md) để chọn phép đo, xử lý khi ngắt và diễn giải kết quả.

**Lưu ý giao diện:** Colab có form gọn; Kaggle và các trình xem Jupyter khác có thể mở rộng các code cell dài. Hãy chạy tuần tự cell cấu hình và thực thi; không cần sửa helper code. Báo cáo benchmark có bố cục minh họa với giá trị không khả dụng; chỉ phản hồi API thực tế mới tạo số đo.

**Tệp tải về:** Xem [bản phát hành v1.0.0](https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference/releases/tag/v1.0.0) và [hướng dẫn kiểm tra checksum](benchmarks/README.vi.md#release-integrity).

## Đối tượng sử dụng và phạm vi dự án

Dự án mã nguồn mở này chủ yếu hướng đến nhà phát triển cá nhân, người nghiên cứu
và các nhóm muốn tự vận hành API embedding ảnh–văn bản. Đây là backend inference
do người sử dụng tự quản lý, **không phải** nền tảng SaaS doanh nghiệp hay ứng
dụng multi-tenant hoàn chỉnh.

API đã có các cơ chế **multi-client** nền tảng (API key riêng theo client,
giới hạn quyền xem async job, kiểm soát số job và rate-limit phân tán).
Những cơ chế này **không thay thế** quản lý tài khoản người dùng cuối, tổ chức,
phân quyền theo vai trò, đo lường và tính phí theo tenant, vận hành tập trung
hoặc kiểm chứng bảo mật theo từng deployment. Tổ chức có thể sử dụng và phát
triển mã nguồn MIT, kể cả cho mục đích thương mại, nhưng cần tự bổ sung và
kiểm chứng các tính năng phù hợp; model và dependency bên thứ ba vẫn có
điều khoản giấy phép riêng.

## Bảo mật và kiểm soát vận hành

Bạn triển khai dịch vụ trong tài khoản Modal của mình, sau đó kết nối ứng dụng hoặc notebook bằng URL HTTPS và API token. Khi vận hành thực tế, các biện pháp bảo vệ tùy chọn gồm API key được băm riêng cho từng client, cách ly kết quả job bất đồng bộ và giới hạn số GPU job đang chờ hoàn tất. Redis/Valkey dùng chung hạn mức tốc độ (tính theo số embedding) và giới hạn request đồng bộ đang xử lý giữa các CPU gateway; Modal deployment bắt buộc dùng cơ chế kiểm soát chung này. Xem [hướng dẫn vận hành Modal](docs/OPERATIONS.vi.md#rate-limit-phân-tán-và-bảo-vệ-gateway-khi-quá-tải) và [tài liệu Bảo mật](docs/SECURITY.vi.md) để cấu hình, giám sát và hiểu các giới hạn. Những biện pháp này không thay thế ngân sách hoặc giới hạn chi tiêu tại Workspace.

## Khi sử dụng dịch vụ

- Giữ API token ở backend ứng dụng. Với notebook, nhập credential qua prompt ẩn và xóa output trước khi chia sẻ.
- Cấu hình quyền truy cập và giới hạn chi phí cho deployment; xem [Vận hành](docs/OPERATIONS.vi.md#kiểm-soát-truy-cập-và-chi-phí).
- Đánh giá chất lượng retrieval bằng dữ liệu đại diện cho ứng dụng của bạn. Điểm cosine không phải phần trăm tin cậy.

## Tài liệu

| Nhu cầu | Hướng dẫn |
| --- | --- |
| Tích hợp client | [Ví dụ HTTP](docs/CLIENT_INTEGRATION.vi.md) · [Tài liệu API](docs/API_CONTRACT.vi.md) |
| Dùng Colab hoặc Kaggle | [Hướng dẫn notebook](docs/NOTEBOOK_GUIDE.vi.md) · [Benchmark hiệu năng](benchmarks/README.vi.md) |
| Triển khai và vận hành | [Checklist và vận hành](docs/OPERATIONS.vi.md#triển-khai-lần-đầu-điều-kiện-và-trình-tự) · [Lưu trữ model](docs/MODEL_VOLUMES.vi.md) |
| Xử lý sự cố | [Khắc phục lỗi](docs/TROUBLESHOOTING.vi.md) · [Kiểm tra deployment](docs/VERIFICATION.vi.md) |

## Đóng góp và hỗ trợ

Dự án hoan nghênh báo lỗi, ý tưởng tính năng, cải thiện tài liệu và đóng góp mã nguồn. Bạn có thể bổ sung ví dụ, bản dịch Anh–Việt, tích hợp ứng dụng hoặc hỗ trợ model.

Bắt đầu với [Hướng dẫn đóng góp](CONTRIBUTING.vi.md), [gửi issue](https://github.com/dangkhoa2016/Multimodal-Embeddings-AI-Inference/issues/new/choose) hoặc đọc [hướng dẫn hỗ trợ](.github/SUPPORT.md). Việc tham gia cộng đồng tuân theo [Quy tắc ứng xử](.github/CODE_OF_CONDUCT.md). Báo cáo lỗ hổng riêng theo [chính sách bảo mật](SECURITY.vi.md).

Xem [thông tin phát hành](CHANGELOG.vi.md) của phiên bản `1.0.0`.

## Giấy phép và tác giả

Mã nguồn và tài liệu do dự án sở hữu được cấp phép MIT. Model weights và dependency giữ giấy phép riêng; xem [Ghi chú giấy phép](LICENSE-NOTES.vi.md).

**Người duy trì:** Đăng Khoa · `i.am@dangkhoa.dev`.
