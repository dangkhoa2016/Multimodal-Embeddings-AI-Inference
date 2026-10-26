# Triển khai và vận hành Modal

> **Kiến trúc hiện tại:** PostgreSQL lưu job/kết quả, Redis kiểm soát hạn mức. Modal Dict chỉ liên quan đến nâng cấp từ phiên bản legacy. Xem [lưu trữ bền vững](DURABLE_PRODUCTION.vi.md).

🌐 Ngôn ngữ / Language: [English](OPERATIONS.md) | **Tiếng Việt**

Các bước dưới đây hướng dẫn triển khai và vận hành **API Multimodal Embeddings AI Inference** trên Modal.

## Phạm vi triển khai và sử dụng trong doanh nghiệp

Đây là backend inference mẫu do người vận hành tự quản lý, phù hợp với nhu cầu
cá nhân và tự triển khai; **không phải** nền tảng SaaS nhiều người dùng hoặc
multi-tenant doanh nghiệp hoàn chỉnh. API key theo client, quyền sở hữu job
và giới hạn dùng chung ở gateway dùng để xác thực bên gọi API; chúng không
cung cấp tài khoản người dùng cuối, tổ chức, phân quyền theo vai trò, tính
phí theo tenant hay cam kết chất lượng dịch vụ. Không nên đồng nhất client ID
với một tenant doanh nghiệp được quản lý đầy đủ.

Tổ chức muốn cung cấp dịch vụ cho nhiều người dùng cần tự thiết kế và kiểm
chứng hệ thống định danh, ranh giới tenant, ingress có xác thực, hạn mức và
phân bổ chi phí theo client, audit/giám sát tập trung, ứng phó sự cố và khôi
phục vận hành. Xem [checklist bảo mật](SECURITY.vi.md#checklist-cho-người-vận-hành-production)
và đặt Workspace budget/spend limit bên dưới trước khi mở API cho bên ngoài.
Giấy phép MIT cho phép tái sử dụng, nhưng mức phù hợp với production phụ
thuộc từng deployment và giấy phép riêng của model/dependency.

### Điều hướng nhanh cho người vận hành

| Công việc | Bắt đầu tại | Tác động GPU/Secret |
| --- | --- | --- |
| Triển khai lần đầu | [Checklist cài đặt](#triển-khai-lần-đầu-điều-kiện-và-trình-tự) | Download/build có thể tính phí; GPU tests cần duyệt riêng |
| Tải checkpoint | [Tải và ghim model](#tải-và-cố-định-checkpoint) | CPU/storage từ xa |
| Cấu hình xác thực API, DB và Redis | [Xác thực](#cấu-hình-xác-thực) | Chỉ tạo hoặc cập nhật Secret theo thao tác chủ động |
| Cấp/xoay API key theo client | [Per-client keys](#api-key-riêng-theo-client-và-giới-hạn-async-jobs-bền-vững-tùy-chọn) | Stage offline trước; cập nhật Secret thủ công |
| Mở rộng CPU gateway | [Rate-limit phân tán](#rate-limit-phân-tán-và-bảo-vệ-gateway-khi-quá-tải) | Cần Redis/Valkey và deploy có kiểm soát |
| Xác minh deployment | [Kiểm tra](#kiểm-tra-deployment) | GPU tests riêng cần xác nhận chi phí |
| Điều tra async job bất định | [Đối soát thủ công](#đối-soát-thủ-công-các-job-async-quá-hạn) | Ưu tiên GET; không tự gửi GPU job lại |

[README tiếng Việt](../README.vi.md) mô tả cách thử API mock; tài liệu này dành cho **người vận hành**. [API contract](API_CONTRACT.vi.md) và [hướng dẫn client](CLIENT_INTEGRATION.vi.md) dành cho ứng dụng gọi endpoint đã triển khai.

### Tham chiếu cấu hình

`.env.example` chỉ là mẫu khởi chạy mock local, không phải cấu hình
production đầy đủ. Khi sử dụng nhiều client hoặc nhiều gateway, hãy tham khảo
[mục cấp API key](#api-key-riêng-theo-client-và-giới-hạn-async-jobs-bền-vững-tùy-chọn)
và [rate-limit phân tán](#rate-limit-phân-tán-và-bảo-vệ-gateway-khi-quá-tải).
Giá trị mặc định của `Settings.from_env()`:


Bảng dưới là mặc định Settings cục bộ. Modal có mặc định global async capacity là 3 và namespace Redis riêng (override tường minh vẫn được dùng); distributed admission là bắt buộc; xem [cấu hình deployment](DURABLE_PRODUCTION.vi.md).

| Biến | Mặc định |
| --- | --- |
| `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON` | `{}` |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL` | `8` |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT` | `2` |
| `VISION_EMBEDDINGS_MAX_CLIENT_EMBEDDINGS_PER_MINUTE` | `60` |
| `VISION_EMBEDDINGS_MAX_BODY_REQUESTS` | `8` |
| `VISION_EMBEDDINGS_DISTRIBUTED_RATE_LIMIT` | Tự động khi không đặt/để trống; `.env.example` đặt `0` |
| `REDIS_URL` | Chưa đặt |
| `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` | `multimodal-embeddings-v1` |
| `VISION_EMBEDDINGS_MAX_DISTRIBUTED_SYNC_INFLIGHT` | `4` |
| `VISION_EMBEDDINGS_MAX_DISTRIBUTED_CLIENT_SYNC_INFLIGHT` | `2` |
| `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS` | `1` (đặt lúc deploy) |

## Bảo mật và giám sát hoạt động

Dùng `GET /v1/ops/metrics` với **owner token** để xem tổng responses
theo HTTP status (đặc biệt 401/429/503), uptime và các lượt quan sát
trạng thái async jobs trong từng gateway. Counters reset khi restart,
không truy vấn Redis/PostgreSQL và **không** phản ánh số GPU job đang chạy
trên toàn hệ thống. Đối soát Modal logs, job store và spending records
để xác nhận chi phí và jobs thực tế. Giữ metrics response riêng tư.

```bash
python scripts/security_audit.py
python -m pytest -q tests/test_security_monitoring.py
```

Audit CPU kiểm tra các bất biến bảo mật tĩnh; regression tests kiểm
tra owner-only, token redaction, request errors an toàn và log không
chứa exception nhạy cảm. Xem [tài liệu Bảo mật](SECURITY.vi.md).
Vẫn cần kiểm tra Redis provider, mạng, dependency và live Modal riêng.

## Cấu trúc hệ thống

- FastAPI gateway CPU xác thực Bearer token; Redis kiểm soát hạn mức phân tán.
- PostgreSQL lưu trạng thái, kết quả và quyền tiếp nhận async job trong transaction. CPU coordinator và recovery function xử lý vòng đời job; client ngắt kết nối không tự hủy job.
- Mỗi model có GPU worker và Volume riêng. L40S là mặc định có thể cấu hình; GPU worker không nhận Secrets xác thực API, PostgreSQL hoặc Redis.
- Gateway sử dụng ba Secrets API/DB/Redis; coordinator và recovery chỉ dùng DB Secret. Model revisions được truyền bằng cấu hình không bí mật.

## Triển khai lần đầu: điều kiện và trình tự

Cần Python 3.11–3.13, Git, Bash, tài khoản Modal có quyền quản lý App/Volume/Secret, quota GPU và storage, PostgreSQL và Redis tương thích TLS. Có thể dùng database account hiện có; không cần tạo role/password mới. Không cần GPU cục bộ. Kiểm tra [budget và spend limit](https://modal.com/docs/guide/budgets) trước khi tải model hoặc chạy inference có phí.

1. [Cài đặt](#cài-đặt) và đăng nhập Modal.
2. [Chọn Workspace/Environment](#chọn-workspace-và-environment-nhất-quán); dùng nhất quán cho mọi tài nguyên.
3. [Nạp cấu hình riêng tư và khởi tạo database](#cấu-hình-xác-thực). Đặt các override Volume/revision trước khi tải checkpoint; chỉ dùng bootstrap fresh-install nếu chưa có lịch sử.
4. [Tải checkpoint](#tải-và-cố-định-checkpoint) đúng revision và [tạo ba Secrets](#tạo-ba-secrets-từ-biến-môi-trường).
5. [Triển khai](#triển-khai) và lấy URL từ Modal.
6. [Kiểm tra deployment](#kiểm-tra-deployment), bắt đầu bằng các GET chỉ đọc rồi mới gọi inference có phí.

Với hệ thống đã có job lịch sử, xem [lưu trữ bền vững và migration](DURABLE_PRODUCTION.vi.md) trước khi mở tiếp nhận mới. CLI deploy thành công không chứng minh model đã nạp hoặc inference đã chạy.

## Xử lý job async bị quá hạn

GPU có thể cần thời gian cấp tài nguyên và nạp checkpoint. Ưu tiên API async: giữ nguyên request ID, lưu job ID và dùng GET để theo dõi. Nếu mất phản hồi POST, tra cứu bằng request ID của cùng client; không tự gửi lại POST. `INDETERMINATE` biểu thị chưa xác định được kết quả, không phải thất bại chắc chắn. Xem [đặc tả API](API_CONTRACT.vi.md) và [khôi phục async](ASYNC_RELIABILITY.vi.md).

## Đối soát thủ công các job async quá hạn

Dùng [job inspector](../scripts/inspect_async_job.py) và endpoint GET với cùng client ID để kiểm tra job gốc. Đối chiếu logs của gateway/coordinator/GPU với bản ghi PostgreSQL; không xóa claim hoặc tự gán FAILED cho outcome chưa rõ. Recovery chỉ hoàn tất khi có bằng chứng kết quả đã lưu. Nếu không có bằng chứng, giữ trạng thái chưa xác định và điều tra. Không tự resubmit hoặc thay request ID. Với Modal Dict cũ, chỉ thao tác sau khi đã dừng writer và bảo toàn dữ liệu; xem [migration](DURABLE_PRODUCTION.vi.md).

## Tên định danh và quyền sở hữu tài nguyên

- Biến môi trường sử dụng tiền tố `VISION_EMBEDDINGS_` (ví dụ `VISION_EMBEDDINGS_API_TOKEN`).
- Python import package: `multimodal_embeddings_ai_inference`.
- Modal App: `multimodal-embeddings-ai-inference`.
- Modal Secret: `multimodal-embeddings-api`.
- Các Modal Volume: `multimodal-embeddings-qwen-weights` và `multimodal-embeddings-wemm-weights`.

Cấu hình `VISION_EMBEDDINGS_QWEN_VOLUME_NAME / VISION_EMBEDDINGS_WEMM_VOLUME_NAME` nhất quán cho cả quá trình tải checkpoint và inference trên GPU. Tạo ba Secrets API, DB và Redis theo mục cấu hình xác thực.

## Cài đặt

```bash
bash scripts/setup.sh
source .venv/bin/activate
python -m pip install -e '.[modal]'
python -m modal --version
python -m modal setup
```

Nhóm dependency `modal` cài cả Modal CLI và `python-dotenv`, cần để tạo Secret từ file dotenv. Helper dùng đúng Python interpreter đang chạy và kiểm tra package trước khi upload. Nếu thiếu dependency, kích hoạt virtual environment phù hợp và chạy lại `python -m pip install -e '.[modal]'`.

Các lệnh này chạy trên máy cục bộ mà không cần GPU; Modal thực hiện việc tải model và inference từ xa.

## Chọn Workspace và Environment nhất quán

Sau `modal setup`, xem Modal profile/Workspace đang được dùng và danh sách
Environment. Chọn **một Environment** trước khi tạo tài nguyên.
Biến `MODAL_ENVIRONMENT` được các lệnh Modal CLI kế thừa, kể cả các lệnh
`modal secret create` do helper xác thực gọi:

```bash
modal profile list
modal environment list
export MODAL_ENVIRONMENT="YOUR_ENVIRONMENT"
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
modal config show --redact
```

Thay `YOUR_ENVIRONMENT` bằng tên Environment có thật trong danh sách.
Profile đang hoạt động chọn Workspace; không đổi profile hoặc
`MODAL_ENVIRONMENT` giữa chừng. App, Secret và Volume được tìm theo
Environment; tải checkpoint ở nơi này nhưng deploy ở nơi khác sẽ dẫn đến
thiếu tài nguyên. Xem [tài liệu Modal Environments](https://modal.com/docs/guide/environments).

## Tải và cố định checkpoint

Đặt các biến VISION_EMBEDDINGS_QWEN_VOLUME_NAME, VISION_EMBEDDINGS_WEMM_VOLUME_NAME và hai biến revision trước khi tải nếu muốn đổi giá trị mặc định; dùng cùng cấu hình khi deploy.

```bash
modal run --env "$MODAL_ENVIRONMENT" modal_models.py --selection both
```

Lưu revision bất biến cho [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) và [tencent/WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B). Các revision đã được xác minh là:

- `Qwen/Qwen3-VL-Embedding-8B`: `2c4565515e0f265c6511776e7193b22c0968ddc7`.
- `tencent/WeMM-Embedding-9B`: `00c52839de57a6d4fd5b78cf5522ccf0ac8ea482`.

Các SHA xác định snapshot model upstream công khai, **không phải access token**. Không tự ý thay bằng nhánh `main` có thể thay đổi khi cần tái lập kết quả.

Hai hàm tải model chỉ in `READY <repository> @ <SHA-40-ký-tự> -> <volume>`
khi đã tải snapshot và commit Volume thành công. Đối chiếu **cả hai**
dòng và sử dụng **chính xác các SHA đó** khi tạo Secret; không đoán theo
nhánh `main`. Bước này **không** khởi động GPU L40S và chưa chứng minh
model có thể được nạp. Nếu tải lỗi, kiểm tra log Modal, dung lượng storage
và quyền truy cập model trước khi đổi revision hoặc thử lại.

## Tái lập môi trường dependency GPU

CPU gateway và hai GPU worker Qwen/WeMM sử dụng môi trường Python độc lập. Dependency của worker được khóa trong [bộ Qwen](../constraints/gpu-qwen.txt) và [bộ WeMM](../constraints/gpu-wemm.txt); các yêu cầu trực tiếp để chỉnh sửa nằm trong file `.in` tương ứng. Hai model cố ý sử dụng các phiên bản Transformers và Hugging Face Hub khác nhau.

Khi thực sự cần cập nhật bộ khóa, chạy các lệnh `uv` sau trên máy đáng tin cậy, xem xét diff, rồi kiểm tra inference GPU trên môi trường mới để gắn đúng cấu hình với báo cáo hiệu năng:

```bash
uv pip compile constraints/gpu-qwen.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 --no-header --no-annotate -o constraints/gpu-qwen.txt
uv pip compile constraints/gpu-wemm.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 --no-header --no-annotate -o constraints/gpu-wemm.txt
```

Các bộ khóa dành cho **Python 3.11 / Linux x86_64**. Việc giải quyết dependency không đồng nghĩa với xác minh hoạt động GPU và không bảo đảm nội dung wheel giống nhau giữa các package index. Sau khi triển khai, lưu danh sách gói đã cài (`pip freeze`), môi trường CUDA/GPU, source SHA và revision model cùng kết quả kiểm tra GPU để tái lập môi trường khi xử lý sự cố. Không công khai API token hoặc dữ liệu riêng tư.

## Cấu hình xác thực

### Cấu hình riêng tư và khởi tạo

Chuẩn bị file cấu hình riêng tư bên ngoài repository, chỉ người sở hữu đọc được, chứa `DATABASE_URL`, `REDIS_URL` và `VISION_EMBEDDINGS_API_TOKEN` (token ứng dụng tối thiểu 32 ký tự; dùng token hiện có hoặc tạo mới trong secret manager). Dùng URI TLS cho database/Redis. Không dùng Modal CLI token làm Bearer token. Nạp các override không bí mật trước khi bootstrap, tải checkpoint và deploy. File nạp bằng Bash phải có cú pháp shell hợp lệ, URI được đặt trong dấu nháy; không dùng file dotenv JSON của công cụ client key làm shell script.

Đặt `TOKEN_FILE` bằng đường dẫn file cấu hình **đáng tin cậy**, `MODAL_ENVIRONMENT` bằng environment đã chọn. Ví dụ dưới dành cho cài đặt mới; không ghi đè Secret hiện có. Nếu đã có một phần tài nguyên, chỉ tạo phần còn thiếu và giữ nguyên nội dung API Secret/client registry.

```bash
# Đặt đường dẫn tới file cấu hình riêng tư đáng tin cậy.
TOKEN_FILE="/path/to/private-config.env"
set -a
source "$TOKEN_FILE"
set +a
python scripts/bootstrap_database.py --fresh-install
```

Không chạy lại bootstrap trên schema đã có. Không dùng `--fresh-install` nếu có lịch sử; xem [migration](DURABLE_PRODUCTION.vi.md).

### Tạo ba Secrets từ biến môi trường

```bash
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
python - <<'PYCODE'
import os
import modal

environment = os.environ["MODAL_ENVIRONMENT"]
api_name = os.getenv("VISION_EMBEDDINGS_API_SECRET_NAME",
                    os.getenv("VISION_EMBEDDINGS_MODAL_SECRET_NAME",
                              "multimodal-embeddings-api"))
bindings = [
    (api_name, "VISION_EMBEDDINGS_API_TOKEN"),
    (os.getenv("VISION_EMBEDDINGS_DB_SECRET_NAME",
               "multimodal-embeddings-durable-db"), "DATABASE_URL"),
    (os.getenv("VISION_EMBEDDINGS_REDIS_SECRET_NAME",
               "multimodal-embeddings-durable-redis"), "REDIS_URL"),
]
if len({name for name, _ in bindings}) != len(bindings):
    raise SystemExit("Choose three distinct Secret names.")
values = {key: os.environ[key] for _, key in bindings}
if not all(values.values()) or len(values["VISION_EMBEDDINGS_API_TOKEN"]) < 32:
    raise SystemExit("Configure nonempty URLs and an application token (32+ characters).")
for name, key in bindings:
    modal.Secret.objects.create(
        name, {key: values[key]}, allow_existing=False,
        environment_name=environment,
    )
    print("Created:", name)
PYCODE
```

Mỗi Secret chỉ nhận đúng giá trị cần thiết. Model revisions và tên Volume lấy từ cấu hình deployment, không cần Secret thứ tư. Lưu token trong secret manager cho client/notebook, không chia sẻ toàn bộ file. Các lệnh tạo Secret không phải một transaction chung; kiểm tra tài nguyên đã có nếu lệnh bị ngắt.

Helper `scripts/create_modal_secret.py` phục vụ thiết kế revision Secret legacy, không cần chạy cho cài đặt mới. Nếu đang quản lý client keys, giữ nguyên file credential/registry và cập nhật API Secret theo mục dưới.

## API key riêng theo client và giới hạn async jobs bền vững (tùy chọn)

Bearer token cũ tiếp tục dùng được cho client `owner`. Với các ứng dụng/khách hàng độc lập, cấu hình biến môi trường **chỉ ở gateway** `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON` dưới dạng JSON ánh xạ client ID ổn định (2–64 ký tự chữ/số/gạch dưới/gạch ngang) tới danh sách 1–4 mã băm SHA-256 viết thường. Ví dụ: `{"client_a":["<64-HEX-SHA256>"]}`. Tạo token ngẫu nhiên mạnh riêng cho mỗi client, tính SHA-256 tại máy quản trị, chỉ gửi **token gốc** cho đúng client qua secret manager và giữ mã băm trong cấu hình gateway. Không đưa API token hoặc client registry vào Secret của GPU worker. Registry lỗi, digest trùng hoặc dùng client ID dành riêng `owner` sẽ khiến gateway từ chối khởi động.

**Quản lý API key offline (không dùng mạng/GPU):** Hai công cụ dòng lệnh chỉ xử lý trên máy quản trị. `scripts/manage_client_keys.py` duy trì registry JSON chỉ chứa digest SHA-256, quyền 0600; mỗi token gốc mới được lưu vào một file 0600 riêng và không bao giờ bị ghi đè hoặc in ra terminal. Client ID không thay đổi khi xoay key. Thư mục chứa credential bắt buộc có quyền 0700.

```bash
# Helper cấu hình trước đó đã in đường dẫn file owner credential.
OWNER_CREDENTIAL_FILE="/duong/dan/do/helper/hien/thi"
KEY_DIR="$(dirname "$OWNER_CREDENTIAL_FILE")"
API_SECRET_NAME="${VISION_EMBEDDINGS_API_SECRET_NAME:-${VISION_EMBEDDINGS_MODAL_SECRET_NAME:-multimodal-embeddings-api}}"
# Lệnh minh họa: người quản trị chủ động chạy trên máy tin cậy.
python scripts/manage_client_keys.py create --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --token-out "$KEY_DIR/client-a.key"
python scripts/manage_client_keys.py rotate --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --token-out "$KEY_DIR/client-a-new.key"
python scripts/manage_client_keys.py inspect --registry "$KEY_DIR/client-keys.json"
# Sau khi đã cấp key mới và áp dụng cấu hình, thu hồi digest cũ:
python scripts/manage_client_keys.py revoke-key --client-id client_a \
  --registry "$KEY_DIR/client-keys.json" --digest '<OLD_KEY_SHA256_HEX>'
# Thu hồi tất cả: revoke-client --client-id client_a --confirm-revoke-all
```

`scripts/client_registry_bundle.py` đọc file cấu hình chỉ dành cho API do bạn giữ (Bearer token chủ sở hữu, hai revision ghim và các cấu hình API cần bảo toàn; không chứa DATABASE_URL hoặc REDIS_URL), hợp nhất registry client hiện có, bảo toàn các biến owner `VISION_EMBEDDINGS_*` khác, rồi tạo **file dotenv 0600 mới** nằm ngoài Git repository. Công cụ không gọi Modal, không ghi đè Secret đang chạy và không tiết lộ credential. Nếu thiếu registry và file owner cũng không chứa registry, lệnh sẽ từ chối trừ khi người vận hành chủ động truyền `--confirm-empty-registry`; không âm thầm coi thiếu registry là quyết định thu hồi khách hàng.

```bash
python scripts/client_registry_bundle.py --owner-file "$OWNER_CREDENTIAL_FILE" \
  --registry "$KEY_DIR/client-keys.json" --output "$KEY_DIR/gateway-next.env"
# Tự kiểm tra file riêng tư: token cũ, hai model revision và toàn bộ client.
# Chỉ sau khi operator đồng ý mới cập nhật Modal Secret hiện có:
# modal secret create --env "$MODAL_ENVIRONMENT" --from-dotenv "$KEY_DIR/gateway-next.env" \
#   --force "$API_SECRET_NAME"
```

Helper `scripts/create_modal_secret.py --force` cơ bản **không tự bảo toàn** registry đã thêm từ bên ngoài; không chạy lại sau khi có client nếu chưa khôi phục cấu hình đầy đủ. Thay đổi Modal Secret không áp dụng ngay cho container đang chạy: người vận hành cần tự deploy/khởi động lại khi thích hợp và kiểm tra credential mới theo đường chỉ đọc trước khi chạy GPU. **Không dùng Bash `source` với dotenv chứa JSON** vì shell có thể làm mất dấu nháy; chỉ truyền file cho công cụ đọc dotenv. Không commit owner file, staged dotenv hoặc raw token.

Xoay key: thêm digest mới vào cùng client ID, cấp token mới qua kênh riêng, sau đó bỏ digest cũ và cập nhật Secret. Thu hồi key: xóa các digest tương ứng. Job đã nhận gắn với **client ID ổn định**, không gắn với token cụ thể, nên đổi key không gây tạo lại embedding. Client đã bị thu hồi không truy cập được job. Record cũ chưa có `client_id` chỉ dành cho `owner`.

Giới hạn async trong Modal mặc định là global 3 và mỗi client 2; cấu hình qua `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL` / `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT`, phải khớp contract PostgreSQL khi bootstrap và deploy. PostgreSQL đặt chỗ global/client và ghi trạng thái/kết quả theo transaction. Job chưa rõ outcome không được tự giải phóng hoặc gửi lại. HTTP 429 có nghĩa là hết hạn mức hoặc năng lực; không đổi request ID để lách quota. Redis kiểm soát rate và sync concurrency; budget của Workspace vẫn cần thiết.

## Rate-limit phân tán và bảo vệ gateway khi quá tải

**Modal deployment:** Redis/Valkey TLS là thành phần bắt buộc của runtime phân tán, kể cả khi dùng một gateway. Dùng DB Redis dành cho dịch vụ và `REDIS_URL` trong Redis Secret riêng. `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` có mặc định của deployment trong [modal_app.py](../modal_app.py); giữ nguyên namespace khi nâng cấp cùng Redis. `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS` là cấu hình deploy-time. Local mock không yêu cầu Redis; `.env.example` là cấu hình local, không sao chép nguyên trạng vào production.

Các giới hạn tốc độ và sync inflight lấy từ cấu hình ứng dụng; không vô hiệu hóa distributed limiter khi chạy Modal. Dùng URI `rediss://` cho Redis từ xa. Không mang cấu hình local-only `VISION_EMBEDDINGS_DISTRIBUTED_RATE_LIMIT=0` vào Modal deployment; giữ cơ chế kiểm soát phân tán bắt buộc của deployment.

**Thuật toán:** Một Redis Lua `EVAL` dùng thời gian server để kiểm tra
**atomic** hai token buckets toàn cục/client và leases sync concurrency.
Mỗi request hợp lệ trừ đúng `batch_size` embedding units trên cả hai
bucket; request bị chặn không trừ quota. Token bucket cho phép burst tới
mức capacity rồi nạp đều trong 60 giây, **không phải** sliding-window
chính xác từng giây. Key chỉ chứa hash của client ID, có TTL và dùng chung
Redis Cluster hash-tag để Lua thao tác cùng shard; không lưu token, ảnh,
vector. Lease sync chỉ giải phóng sớm sau khi có kết quả chắc chắn; khi
timeout/mất kết nối/lỗi GPU bất định, lease được giữ đến lúc hết deadline
inference cộng 60 giây. Hết hạn lease **không** chứng minh GPU đã dừng.
Async jobs tiếp tục dùng durable outstanding permits cũ, đồng thời async
job **mới** vẫn trừ shared rate budget.

**Khi có sự cố:** Redis không kết nối được, dữ liệu trả về sai hoặc mất ACK
sẽ trả **HTTP 503** và tuyệt đối không fallback về quota process-local.
Hết ngân sách/concurrency trả **429** có `Retry-After`; quá nhiều body POST
đồng thời cũng trả 429. `GET /health` và `GET /v1/models` công khai, không cần Bearer
token; các endpoint inference và job vẫn yêu cầu xác thực. Các quota process-local cũ vẫn giữ như tầng bảo vệ bổ sung.

**Yêu cầu vận hành:** Redis/Valkey cần hỗ trợ `EVAL`, `TIME`,
`HGET/HSET`, `EXPIRE`, `ZADD/ZCARD/ZREM/ZREMRANGEBYSCORE`.
Bật persistence, backup và giám sát reset/failover. Nếu Redis bị reset, lịch
sử rate và concurrency có thể bị mất; đây **không** phải hard cap về chi
phí. Phải bật budget/spend limit tại Modal Workspace. Cập nhật Redis URL
bằng cách tạo private staged gateway Secret như trên; không in URI, không
commit vào Git, notebook hoặc Secret GPU worker. Các hành vi này được xác minh bằng
CPU tests với Redis emulator dùng chung; độ trễ và HA/failover thực tế
vẫn cần kiểm thử riêng trước khi tăng số gateway.

## Giới hạn xác thực Bearer token thất bại và khóa tạm thời

Các route API được bảo vệ kiểm tra xác thực trước khi đọc request body hoặc chuyển công việc sang GPU, kể cả khi app được mount hoặc có prefix. Theo mỗi peer ASGI, hai lần thiếu hoặc sai token đầu tiên trả HTTP 401; lần sai thứ ba trong năm phút trả HTTP 429 và chặn mọi lượt xác thực tiếp theo trong 15 phút. Peer đang bị khóa bị từ chối trước khi so sánh token, kể cả request có token đúng. `Retry-After` thông báo số giây còn lại; request trong thời gian khóa không kéo dài thời hạn đó. Xác thực thành công trước khi bị khóa sẽ xóa các lần sai trước đó. Client chung địa chỉ NAT hoặc proxy cùng chịu thời gian khóa.

Có thể cấu hình trong môi trường gateway với các giá trị mặc định: VISION_EMBEDDINGS_AUTH_FAILURE_LIMIT=3, VISION_EMBEDDINGS_AUTH_FAILURE_WINDOW_SECONDS=300, VISION_EMBEDDINGS_AUTH_LOCKOUT_SECONDS=900, VISION_EMBEDDINGS_AUTH_MAX_TRACKED_CLIENTS=4096.

**Ranh giới tin cậy của proxy:** Ứng dụng chủ động không đọc header X-Forwarded-For hoặc Forwarded do client cung cấp để quyết định quyền truy cập. Ứng dụng dùng địa chỉ peer do ASGI cung cấp, địa chỉ này chỉ nên được điều chỉnh bởi proxy đã xác minh tin cậy. Nếu Modal hay proxy khác đưa nhiều client về chung một địa chỉ peer, các client sẽ dùng chung bộ đếm và thời gian khóa; chưa thể khẳng định đã xác định đúng IP gốc nếu chưa kiểm chứng đường đi của request.

**Phạm vi:** Bộ giới hạn an toàn với nhiều thread và giới hạn bộ nhớ nhưng nằm riêng trong RAM của từng CPU gateway process; bộ đếm và khóa được xóa khi container khởi động lại hoặc peer bị loại khỏi bộ nhớ theo giới hạn số entry. Modal gateway hiện chỉ cho phép một container, nhưng nếu mở rộng ngang cần bộ đếm nguyên tử dùng chung hoặc rate limiter tại edge/WAF đáng tin cậy. Kẻ tấn công đổi IP liên tục vẫn có thể vượt giới hạn theo peer, do đó nên có lớp edge khi cần. Sử dụng token ngẫu nhiên dài và thay ngay khi bị lộ. Proxy authentication của Modal là lớp bảo vệ bổ sung tùy chọn, nhưng cần thay đổi cấu hình client.

## Chủ động thay API token

**Deployment đã có API key theo client:** **Không** dùng `scripts/create_modal_secret.py --force --rotate-token`. Helper thiết lập ban đầu ghi đè toàn bộ gateway Secret và có thể làm mất `VISION_EMBEDDINGS_CLIENT_KEY_HASHES_JSON`. Ngay cả `--force` không kèm rotate cũng không tự hợp nhất registry.

Để chỉ thay `VISION_EMBEDDINGS_API_TOKEN`, trước tiên tạo file dotenv **đầy đủ** trên máy quản trị tin cậy. Helper offline mới chỉ thay owner token, giữ nguyên hai pinned model revisions, tất cả biến `VISION_EMBEDDINGS_*` khác, đồng thời đối chiếu client ID/digest với registry gốc:

~~~bash
KEY_DIR="/path/to/private/credentials"
python scripts/rotate_owner_token.py \
  --source "$KEY_DIR/gateway-next.env" \
  --registry "$KEY_DIR/client-keys.json" \
  --output "$KEY_DIR/gateway-rotated.env"
~~~

File nguồn và registry phải có quyền riêng `0600`. File đích **chưa được tồn tại**, nằm ngoài Git repository, được tạo quyền `0600` trong thư mục riêng. Nếu thiếu hoặc registry không khớp, helper sẽ từ chối thay vì âm thầm xóa `client_main`. Với triển khai thực sự không có client, chỉ dùng `--confirm-empty-registry` khi đã chủ động xác nhận registry rỗng. Helper **không gọi Modal, không cập nhật Secret, không deploy, không chạy GPU và không in token**. Không `source` file dotenv có JSON bằng Bash; không commit hay công khai file chứa credential.

Sau khi tự kiểm tra riêng tư file staging và chuẩn bị cập nhật ứng dụng sử dụng owner token, **người quản trị chủ động áp dụng** vào đúng Modal Environment:

~~~bash
# Chọn đúng Environment đang chứa App/Secrets/Volumes.
export MODAL_ENVIRONMENT="YOUR_EXISTING_MODAL_ENVIRONMENT"
export VISION_EMBEDDINGS_MODAL_ENVIRONMENT="$MODAL_ENVIRONMENT"
API_SECRET_NAME="${VISION_EMBEDDINGS_API_SECRET_NAME:-${VISION_EMBEDDINGS_MODAL_SECRET_NAME:-multimodal-embeddings-api}}"
modal secret create --env "$MODAL_ENVIRONMENT" \
  --from-dotenv "$KEY_DIR/gateway-rotated.env" \
  --force "$API_SECRET_NAME"
modal deploy --env "$MODAL_ENVIRONMENT" modal_app.py
~~~

Không thay DB/Redis Secrets hoặc model revisions khi xoay API token. Secret cập nhật chưa tự có hiệu lực trên các container đang chạy, do đó phải redeploy. Owner token cũ sẽ không còn hợp lệ sau rollout; các ứng dụng đang dùng token cũ cần cập nhật qua secret manager. Đây **không phải** quy trình chuyển đổi hai owner token cùng có hiệu lực và bảo đảm không gián đoạn.

Xác minh bằng **GET-only** (không inference GPU): owner token mới gọi `GET /v1/ops/metrics` trả HTTP 200; `client_main` vẫn gọi được `GET /v1/models/qwen3-vl-embedding-8b` (HTTP 200); token owner cũ bị từ chối (thường HTTP 401). Chỉ thử token sai **một lần** để tránh lockout. Hai public GET `/health` và `/v1/models` **không chứng minh** token có hiệu lực. Sau khi xác minh, đồng bộ token mới vào các file owner cục bộ và ứng dụng sử dụng, giữ đúng cấu trúc từng file; lưu bản sao phục hồi an toàn cho đến khi xác nhận hoàn tất, không ghi đè client registry. Nếu upload/deploy lỗi, đối soát trước khi khôi phục; không in token hoặc tự động áp dụng lại Secret cũ. Xem mục quản lý key theo client phía trên nếu muốn xoay token riêng từng client.

## Triển khai

```bash
modal deploy --env "$MODAL_ENVIRONMENT" modal_app.py
```

Sử dụng deployment URL do chính tài khoản Modal của bạn trả về. Cấu hình URL trong client gọi API hoặc secret manager phía server; không hardcode URL dịch vụ đang hoạt động vào repository.

## Kiểm tra deployment

Trước tiên xác nhận App và tài nguyên trong Environment đã chọn mà **không**
tạo GPU inference:

```bash
modal app list
modal volume list
modal secret list
```

Các lệnh tiếp theo là **hai phép kiểm tra inference riêng biệt có thể tính phí**,
không phải kiểm tra setup chỉ đọc. Dùng ảnh được phép xử lý và chủ động chấp
nhận phí GPU:

```bash
# Gọi trực tiếp hai GPU worker qua Modal SDK (không kiểm tra xác thực HTTPS).
python scripts/smoke_modal_gpu.py --image /path/to/authorized-image.png

# Nạp token/revision riêng trước khi chạy. HTTPS mặc định async cho cold start:
python scripts/smoke_both.py \
  --base-url 'https://YOUR_DEPLOYMENT.modal.run' \
  --image /path/to/authorized-image.png --dimension 1024 --mode async

# Khôi phục job đã gửi bằng GET, hoàn toàn không POST mới:
python scripts/smoke_both.py \
  --base-url 'https://YOUR_DEPLOYMENT.modal.run' \
  --image /path/to/authorized-image.png --dimension 1024 \
  --model wemm-embedding-9b --resume
```

Thay URL bằng **HTTPS base URL của App bạn vừa deploy**, không dùng endpoint
của tác giả. Gọi GPU trực tiếp chứng minh model hoạt động nhưng bỏ qua xác
thực Bearer ở gateway. Kiểm tra HTTPS xác thực toàn bộ đường truyền, hai
model, SHA revision đã ghim và vector chuẩn hóa. Script HTTPS hiện mặc định **async** và có thể chọn một model bằng
`--model wemm-embedding-9b` hoặc `--model qwen3-vl-embedding-8b`.
Preflight health/catalog công khai chỉ đọc metadata CPU,
**không làm ấm GPU**. Script in `request_id` ổn định trước một POST mới.
Dùng cùng các tùy chọn với `--resume` để chỉ truy vấn GET; phải giữ nguyên
input/revision/client hoặc sử dụng cùng custom `--request-id` đã tạo.
Mất ACK hoặc trạng thái bất định không cho phép POST lại. Bản ghi có thể hết
hạn nên HTTP 404 không chứng minh inference chưa từng chạy.
Vẫn có thể chọn `--mode sync`, với **deadline gateway mặc định 60 giây**
bao gồm GPU scheduling. Xem [Kiểm tra deployment](VERIFICATION.vi.md)
để biết tiêu chí PASS và cách khôi phục.

## Kiểm soát truy cập và chi phí

**Trước khi mở hosted API cho người dùng không tin cậy**, chủ deployment phải thiết lập cả **Workspace budget** (trần tổng mức sử dụng hằng tháng, trước khi trừ credit) và **Workspace spend limit** (trần tiền thực trả sau credit) trong **Usage & Billing** của Modal. Đây là hai giới hạn **được Modal thực thi**, khác với cảnh báo thanh toán. Khi đạt spend limit, workload còn được credit phù hợp vẫn có thể tiếp tục đến khi đạt Workspace budget. Chỉ Owner/Manager được quyền chỉnh cấu hình; mã nguồn và CI không thể kiểm chứng giá trị trong tài khoản. Xem [tài liệu Modal Budgets chính thức](https://modal.com/docs/guide/budgets). Với gói Team/Enterprise, có thể bổ sung Environment compute budget nhưng không thay thế giới hạn cấp Workspace.

Deployment mẫu chỉ cho phép **một CPU gateway container** và tối đa **một GPU worker container cho mỗi model**, với `min_containers=0`. Gateway giới hạn mặc định **120 embedding items/phút** và **4 request đồng thời** (HTTP 429 kèm `Retry-After`); mỗi item của batch tính một đơn vị. Bộ đếm trong RAM đặt lại khi restart nên đây **không phải quota bền vững toàn cục, quota theo client hay trần tiền**. Deployment/môi trường chạy chồng nhau vẫn có thể phát sinh chi phí.

CPU gateway nhận **16 HTTP input đồng thời** trong container đó, dành chỗ cho health check và phản hồi quota ngay khi các lời gọi GPU đang chờ. API đồng bộ chỉ nhận tối đa 4 request inference theo mặc định; mỗi GPU worker xử lý từng input một. Khi có mười request đồng bộ chồng nhau và bốn slot đang bận, sáu request còn lại nhận HTTP 429 mà không vào hàng đợi GPU. Nếu tăng giới hạn inference, phải giữ dưới 16 để dành dung lượng cho request điều khiển; cấu hình không hợp lệ bị từ chối khi khởi động. Xem [input concurrency của Modal](https://modal.com/docs/guide/concurrent-inputs).

`VISION_EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS` mặc định 60 (tối đa 120), tính cả thời gian chờ cấp GPU và xử lý. Hết hạn sẽ trả HTTP 504 kèm `Retry-After`, giải phóng slot và yêu cầu hủy các input từ xa thuộc request. Mỗi worker xử lý một input tại một thời điểm nên có thể dừng container bị ảnh hưởng mà không ngắt input đồng thời khác. Nếu một nhóm trong batch lỗi, công việc còn dở ở nhóm còn lại cũng được hủy. Bước dọn dẹp có giới hạn có thể làm phản hồi chậm thêm tối đa 5 giây.



Nếu phục vụ nhiều client, cần **rate limiting và quota theo từng client ở ingress/proxy có xác thực** trước gateway; không cung cấp Bearer token ứng dụng cho caller không tin cậy. Theo dõi chi phí và chuẩn bị cách tắt dịch vụ (`modal app stop multimodal-embeddings-ai-inference`). Trước khi chia sẻ dịch vụ với người khác, xác minh Workspace budget, spend limit và các giới hạn ingress trong tài khoản Modal của bạn.

## Job async lưu trạng thái và thời gian chờ GPU

Dùng [API async](API_CONTRACT.vi.md#gpu-job-bất-đồng-bộ-cold-start-và-khôi-phục) khi có cold-start. CPU coordinator điều phối GPU; PostgreSQL lưu job, claim, outcome và kết quả bền vững, Redis giới hạn tiếp nhận. Trạng thái terminal và giải phóng permit diễn ra trong transaction. Recovery chỉ xử lý outcome đã có; không suy đoán thất bại hoặc tự retry job bất định. Lưu request ID và job ID, tra cứu GET trước khi cân nhắc thao tác mới. Không xóa dữ liệu hoặc claim vì heartbeat cũ. Hệ thống legacy Modal Dict có chính sách hết hạn riêng; bảo toàn dữ liệu trước migration. Xem [độ tin cậy async](ASYNC_RELIABILITY.vi.md) và [lưu trữ bền vững](DURABLE_PRODUCTION.vi.md). Local mock dùng endpoint sync.

## Cập nhật revision checkpoint và worker

Triển khai gateway, coordinator tách rời và cả hai lớp GPU worker từ cùng mã
nguồn sau khi đặt biến môi trường revision đã ghim và tải snapshot tương ứng. Thay các
container worker cũ trong lần triển khai đó; đổi Secret không đổi nhãn cho trọng
số đã có trong bộ nhớ. Không thay nội dung Volume model khi worker đang nạp
model từ đó.

Supervisor đối chiếu revision mong đợi của request với identity được chốt khi
subprocess nạp model trước khi encode; service kiểm tra model/repository/SHA trả
về trước khi nhận vector. Worker warm còn SHA cũ hoặc worker cũ thiếu identity
sẽ bị từ chối. Cần triển khai lại toàn bộ app thay vì chỉ cập nhật coordinator.
ID async đã thất bại vẫn ở trạng thái kết thúc: kiểm tra nguyên nhân trước khi
chủ động cho phép một job mới có thể phát sinh phí.

## Log, độ tin cậy và chi phí

```bash
modal app list
modal app logs multimodal-embeddings-ai-inference
```

Coi log của nhà cung cấp là dữ liệu vận hành riêng tư. Không ghi token, ảnh tải lên, embedding thô hoặc metadata có thể định danh đầu vào.
Request có thể phát sinh độ trễ cold-start và thời gian điều phối GPU. Cần tính chi phí GPU, CPU, lưu trữ và mạng; cấu hình giới hạn ngân sách, tần suất trước khi mở truy cập cho người dùng bên ngoài.

Các trường API được mô tả trong [hợp đồng API](API_CONTRACT.vi.md); quy trình kiểm thử được mô tả trong [Xác minh](VERIFICATION.vi.md).
