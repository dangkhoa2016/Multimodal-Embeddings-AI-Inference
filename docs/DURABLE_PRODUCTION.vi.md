# Runtime production với lưu trữ bền vững

PostgreSQL lưu tác vụ bất đồng bộ và kết quả bằng transaction; Redis quản lý hạn mức phân tán. Runtime dùng tài khoản trong `DATABASE_URL`, với CPU điều phối và GPU inference riêng.

Với cài đặt mới, xem [quy trình triển khai đầy đủ](OPERATIONS.vi.md#triển-khai-lần-đầu-điều-kiện-và-trình-tự) để chuẩn bị checkpoint, cấu hình riêng tư, ba Secrets và deploy. Tài liệu này tập trung vào database và contract tiếp nhận.

## Cấu hình

- Đặt `DATABASE_URL` thành chuỗi kết nối tài khoản PostgreSQL hiện có với username, database và host rõ ràng. TLS mặc định dùng `sslmode=verify-full` và bộ CA chuẩn Certifi; có thể chỉ định CA qua `sslrootcert`. Cấu hình TLS yếu hơn bị từ chối.
- Đặt `REDIS_URL` thành chuỗi kết nối Redis qua TLS. Cấu hình Secret xác thực API riêng.
- Dùng Modal environment do bạn chọn. Cấu hình tên tài nguyên và deployment qua các biến môi trường không chứa bí mật được khai báo trong [modal_app.py](../modal_app.py) (có giá trị mặc định chung). Revision model mặc định được pin; dùng commit hash bất biến khi đổi checkpoint.

## Khởi tạo database mới

Không bắt buộc tạo thêm database role hoặc password. Mặc định tạo schema bằng tài khoản trong `DATABASE_URL`. Có thể dùng database owner hoặc tài khoản khác có đủ quyền. Nạp cấu hình riêng tư, cài đặt dự án và chạy:

```bash
python scripts/bootstrap_database.py --fresh-install
```

Chỉ dùng `--fresh-install` khi deployment thực sự chưa từng có job lịch sử. Nếu không, bỏ tùy chọn này để giữ admission đóng phục vụ migration. Lệnh chạy SQL migrations trong transaction và từ chối schema đã tồn tại. Không tạo database role hay thay thế dữ liệu. Với hệ thống hiện có, giữ nguyên schema và bảo đảm tài khoản được cấu hình có các quyền function cần thiết.

Với production hoặc database dùng chung, khuyến nghị tài khoản runtime hạn chế quyền vì credential của owner có thể sửa hoặc xóa database objects. Có thể cung cấp `DATABASE_ADMIN_URL` trong lúc khởi tạo và `--owner YOUR_OWNER_ROLE` nếu dùng owner riêng có sẵn. Đặt `VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE=1` để bắt buộc chế độ runtime hạn chế quyền. Không cần admin DSN trong runtime ở chế độ hạn chế quyền.

## Cấu hình triển khai

Các biến sau là tùy chọn, có mặc định trong source. Dùng giá trị nhất quán khi khởi tạo database và deploy ứng dụng.

| Biến cấu hình | Mục đích |
| --- | --- |
| `VISION_EMBEDDINGS_MODAL_ENVIRONMENT`, `VISION_EMBEDDINGS_MODAL_APP_NAME` | Environment (mặc định theo CLI) và tên app |
| `VISION_EMBEDDINGS_QWEN_VOLUME_NAME`, `VISION_EMBEDDINGS_WEMM_VOLUME_NAME` | Model volumes |
| `VISION_EMBEDDINGS_DB_SECRET_NAME`, `VISION_EMBEDDINGS_REDIS_SECRET_NAME`, `VISION_EMBEDDINGS_API_SECRET_NAME` | Tên Secret; giá trị lưu trong Modal Secrets |
| `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_GLOBAL`, `VISION_EMBEDDINGS_MAX_ASYNC_JOBS_PER_CLIENT` | Hạn mức durable |
| `VISION_EMBEDDINGS_RATE_REDIS_NAMESPACE` | Namespace Redis; giữ nguyên giá trị hiện có khi nâng cấp |
| `VISION_EMBEDDINGS_GPU_TYPE`, `VISION_EMBEDDINGS_GPU_CPU`, `VISION_EMBEDDINGS_GPU_MEMORY_MIB` | Tài nguyên GPU worker |
| `VISION_EMBEDDINGS_GATEWAY_MAX_CONTAINERS`, `VISION_EMBEDDINGS_GATEWAY_MAX_INPUTS` | Scaling và concurrency của gateway |
| `VISION_EMBEDDINGS_DB_LEAST_PRIVILEGE` | Tùy chọn bắt buộc hạn chế quyền runtime |

Các mặc định tài nguyên worker và timeout khác được liệt kê trong [modal_app.py](../modal_app.py). Thay đổi hạn mức trên database đã khởi tạo phải đồng bộ với capacity row; không chạy lại bootstrap.

## Chuyển đổi và kiểm chứng

Xác định mọi legacy writer, ngừng nhận tác vụ mới và drain workloads trước khi đóng băng inventory. Bảo toàn kết quả và định danh chính xác trong phạm vi riêng tư. Không tự gán FAILED hoặc bỏ qua kết quả chưa xác định. Import và xác minh toàn bộ inventory đã đối soát vào database đang đóng admission trước khi mở; offline importer chỉ dùng Unix socket cô lập. Import TLS thực tế cần binding quản trị được review.

Xác minh health, model revisions, request có xác thực, truy xuất lịch sử, cách ly tenant và admission. Kiểm thử inference có giới hạn, không retry tự động khi ACK chưa rõ. Đóng admission không hủy tác vụ đã nhận. Không quay lại legacy writer sau khi có durable jobs mới nếu chưa đối soát dữ liệu mới.

Tài khoản database dùng chung không cung cấp cách ly giữa các component ở cấp database. Cấu hình lưu giữ, backup riêng tư và recovery theo workload; recovery định kỳ có thể phát sinh chi phí.

[English](DURABLE_PRODUCTION.md)
