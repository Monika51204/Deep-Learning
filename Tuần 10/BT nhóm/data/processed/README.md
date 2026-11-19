# 1. Tổng quan

Thư mục `data/processed/` chứa manifest, báo cáo validation/EDA và thông tin truy vết các ảnh mẫu được tạo bởi `scripts/prepare_data.py` (D01 + D03).

Các file trong thư mục này là kết quả kiểm tra/phân tích. Chúng không thay thế `data/raw/fer2013.csv` và không được dùng để thay đổi split gốc.

# 2. Cách tạo lại

Chạy từ thư mục gốc dự án:

```bash
python scripts/prepare_data.py
```

Hoặc chỉ định file đầu vào:

```bash
python scripts/prepare_data.py --input data/raw/fer2013.csv
```

Script đọc CSV, kiểm tra dữ liệu, tạo manifest, tính thống kê EDA và lưu các biểu đồ.

# 3. Các file đầu ra

| File | Mô tả |
|---|---|
| `fer2013_manifest.csv` | Một dòng cho mỗi dòng nguồn CSV; lưu nhãn, split, thống kê pixel và trạng thái hợp lệ |
| `data_validation_summary.json` | Báo cáo tổng hợp validation, EDA, nguồn dữ liệu, contract và đường dẫn output |
| `EDA_sample_image_sources.csv` | Truy vết dòng CSV nguồn của ảnh mẫu được chọn cho từng lớp |

Các biểu đồ được lưu ở `figures/`:

| File | Mô tả |
|---|---|
| `EDA_class_distribution_by_split.png` | Số lượng ảnh theo lớp trong từng split gốc |
| `EDA_class_distribution_overall.png` | Phân phối số lượng ảnh của 7 lớp trên toàn bộ dữ liệu hợp lệ |
| `EDA_sample_images_by_class.png` | Một ảnh mẫu cho mỗi lớp, được chọn từ `Training` |

# 4. Manifest

`fer2013_manifest.csv` có một dòng tương ứng với mỗi dòng dữ liệu trong CSV nguồn. Các cột:

| Cột | Ý nghĩa |
|---|---|
| `source_row` | Số thứ tự dòng trong CSV nguồn, tính cả header (dòng dữ liệu đầu tiên là 2) |
| `emotion` | Mã lớp cảm xúc hợp lệ; có thể rỗng nếu nhãn không hợp lệ |
| `emotion_name` | Tên lớp tương ứng theo mapping |
| `Usage` | Giá trị split gốc |
| `pixel_count` | Số token pixel đọc được trong trường `pixels` |
| `pixel_min` | Giá trị pixel nhỏ nhất nếu có thể kiểm tra |
| `pixel_max` | Giá trị pixel lớn nhất nếu có thể kiểm tra |
| `is_valid` | `True` nếu bản ghi vượt qua các kiểm tra; ngược lại `False` |
| `validation_errors` | Danh sách mã lỗi, phân tách bằng dấu chấm phẩy; rỗng nếu không có lỗi |

Manifest giữ lại cả bản ghi không hợp lệ để phục vụ kiểm tra; script không âm thầm loại bỏ dòng dữ liệu.

# 5. JSON validation summary

`data_validation_summary.json` được chia thành năm nhóm:

## `validation`

- `total_rows`: tổng số dòng dữ liệu.
- `valid_rows`, `invalid_rows`: số dòng hợp lệ và không hợp lệ.
- `required_columns_present`: xác nhận các cột bắt buộc tồn tại.
- `missing_values`: số giá trị thiếu theo từng cột bắt buộc.
- `unexpected_split_values`: các giá trị split ngoài contract.
- `pixel_count_distribution`: phân phối số lượng token pixel mỗi dòng.
- `invalid_error_counts`: số lần xuất hiện của từng mã lỗi validation.

## `eda`

- `valid_images_analyzed`: số ảnh hợp lệ được dùng cho EDA.
- `split_totals`: số ảnh hợp lệ trong từng split.
- `class_distribution.overall`: số lượng (`counts`) và tỷ lệ phần trăm (`percentages`) của từng lớp trên toàn bộ dữ liệu.
- `class_distribution.by_split`: số lượng và tỷ lệ phần trăm từng lớp theo từng split.
- `class_imbalance`: lớp nhiều nhất, lớp ít nhất và tỷ lệ giữa số lượng lớp nhiều nhất/lớp ít nhất. Đây là thống kê mô tả; script không tự động resampling.

## `source`

- `file`: đường dẫn CSV đầu vào.
- `sha256`: SHA-256 của file CSV, dùng để nhận diện phiên bản dữ liệu.
- `generated_at_utc`: thời điểm tạo báo cáo theo UTC.

## `contract`

Ghi nhận mapping nhãn, kích thước ảnh, số pixel kỳ vọng, các split gốc và chính sách giữ nguyên split. `eda_sample_policy` mô tả việc chọn một ảnh mẫu có thể tái lập cho mỗi lớp từ các dòng hợp lệ thuộc `Training`.

## `outputs`

Lưu đường dẫn tương đối đến manifest, JSON summary, các biểu đồ và file truy vết ảnh mẫu.

# 6. Kết quả validation/EDA hiện tại

Các số liệu dưới đây được lấy từ JSON do người phụ trách dữ liệu cung cấp:

## Validation

| Chỉ tiêu | Kết quả |
|---|---:|
| Tổng số dòng | 35,887 |
| Hợp lệ | 35,887 |
| Không hợp lệ | 0 |
| Missing `emotion` | 0 |
| Missing `pixels` | 0 |
| Missing `Usage` | 0 |
| Số pixel mỗi ảnh | 2,304 |
| Giá trị split ngoài contract | Không có |
| Lỗi validation | Không có |

## Số lượng ảnh theo split và lớp

| Emotion ID | Emotion | Training | PublicTest | PrivateTest | Tổng |
|---:|---|---:|---:|---:|---:|
| 0 | Angry | 3,995 | 467 | 491 | 4,953 |
| 1 | Disgust | 436 | 56 | 55 | 547 |
| 2 | Fear | 4,097 | 496 | 528 | 5,121 |
| 3 | Happy | 7,215 | 895 | 879 | 8,989 |
| 4 | Sad | 4,830 | 653 | 594 | 6,077 |
| 5 | Surprise | 3,171 | 415 | 416 | 4,002 |
| 6 | Neutral | 4,965 | 607 | 626 | 6,198 |
| | **Tổng** | **28,709** | **3,589** | **3,589** | **35,887** |

## Phân phối lớp toàn bộ dữ liệu

| Emotion | Số ảnh | Tỷ lệ |
|---|---:|---:|
| Angry | 4,953 | 13.8017% |
| Disgust | 547 | 1.5242% |
| Fear | 5,121 | 14.2698% |
| Happy | 8,989 | 25.0481% |
| Sad | 6,077 | 16.9337% |
| Surprise | 4,002 | 11.1517% |
| Neutral | 6,198 | 17.2709% |

- Lớp có nhiều ảnh nhất: **Happy (8,989 ảnh)**.
- Lớp có ít ảnh nhất: **Disgust (547 ảnh)**.
- Tỷ lệ majority/minority: **16.4333 : 1**.

Disgust là lớp có số lượng mẫu thấp hơn đáng kể so với các lớp còn lại. Đây là dấu hiệu mất cân bằng lớp cần được lưu ý khi đánh giá mô hình. Báo cáo hiện tại chỉ mô tả phân phối; không tự cân bằng dữ liệu.

# 7. Ảnh mẫu và khả năng tái lập

`EDA_sample_images_by_class.png` hiển thị một ảnh mẫu cho mỗi lớp, lấy từ các bản ghi hợp lệ của split `Training`.

Việc chọn mẫu sử dụng random seed `42`. File `EDA_sample_image_sources.csv` ghi lại `emotion_id`, `emotion_name`, `source_row` và `Usage` để truy vết ảnh về CSV gốc.

# 8. Lưu ý khi sử dụng

- Không chỉnh sửa thủ công manifest hoặc JSON để làm thay đổi kết quả validation.
- Khi thay CSV nguồn, chạy lại preprocessing để cập nhật manifest, JSON và biểu đồ.
- Không dùng `PrivateTest` để huấn luyện, lựa chọn mô hình hoặc tuning.
- Không diễn giải tỷ lệ mất cân bằng là lý do để tự động xóa hoặc nhân bản mẫu.
- Các quy ước tensor, transform và DataLoader được mô tả trong `docs/CONTRACT.md` và triển khai tại `src/data/`.
