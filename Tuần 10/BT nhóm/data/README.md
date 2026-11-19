# 1. Tổng quan

Thư mục `data/` lưu trữ dữ liệu FER2013 và các kết quả kiểm tra dữ liệu/EDA được sinh trong dự án nhận diện cảm xúc khuôn mặt bằng PyTorch.

FER2013 (*Facial Expression Recognition 2013*) là bộ dữ liệu phân loại biểu cảm khuôn mặt gồm 7 lớp. Trong dự án này, mỗi ảnh được biểu diễn bằng ảnh grayscale kích thước `48 × 48` pixel.

**Các quy ước kỹ thuật phải tuân thủ:** `docs/CONTRACT.md`. README này mô tả cách lưu trữ và sử dụng dữ liệu, không thay thế hoặc định nghĩa lại contract.

# 2. Cấu trúc thư mục

```text
data/
├── README.md
├── raw/
│   ├── README.md
│   └── fer2013.csv
└── processed/
    ├── README.md
    ├── fer2013_manifest.csv
    ├── data_validation_summary.json
    └── EDA_sample_image_sources.csv
```

Các biểu đồ EDA được lưu ở thư mục `figures/` tại project root, không nằm trong `data/`.

# 3. Thống kê dữ liệu hiện tại

| Chỉ tiêu | Kết quả |
|---|---:|
| Tổng số bản ghi | 35,887 |
| Bản ghi hợp lệ | 35,887 |
| Bản ghi không hợp lệ | 0 |
| Giá trị thiếu ở các cột bắt buộc | 0 |
| Số pixel mỗi ảnh | 2,304 |
| Kích thước ảnh | 48 × 48 |
| Số lớp cảm xúc | 7 |

## Phân chia dữ liệu gốc

| Giá trị `Usage` | Vai trò trong dự án | Số ảnh |
|---|---|---:|
| `Training` | Train | 28,709 |
| `PublicTest` | Validation | 3,589 |
| `PrivateTest` | Test cuối cùng | 3,589 |
| **Tổng** | | **35,887** |

Giữ nguyên các giá trị `Usage` của CSV. Không gộp các split, không chia lại ngẫu nhiên và không chuyển mẫu giữa các split.

## Mapping nhãn

| `emotion` | Tên lớp |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

# 4. Quy trình sử dụng

1. Tải và đặt file CSV tại `data/raw/fer2013.csv` theo hướng dẫn trong [`raw/README.md`](raw/README.md).
2. Chạy kiểm tra dữ liệu và EDA từ thư mục gốc dự án:

   ```bash
   python scripts/prepare_data.py
   ```

3. Kiểm tra manifest, JSON summary và các biểu đồ được tạo. Chi tiết nằm trong [`processed/README.md`](processed/README.md).
4. Khi huấn luyện, sử dụng `FER2013Dataset` và `build_dataloaders` trong `src/data/dataset.py`.

Ví dụ:

```python
from src.data.dataset import build_dataloaders

loaders = build_dataloaders(
    csv_path="data/raw/fer2013.csv",
    batch_size=64,
    num_workers=0,
)

train_loader = loaders["train"]
val_loader = loaders["val"]
test_loader = loaders["test"]
```

Dataset trả về ảnh Tensor có shape `[1, 48, 48]`, kiểu `float32`, và nhãn kiểu `long`. Khi gom thành batch, shape ảnh là `[B, 1, 48, 48]`.

# 5. Chính sách sử dụng split

- `Training`: dùng để cập nhật trọng số mô hình; augmentation chỉ áp dụng ở split này theo `src/data/transforms.py`.
- `PublicTest`: dùng để validation và lựa chọn cấu hình mô hình; không shuffle và không augmentation.
- `PrivateTest`: chỉ dùng cho đánh giá cuối cùng theo quy trình của dự án; không dùng để huấn luyện, chọn mô hình hoặc điều chỉnh siêu tham số.

Không áp dụng resampling hoặc cân bằng lớp tự động trong bước preprocessing hiện tại. Nếu nhóm quyết định thử kỹ thuật xử lý mất cân bằng ở giai đoạn huấn luyện, việc đó phải được thực hiện riêng và không được ghi đè dữ liệu raw hoặc thay đổi split gốc.
