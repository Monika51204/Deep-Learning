# 1. Nguồn dữ liệu

FER2013 được công bố trong cuộc thi *Challenges in Representation Learning: Facial Expression Recognition Challenge* trên Kaggle.

- Trang dữ liệu Kaggle: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
- Tên file cần sử dụng trong dự án: `fer2013.csv`.

Kaggle có thể yêu cầu đăng nhập và chấp nhận quy định cuộc thi trước khi tải dữ liệu. Người tải dữ liệu cần tự kiểm tra điều kiện truy cập/sử dụng tại trang nguồn. Không commit hoặc đưa file dữ liệu raw dung lượng lớn vào repository nếu quy định nhóm không yêu cầu.

# 2. Cách tải và đặt file

1. Mở trang dữ liệu Kaggle ở trên và đăng nhập.
2. Tải gói dữ liệu FER2013 từ mục Data.
3. Giải nén gói tải về nếu cần.
4. Tìm file `fer2013.csv`.
5. Đặt file tại đúng đường dẫn:

   ```text
   data/raw/fer2013.csv
   ```

Cấu trúc sau khi đặt dữ liệu:

```text
data/
└── raw/
    ├── README.md
    └── fer2013.csv
```

Không đổi tên các giá trị trong cột `Usage`, không gộp các tập và không tạo lại train/validation/test split.

# 3. Schema CSV

File `fer2013.csv` phải có đủ ba cột:

| Cột | Kiểu dữ liệu mong đợi | Mô tả |
|---|---|---|
| `emotion` | Số nguyên từ 0 đến 6 | Mã lớp cảm xúc |
| `pixels` | Chuỗi số nguyên cách nhau bởi dấu cách | 2,304 giá trị pixel của ảnh grayscale 48 × 48 |
| `Usage` | Chuỗi | Tên split gốc: `Training`, `PublicTest` hoặc `PrivateTest` |

Mỗi dòng tương ứng với một ảnh. Các pixel được lưu theo thứ tự hàng (row-major order), sau đó được reshape thành ma trận `48 × 48`.

## Mapping nhãn

| Giá trị | Lớp |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

## Miền giá trị pixel

- Mỗi ảnh phải có đúng `48 × 48 = 2,304` giá trị.
- Mỗi giá trị pixel là số nguyên trong khoảng `[0, 255]`.
- Ảnh được chuyển thành Tensor `float32` và scale về `[0, 1]` trong Dataset.

# 4. Các split gốc

| Giá trị `Usage` | Vai trò | Số bản ghi trong CSV hiện tại |
|---|---|---:|
| `Training` | Train | 28,709 |
| `PublicTest` | Validation | 3,589 |
| `PrivateTest` | Test cuối cùng | 3,589 |

Tổng cộng: **35,887** bản ghi.

Các số lượng trên là kết quả kiểm tra của file CSV hiện tại trong dự án. Khi thay file dữ liệu, cần chạy lại preprocessing để xác minh; không dùng các số liệu này để tự ý cắt, thêm hoặc di chuyển bản ghi.

# 5. Kiểm tra dữ liệu

Từ thư mục gốc repository, chạy:

```bash
python scripts/prepare_data.py
```

Có thể chỉ định đường dẫn CSV khác:

```bash
python scripts/prepare_data.py --input data/raw/fer2013.csv
```

Script kiểm tra:
- Sự hiện diện của các cột `emotion`, `pixels`, `Usage`.
- Nhãn có hợp lệ và thuộc `[0, 6]`.
- Split có thuộc ba giá trị gốc.
- Số lượng pixel có đúng 2,304.
- Pixel có phải số nguyên và thuộc `[0, 255]`.
- Giá trị thiếu và các lỗi dữ liệu.

Kết quả được ghi vào `data/processed/`.
