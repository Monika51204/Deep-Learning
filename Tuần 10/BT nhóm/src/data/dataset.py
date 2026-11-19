"""Dataset và DataLoader cho bộ dữ liệu FER2013.

Module đọc dữ liệu từ ``fer2013.csv`` theo đúng các split gốc được
quy định trong ``docs/CONTRACT.md``. Ảnh được chuyển thành Tensor
grayscale kích thước (1, 48, 48), chuẩn hóa về [0, 1] và ghép thành
batch để sử dụng trong quá trình huấn luyện/đánh giá mô hình.

Các split được ánh xạ:
    - train -> Training
    - val   -> PublicTest
    - test  -> PrivateTest

Không gộp hoặc chia lại dữ liệu từ các split ban đầu.
"""
# python -m src.data.dataset

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
from .transforms import build_transform

LABEL_MAPPING = {
    0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy",
    4: "Sad", 5: "Surprise", 6: "Neutral"
}
SPLITS = {
    "train": "Training", "val": "PublicTest", "validation": "PublicTest",
    "test": "PrivateTest", "Training": "Training",
    "PublicTest": "PublicTest", "PrivateTest": "PrivateTest"
}
REQUIRED_COLUMNS = {"emotion", "pixels", "Usage"}
PIXEL_COUNT = 48 * 48


class FER2013Dataset(Dataset):
    """Dataset đại diện cho một split gốc của FER2013.

    Mỗi phần tử trả về một cặp (image, label):
        - image: Tensor float32 có shape (1, 48, 48), giá trị [0, 1].
        - label: Tensor long chứa mã cảm xúc từ 0 đến 6.

    Dữ liệu được kiểm tra ngay khi khởi tạo để phát hiện sớm các
    bản ghi sai nhãn hoặc sai định dạng pixel.
    """

    def __init__(self, csv_path, split, transform=None):
        """Khởi tạo Dataset cho split được chỉ định.

        Args:
            csv_path (str | Path): Đường dẫn đến file FER2013 CSV.
            split (str): Tên split, chấp nhận train/val/test hoặc
                Training/PublicTest/PrivateTest.
            transform (callable, optional): Phép biến đổi ảnh. Nếu
                None, transform mặc định được tạo theo split.

        Raises:
            FileNotFoundError: Nếu không tìm thấy file CSV.
            ValueError: Nếu split không hợp lệ, thiếu cột bắt buộc,
                split rỗng hoặc dữ liệu nhãn/pixel không hợp lệ.
        """
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"FER2013 CSV not found: {self.csv_path}")
        if split not in SPLITS:
            raise ValueError(f"Invalid split {split!r}. Use train/val/test or original Usage.")
        self.split = SPLITS[split]

        frame = pd.read_csv(self.csv_path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")

        self.frame = frame.loc[frame["Usage"] == self.split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No rows found for Usage={self.split!r}")

        self.transform = transform if transform is not None else build_transform(self.split)
        # Fail early on malformed rows in the selected split; never silently drop them.
        for i, row in self.frame.iterrows():
            self._parse_label(row["emotion"], i)
            self._parse_pixels(row["pixels"], i)

    @staticmethod
    def _parse_label(value, index):
        """Kiểm tra và chuyển nhãn cảm xúc thành số nguyên.

        Args:
            value: Giá trị nhãn lấy từ cột emotion.
            index (int): Vị trí dòng trong split đã lọc.

        Returns:
            int: Mã nhãn hợp lệ từ 0 đến 6.

        Raises:
            ValueError: Nếu nhãn không phải số nguyên hoặc nằm ngoài
                tập nhãn được định nghĩa trong LABEL_MAPPING.
        """
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Non-numeric emotion label at selected row {index}: {value!r}")
        if not number.is_integer() or int(number) not in LABEL_MAPPING:
            raise ValueError(f"Emotion label must be an integer in [0, 6] at row {index}: {value!r}")
        return int(number)

    @staticmethod
    def _parse_pixels(value, index):
        """Kiểm tra và chuyển chuỗi pixel thành mảng NumPy uint8.

        Mỗi ảnh phải có đúng 2304 pixel và mọi giá trị thuộc [0, 255].

        Args:
            value: Chuỗi pixel lấy từ cột pixels.
            index (int): Vị trí dòng trong split đã lọc.

        Returns:
            np.ndarray: Mảng một chiều gồm 2304 pixel, dtype uint8.

        Raises:
            ValueError: Nếu pixel bị thiếu, sai số lượng, không phải
                số nguyên hoặc nằm ngoài miền [0, 255].
        """
        if not isinstance(value, str):
            raise ValueError(f"Missing/invalid pixels at selected row {index}")
        tokens = value.split()
        if len(tokens) != PIXEL_COUNT:
            raise ValueError(f"Expected 2304 pixels at selected row {index}, received {len(tokens)}")
        try:
            values = [int(token) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"Pixels must be integers at selected row {index}") from exc
        if min(values) < 0 or max(values) > 255:
            raise ValueError(f"Pixel values must be in [0, 255] at selected row {index}")
        return np.asarray(values, dtype=np.uint8)

    def __len__(self):
        """Trả về số lượng mẫu thuộc split hiện tại.

        Returns:
            int: Số dòng dữ liệu sau khi lọc theo Usage.
        """
        return len(self.frame)

    def __getitem__(self, index):
        """Lấy một mẫu, chuyển ảnh thành Tensor và áp dụng transform.

        Args:
            index (int): Chỉ số mẫu trong Dataset.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Ảnh float32 shape
            (1, 48, 48) và nhãn long.

        Raises:
            TypeError: Nếu transform không trả về Tensor float32.
            ValueError: Nếu transform làm thay đổi shape ảnh yêu cầu.
        """
        row = self.frame.iloc[index]
        label = self._parse_label(row["emotion"], index)
        pixels = self._parse_pixels(row["pixels"], index)
        image = torch.from_numpy(pixels.copy()).to(torch.float32)
        image = image.reshape(1, 48, 48).div_(255.0)
        if self.transform is not None:
            image = self.transform(image)
        if not isinstance(image, torch.Tensor):
            raise TypeError("Transform must return torch.Tensor")
        if image.shape != (1, 48, 48):
            raise ValueError(f"Transform changed required shape: {tuple(image.shape)}")
        if image.dtype != torch.float32:
            raise TypeError(f"Image must be float32, got {image.dtype}")
        return image, torch.tensor(label, dtype=torch.long)


def build_dataloaders(csv_path, batch_size=64, num_workers=0, pin_memory=False):
    """Tạo DataLoader cho train, validation và test theo split gốc.

    Training được shuffle; PublicTest và PrivateTest giữ thứ tự
    tuần tự. Không thực hiện chia lại hoặc trộn các split.

    Args:
        csv_path (str | Path): Đường dẫn đến file FER2013 CSV.
        batch_size (int, optional): Số mẫu trong mỗi batch. Mặc định 64.
        num_workers (int, optional): Số tiến trình tải dữ liệu. Mặc định 0.
        pin_memory (bool, optional): Bật pin memory. Mặc định False.

    Returns:
        dict: Các DataLoader với khóa train, val và test.

    Raises:
        ValueError: Nếu batch_size không dương hoặc num_workers âm.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    loaders = {
        "train": DataLoader(
            FER2013Dataset(csv_path, "Training"), batch_size=batch_size,
            shuffle=True, num_workers=num_workers, pin_memory=pin_memory
        ),
        "val": DataLoader(
            FER2013Dataset(csv_path, "PublicTest"), batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
        "test": DataLoader(
            FER2013Dataset(csv_path, "PrivateTest"), batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
    }
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert isinstance(loaders["val"].sampler, SequentialSampler)
    assert isinstance(loaders["test"].sampler, SequentialSampler)
    return loaders


if __name__ == "__main__":
    """Kiểm tra nhanh DataLoader khi chạy module độc lập.

    Chạy từ thư mục gốc dự án bằng:
        python -m src.data.dataset
    """
    loaders = build_dataloaders("data/raw/fer2013.csv", batch_size=32)
    images, labels = next(iter(loaders["train"]))
    print("images:", images.shape, images.dtype)
    print("labels:", labels.shape, labels.dtype)
