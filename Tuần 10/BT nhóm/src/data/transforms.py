"""Các phép biến đổi Tensor dành cho ảnh FER2013.

Augmentation chỉ được áp dụng cho split Training. Với PublicTest và
PrivateTest, transform giữ nguyên ảnh đầu vào để đảm bảo quá trình
validation và test không có biến đổi ngẫu nhiên.

Đầu vào và đầu ra của ảnh có dạng (1, 48, 48), dtype torch.float32
và miền giá trị [0, 1].
"""
import math
import torch
import torch.nn.functional as F


class FER2013Transform:
    """Thực hiện augmentation trên Tensor ảnh FER2013.

    Khi training=True, ảnh có thể được lật ngang ngẫu nhiên và xoay
    một góc ngẫu nhiên trong khoảng [-max_rotation_degrees,
    max_rotation_degrees]. Khi training=False, ảnh được giữ nguyên.
    """

    def __init__(self, training=False, horizontal_flip_prob=0.5, max_rotation_degrees=10.0):
        """Khởi tạo cấu hình augmentation.

        Args:
            training (bool, optional): Bật augmentation khi True.
            horizontal_flip_prob (float, optional): Xác suất lật ngang,
                nằm trong [0, 1]. Mặc định 0.5.
            max_rotation_degrees (float, optional): Góc xoay tối đa
                theo độ; góc thực tế được lấy ngẫu nhiên đối xứng
                quanh 0. Mặc định 10 độ.

        Raises:
            ValueError: Nếu xác suất lật ngoài [0, 1] hoặc góc xoay âm.
        """
        if not 0 <= horizontal_flip_prob <= 1:
            raise ValueError("horizontal_flip_prob must be in [0, 1]")
        if max_rotation_degrees < 0:
            raise ValueError("max_rotation_degrees cannot be negative")
        self.training = training
        self.horizontal_flip_prob = horizontal_flip_prob
        self.max_rotation_degrees = max_rotation_degrees

    def __call__(self, image):
        """Áp dụng transform lên một Tensor ảnh.

        Args:
            image (torch.Tensor): Ảnh float32 có shape (1, 48, 48)
                và giá trị trong khoảng [0, 1].

        Returns:
            torch.Tensor: Ảnh sau biến đổi, vẫn có shape (1, 48, 48)
            và được giới hạn giá trị trong [0, 1].

        Raises:
            ValueError: Nếu ảnh đầu vào không đúng dtype hoặc shape.
        """
        if image.shape != (1, 48, 48) or image.dtype != torch.float32:
            raise ValueError("Expected float32 image with shape [1, 48, 48]")
        if not self.training:
            return image

        if torch.rand(()) < self.horizontal_flip_prob:
            image = torch.flip(image, dims=[2])

        if self.max_rotation_degrees:
            angle = (torch.rand(()) * 2 - 1) * self.max_rotation_degrees
            radians = angle * math.pi / 180
            theta = torch.zeros((1, 2, 3), dtype=image.dtype, device=image.device)
            theta[0, 0, 0] = torch.cos(radians)
            theta[0, 0, 1] = -torch.sin(radians)
            theta[0, 1, 0] = torch.sin(radians)
            theta[0, 1, 1] = torch.cos(radians)
            batch = image.unsqueeze(0)
            grid = F.affine_grid(theta, batch.size(), align_corners=False)
            image = F.grid_sample(
                batch, grid, mode="bilinear", padding_mode="zeros",
                align_corners=False
            ).squeeze(0)
        return image.clamp(0.0, 1.0)


def build_transform(split):
    """Tạo transform tương ứng với split FER2013.

    Augmentation chỉ được bật cho Training. PublicTest và PrivateTest
    sử dụng transform identity, không làm thay đổi ảnh.

    Args:
        split (str): Tên split gốc: Training, PublicTest hoặc PrivateTest.

    Returns:
        FER2013Transform: Đối tượng transform được cấu hình theo split.

    Raises:
        ValueError: Nếu split không thuộc ba split được hỗ trợ.
    """
    if split == "Training":
        return FER2013Transform(training=True)
    if split in {"PublicTest", "PrivateTest"}:
        return FER2013Transform(training=False)
    raise ValueError(f"Unknown FER2013 split: {split!r}")
