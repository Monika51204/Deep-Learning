"""N06 - collate_fn dùng chung.

Dùng:
    from src.data.collate import collate_fn
    loader = DataLoader(dataset, batch_size=..., collate_fn=collate_fn)

Mỗi ảnh có số bbox khác nhau nên KHÔNG thể stack target thành 1 tensor.
    - images : Tensor [B, 3, H, W]  (sau Resize mọi ảnh cùng kích thước)
    - targets: list[dict] độ dài B, mỗi dict đúng contract trong dataset.py
               (boxes [N,4] xyxy, labels [N] int64, image_id [1], area [N], iscrowd [N])

Không pad boxes ở đây. Việc đổi định dạng riêng của từng model (vd cxcywh chuẩn hóa cho
DETR/YOLOv3, hoặc list[Tensor] cho Faster R-CNN) làm ở phía model: `list(images)` là đủ cho
torchvision Faster R-CNN.
"""
from __future__ import annotations

import torch

_REQUIRED_KEYS = ("boxes", "labels", "image_id")


def collate_fn(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    """Gom list[(image, target)] thành (images, targets).

    Raises:
        ValueError: batch rỗng, target thiếu khóa bắt buộc, hoặc các ảnh khác kích thước
            (thường do quên Resize trong transforms).
    """
    if len(batch) == 0:
        raise ValueError("collate_fn nhận batch rỗng")

    images, targets = zip(*batch)

    shapes = {tuple(img.shape) for img in images}
    if len(shapes) != 1:
        raise ValueError(
            f"Các ảnh trong batch khác kích thước: {sorted(shapes)}. "
            "Kiểm tra Resize trong build_transforms."
        )

    for target in targets:
        missing = [k for k in _REQUIRED_KEYS if k not in target]
        if missing:
            raise ValueError(f"target thiếu khóa {missing}")

    return torch.stack(images, dim=0), list(targets)