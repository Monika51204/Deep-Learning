
"""
Shared Model Interface - Drowning Detection Project.

Các model adapter phải tuân thủ:
    - YOLOv3Adapter
    - DETRAdapter
    - SSD300Adapter
    - FasterRCNNAdapter

==========================================================
1. INPUT CONTRACT
==========================================================

Đầu vào lấy từ DataLoader sử dụng collate_fn chung.

images:
    Tensor [B, 3, H, W]
    - RGB
    - Float32
    - Giá trị ảnh sau preprocessing/normalization theo transforms.

targets:
    List[Dict[str, Tensor]], độ dài B.

    Mỗi target gồm:
        boxes:   Tensor [N, 4], định dạng xyxy.
        labels:  Tensor [N], int64.
        image_id: Tensor [1], int64.
        area:    Tensor [N].
        iscrowd: Tensor [N].

Các model adapter tự chuyển đổi dữ liệu nội bộ nếu kiến trúc yêu cầu.

==========================================================
2. TRAINING CONTRACT
==========================================================

Khi model ở chế độ train:

    losses = model(images, targets)

Kết quả:
    Dict[str, Tensor]

Mỗi giá trị loss phải là scalar Tensor.
Training Engine chịu trách nhiệm tổng hợp loss để tối ưu.

==========================================================
3. PREDICTION CONTRACT
==========================================================

Dùng:

    predictions = model.predict(
        images,
        image_ids,
        score_threshold=0.25
    )

Kết quả:
    List[Dict[str, Tensor]], độ dài B.

Mỗi prediction gồm:
    boxes:   Tensor [N, 4], xyxy.
    labels:  Tensor [N], class ID chung.
    scores:  Tensor [N], confidence score.
    image_id: Tensor [1], ID ảnh tương ứng.

==========================================================
4. CLASS MAPPING
==========================================================

Class ID chung theo COCO annotation:

    0: Drowning
    1: Swimming

Mỗi adapter phải chuyển class ID nội bộ về class ID chung
trước khi trả prediction cho Evaluator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Sequence, TypedDict

import torch
from torch import Tensor, nn


# ==========================================================
# PROJECT CONSTANTS
# ==========================================================

NUM_CLASSES = 2

CLASS_NAMES = {
    0: "Drowning",
    1: "Swimming",
}

BOX_FORMAT = "xyxy"

DEFAULT_SCORE_THRESHOLD = 0.25


# ==========================================================
# TYPE DEFINITIONS
# ==========================================================

class DetectionTarget(TypedDict):
    """Ground-truth annotation của một ảnh."""

    boxes: Tensor
    labels: Tensor
    image_id: Tensor
    area: Tensor
    iscrowd: Tensor


class DetectionPrediction(TypedDict):
    """Prediction đã chuẩn hóa của một ảnh."""

    boxes: Tensor
    labels: Tensor
    scores: Tensor
    image_id: Tensor


LossDict = Dict[str, Tensor]


# ==========================================================
# BASE MODEL INTERFACE
# ==========================================================

class DetectionModelAdapter(nn.Module, ABC):
    """
    Abstract base class cho tất cả detection model adapters.

    Các adapter phải triển khai:
        1. forward()
        2. predict()

    train() và eval() được kế thừa từ torch.nn.Module.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(
        self,
        images: Tensor,
        targets: List[DetectionTarget] | None = None,
    ) -> LossDict:
        """
        Forward pass phục vụ huấn luyện.

        Args:
            images:
                Tensor [B, 3, H, W].

            targets:
                List[DetectionTarget], độ dài B.

        Returns:
            Dictionary chứa các thành phần loss.

            Ví dụ:
                {
                    "classification": Tensor[],
                    "bbox_regression": Tensor[]
                }

            Tên các thành phần loss có thể khác nhau
            tùy kiến trúc.

        Notes:
            - Training Engine sẽ tổng hợp các loss.
            - Adapter tự xử lý chuyển đổi dữ liệu nội bộ.
            - Không yêu cầu các kiến trúc có cùng tên loss.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        images: Tensor,
        image_ids: Sequence[Tensor],
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> List[DetectionPrediction]:
        """
        Chạy inference và chuẩn hóa kết quả dự đoán.

        Args:
            images:
                Tensor [B, 3, H, W].

            image_ids:
                Danh sách ID ảnh tương ứng với batch.
                Độ dài phải bằng B.

            score_threshold:
                Ngưỡng confidence để lọc prediction.

        Returns:
            List[DetectionPrediction], độ dài B.

            Mỗi prediction gồm:
                {
                    "boxes": Tensor [N, 4],  # xyxy
                    "labels": Tensor [N],    # class ID chung
                    "scores": Tensor [N],    # confidence
                    "image_id": Tensor [1]
                }

        Notes:
            - boxes phải ở định dạng xyxy.
            - labels phải theo class mapping chung.
            - scores nằm trong khoảng [0, 1].
            - Mọi adapter phải trả cùng cấu trúc.
        """
        raise NotImplementedError


# ==========================================================
# SHARED UTILITIES
# ==========================================================

def validate_images(images: Tensor) -> None:
    """
    Kiểm tra cấu trúc batch ảnh đầu vào.
    """

    if not isinstance(images, Tensor):
        raise TypeError("images phải là torch.Tensor")

    if images.ndim != 4:
        raise ValueError(
            f"images phải có shape [B, C, H, W], nhận được {images.shape}"
        )

    if images.shape[0] == 0:
        raise ValueError("Batch ảnh không được rỗng")

    if images.shape[1] != 3:
        raise ValueError(
            f"Yêu cầu ảnh RGB có 3 channels, nhận được {images.shape[1]}"
        )


def validate_targets(
    targets: List[DetectionTarget],
    batch_size: int,
) -> None:
    """
    Kiểm tra cấu trúc targets theo Data Contract chung.
    """

    if not isinstance(targets, list):
        raise TypeError("targets phải là list[dict]")

    if len(targets) != batch_size:
        raise ValueError(
            f"Số targets ({len(targets)}) không khớp batch size ({batch_size})"
        )

    required_keys = (
        "boxes",
        "labels",
        "image_id",
        "area",
        "iscrowd",
    )

    for index, target in enumerate(targets):
        missing = [key for key in required_keys if key not in target]

        if missing:
            raise ValueError(
                f"Target tại vị trí {index} thiếu keys: {missing}"
            )

        boxes = target["boxes"]
        labels = target["labels"]

        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError(
                f"Target {index}: boxes phải có shape [N, 4]"
            )

        if labels.ndim != 1:
            raise ValueError(
                f"Target {index}: labels phải có shape [N]"
            )

        if boxes.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Target {index}: số boxes và labels không khớp"
            )


def validate_image_ids(
    image_ids: Sequence[Tensor],
    batch_size: int,
) -> None:
    """
    Kiểm tra danh sách image IDs dùng cho prediction.
    """

    if len(image_ids) != batch_size:
        raise ValueError(
            f"Số image_ids ({len(image_ids)}) "
            f"không khớp batch size ({batch_size})"
        )

    for index, image_id in enumerate(image_ids):
        if not isinstance(image_id, Tensor):
            raise TypeError(
                f"image_ids[{index}] phải là torch.Tensor"
            )

        if image_id.numel() != 1:
            raise ValueError(
                f"image_ids[{index}] phải chứa đúng một ID"
            )