"""N06 - Transforms dùng chung cho 4 model.

Quy ước: mọi transform có chữ ký  t(image, target) -> (image, target)
    - image  : PIL.Image (trước ToTensor) hoặc FloatTensor [3,H,W] (sau ToTensor)
    - target : dict theo contract trong dataset.py
               (boxes xyxy pixel tuyệt đối, labels int64, image_id, area, iscrowd)

QUAN TRỌNG: mọi phép biến đổi hình học PHẢI cập nhật target["boxes"]; box bị mất hoặc quá nhỏ
được loại và labels/area/iscrowd được lọc đồng bộ (xem filter_boxes).

Train      : (Resize) -> [RandomHorizontalFlip, ColorJitter nếu augment=True] -> ToTensor -> [Normalize]
Val / Test : Resize -> ToTensor -> [Normalize]   (KHÔNG augmentation, kết quả tất định)

image_size BẮT BUỘC truyền tường minh khi gọi build_transforms (mỗi model một kích thước,
vd SSD300 = 300); không có giá trị mặc định để tránh model nhận ảnh sai kích thước mà không báo lỗi.

Cấu hình trong default.yaml, mục `transforms`; không có thì dùng mặc định bên dưới:
    transforms:
      normalize: false       # contract: image trong [0,1]; chỉ bật nếu model cần mean/std
      mean: [0.485, 0.456, 0.406]
      std:  [0.229, 0.224, 0.225]
      hflip_p: 0.5
      color_jitter: {brightness: 0.2, contrast: 0.2, saturation: 0.2}
      min_box_size: 1.0
"""
from __future__ import annotations

import random
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance

_BOX_KEYS = ("labels", "area", "iscrowd")  # các khóa theo từng box, cần lọc đồng bộ với boxes


def filter_boxes(target: dict, width: int, height: int, min_size: float = 1.0) -> dict:
    """Cắt box vào trong ảnh [0,W]x[0,H], loại box có w hoặc h < min_size, tính lại area.

    Lọc đồng bộ labels / area / iscrowd; giữ nguyên image_id và các khóa khác.
    """
    boxes = target["boxes"].clone()
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    keep = (w >= min_size) & (h >= min_size)

    out = dict(target)
    out["boxes"] = boxes[keep]
    for key in _BOX_KEYS:
        if key in out:
            out[key] = out[key][keep]
    if "area" in out:
        out["area"] = (w * h)[keep].to(torch.float32)
    return out


def _check_image_size(size) -> int | tuple[int, int]:
    """Kiểm tra image_size: int > 0 hoặc (H, W) gồm 2 số nguyên > 0."""
    if isinstance(size, bool) or size is None:
        raise ValueError(f"image_size không hợp lệ: {size!r}")
    if isinstance(size, int):
        ok = size > 0
        value: int | tuple[int, int] = size
    else:
        try:
            h, w = size
            ok = all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (h, w))
            value = (h, w)
        except (TypeError, ValueError):
            ok, value = False, size
    if not ok:
        raise ValueError(f"image_size phải là int > 0 hoặc (H, W) số nguyên dương, nhận được {size!r}")
    return value


def _require_pil(image, name: str) -> None:
    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} cần PIL.Image (đặt trước ToTensor), nhận được {type(image).__name__}")


class Compose:
    """Ghép chuỗi transform có chữ ký (image, target) -> (image, target)."""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

    def __repr__(self) -> str:
        inner = ", ".join(type(t).__name__ for t in self.transforms)
        return f"Compose([{inner}])"


class Resize:
    """Resize ảnh về kích thước cố định; scale boxes theo tỉ lệ từng trục.

    size: int -> (size, size); hoặc (H, W). Không giữ tỉ lệ (stretch); ảnh dataset đa số 640x640.
    """

    def __init__(self, size: int | Sequence[int], min_box_size: float = 1.0) -> None:
        if isinstance(size, int):
            self.height, self.width = size, size
        else:
            self.height, self.width = int(size[0]), int(size[1])
        self.min_box_size = min_box_size

    def __call__(self, image, target):
        _require_pil(image, "Resize")
        old_w, old_h = image.size
        if (old_w, old_h) == (self.width, self.height):
            return image, target

        image = image.resize((self.width, self.height), Image.BILINEAR)
        scale = torch.tensor(
            [self.width / old_w, self.height / old_h, self.width / old_w, self.height / old_h],
            dtype=torch.float32,
        )
        target = dict(target)
        target["boxes"] = target["boxes"] * scale
        target = filter_boxes(target, self.width, self.height, self.min_box_size)
        return image, target


class RandomHorizontalFlip:
    """Lật ngang với xác suất p; cập nhật boxes: x1' = W - x2, x2' = W - x1."""

    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p phải nằm trong [0, 1]")
        self.p = p

    def __call__(self, image, target):
        if random.random() >= self.p:
            return image, target
        _require_pil(image, "RandomHorizontalFlip")
        width, _ = image.size
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

        boxes = target["boxes"].clone()
        if boxes.numel():
            x1 = width - target["boxes"][:, 2]
            x2 = width - target["boxes"][:, 0]
            boxes[:, 0], boxes[:, 2] = x1, x2
        target = dict(target)
        target["boxes"] = boxes
        return image, target


class ColorJitter:
    """Đổi độ sáng / tương phản / bão hòa ngẫu nhiên trong [1 - x, 1 + x]. Không đổi box."""

    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.2) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    @staticmethod
    def _factor(amount: float) -> float:
        return random.uniform(max(0.0, 1.0 - amount), 1.0 + amount)

    def __call__(self, image, target):
        _require_pil(image, "ColorJitter")
        if self.brightness:
            image = ImageEnhance.Brightness(image).enhance(self._factor(self.brightness))
        if self.contrast:
            image = ImageEnhance.Contrast(image).enhance(self._factor(self.contrast))
        if self.saturation:
            image = ImageEnhance.Color(image).enhance(self._factor(self.saturation))
        return image, target


class ToTensor:
    """PIL -> FloatTensor [3,H,W] trong [0,1]; target giữ nguyên."""

    def __call__(self, image, target):
        if isinstance(image, torch.Tensor):
            return image, target
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)
        return tensor, target


class Normalize:
    """Chuẩn hóa (x - mean) / std trên Tensor [3,H,W]; đặt sau ToTensor."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, image, target):
        if not isinstance(image, torch.Tensor):
            raise TypeError("Normalize cần Tensor (đặt sau ToTensor)")
        return (image - self.mean) / self.std, target


def build_transforms(
    cfg: Optional[dict] = None,
    train: bool = True,
    augment: bool = True,
    *,
    image_size: int | Sequence[int],
    normalize: Optional[bool] = None,
) -> Compose:
    """Dựng pipeline transform từ cấu hình chung.

    Args:
        cfg: dict cấu hình (default.yaml). Đọc mục cfg["transforms"] nếu có; None thì dùng mặc định.
        train: True -> pipeline huấn luyện; False -> val/test (không augmentation).
        augment: bật/tắt augmentation khi train (RQ2: biến thể "No Augmentation" -> augment=False).
            Khi train=False thì tham số này không có tác dụng.
        image_size: BẮT BUỘC, kích thước đầu vào riêng của model (vd SSD300 = 300, YOLOv3 = 416):
            int (ảnh vuông) hoặc (H, W). Chỉ nhận keyword.
        normalize: ép bật/tắt Normalize; mặc định theo cfg (mặc định false).
    """
    t_cfg = (cfg or {}).get("transforms", {}) or {}
    size = _check_image_size(image_size)
    min_box = float(t_cfg.get("min_box_size", 1.0))
    use_norm = t_cfg.get("normalize", False) if normalize is None else normalize

    steps: list[Callable] = [Resize(size, min_box_size=min_box)]

    if train and augment:
        steps.append(RandomHorizontalFlip(p=float(t_cfg.get("hflip_p", 0.5))))
        jitter = t_cfg.get("color_jitter", {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2})
        if jitter:
            steps.append(ColorJitter(**jitter))

    steps.append(ToTensor())
    if use_norm:
        steps.append(
            Normalize(
                t_cfg.get("mean", [0.485, 0.456, 0.406]),
                t_cfg.get("std", [0.229, 0.224, 0.225]),
            )
        )
    return Compose(steps)