"""N06 - Dataset class dùng chung cho 4 model (SSD300, Faster R-CNN, YOLOv3, DETR).

CONTRACT (mọi model dùng chung, không tự viết loader riêng):
    __getitem__(idx) -> (image, target)
        image  : torch.FloatTensor [3, H, W]; mặc định giá trị [0, 1].
                 Nếu bật Normalize trong build_transforms, ảnh sẽ được chuẩn hóa theo mean/std.
        target : dict
            "boxes"    : torch.FloatTensor [N, 4], xyxy, pixel tuyệt đối
            "labels"   : torch.int64 [N]  (= category_id COCO + label_offset)
            "image_id" : torch.int64 [1]  (id ảnh trong COCO JSON)
            "area"     : torch.FloatTensor [N]
            "iscrowd"  : torch.int64 [N]

Mã lớp thống nhất theo COCO và annotation_audit.md:
    0 = Drowning, 1 = Swimming
    default.yaml phải khai báo class_names theo đúng thứ tự này.
    label_offset = 0 : giữ nguyên category_id COCO (phù hợp YOLOv3/DETR zero-based).
    label_offset = 1 : dịch nhãn lên 1 để chừa 0 cho background (torchvision detection models,
                       ví dụ Faster R-CNN và SSD). Việc chọn offset phụ thuộc implementation model.

Chia dữ liệu (KHÔNG tự chia lại, chỉ đọc manifest của N05; chống leakage do N05 đảm bảo
bằng assert_no_video_leakage(), Dataset không kiểm tra lại):
    video_group_manifest.csv: video_id, split, fold, source_video, mapping_verified, manifest_version
    Manifest ở mức VIDEO, nên ảnh -> video_id được tra qua:
        (1) trường "video_id" trong COCO image (nếu có), hoặc
        (2) data/metadata/video_mapping.csv (file_name -> video_id).

    Manifest hiện tại: split in {development, test}; fold in {1, 2, 3} (test: fold = NA).
    split="test"  : các video có split == "test"; fold phải là None.
    split="train" : các video development có fold != fold truyền vào (fold là 1, 2 hoặc 3).
    split="val"   : các video development có fold == fold truyền vào.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

try:  # Import theo package khi chạy trong repository.
    from .transforms import ToTensor
except ImportError:  # Cho phép chạy test trực tiếp khi 4 file nằm cùng thư mục upload.
    from transforms import ToTensor

_TRUE_VALUES = {"true", "1", "yes", "y", "t"}
_VALID_SPLITS = ("train", "val", "test")

# Theo annotation_audit.md (không lấy từ default.yaml).
CLASS_NAMES = {0: "Drowning", 1: "Swimming"}
DEFAULT_IMAGE_ROOT = "data/raw/images"


class DrowningDetectionDataset(Dataset):
    """Đọc ảnh + annotation COCO theo image_id, lọc theo manifest (split/fold)."""

    def __init__(
        self,
        coco_json: str | Path = "data/processed/annotations_coco.json",
        image_root: str | Path = DEFAULT_IMAGE_ROOT,
        manifest_csv: str | Path = "data/splits/video_group_manifest.csv",
        split: str = "train",
        fold: Optional[int] = None,
        transforms: Optional[Callable] = None,
        label_offset: int = 0,
        mapping_csv: str | Path = "data/metadata/video_mapping.csv",
        test_split_name: str = "test",
    ) -> None:
        super().__init__()
        if split not in _VALID_SPLITS:
            raise ValueError(f"split phải thuộc {_VALID_SPLITS}, nhận được {split!r}")
        if split == "test" and fold is not None:
            raise ValueError("split='test' không dùng fold (Test độc lập với CV).")
        if split in ("train", "val") and fold is None:
            raise ValueError(f"split={split!r} cần truyền fold (1, 2 hoặc 3 theo manifest).")
        if label_offset not in (0, 1):
            raise ValueError("label_offset chỉ nhận 0 hoặc 1.")

        self.coco_json = Path(coco_json)
        self.image_root = Path(image_root)
        self.manifest_csv = Path(manifest_csv)
        self.mapping_csv = Path(mapping_csv)
        self.split = split
        self.fold = fold
        self.transforms = transforms
        self.label_offset = label_offset
        self.test_split_name = test_split_name.lower()

        self.images: dict[int, dict] = {}
        self.anns: dict[int, list[dict]] = {}
        self._load_coco(self.coco_json)
        self.ids: list[int] = self._select_ids(self.manifest_csv, split, fold)

    # ---- tạo từ config -------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: dict | str | Path,
        split: str,
        fold: Optional[int] = None,
        transforms: Optional[Callable] = None,
        label_offset: int = 0,
        **kwargs,
    ) -> "DrowningDetectionDataset":
        """Dựng dataset từ configs/common/default.yaml (dict hoặc đường dẫn yaml)."""
        if not isinstance(cfg, dict):
            import yaml  # import trễ để file vẫn import được khi chưa cài PyYAML

            with open(cfg, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        data = cfg["data"]
        # image_root và class_names theo audit; chỉ đổi khi truyền image_root=... tường minh.
        image_root = kwargs.pop("image_root", data.get("image_root", DEFAULT_IMAGE_ROOT))
        return cls(
            coco_json=data["annotation_file"],
            image_root=image_root,
            manifest_csv=data["manifest_file"],
            split=split,
            fold=fold,
            transforms=transforms,
            label_offset=label_offset,
            **kwargs,
        )

    # ---- nạp dữ liệu ---------------------------------------------------
    def _load_coco(self, coco_json: Path) -> None:
        with open(coco_json, "r", encoding="utf-8") as f:
            coco = json.load(f)
        for key in ("images", "annotations", "categories"):
            if key not in coco:
                raise ValueError(f"COCO JSON thiếu khóa {key!r}")

        self.images = {int(img["id"]): img for img in coco["images"]}
        self.anns = {image_id: [] for image_id in self.images}
        for ann in coco["annotations"]:
            image_id = int(ann["image_id"])
            if image_id not in self.anns:
                raise ValueError(f"annotation {ann.get('id')} trỏ tới image_id {image_id} không tồn tại")
            self.anns[image_id].append(ann)
        self.categories = {int(c["id"]): c["name"] for c in coco["categories"]}
        if self.categories != CLASS_NAMES:
            raise ValueError(f"Mã lớp COCO {self.categories} khác audit {CLASS_NAMES}")

    def _image_to_video(self) -> dict[int, str]:
        """image_id -> video_id: lấy từ COCO nếu có, không thì tra video_mapping.csv (sản phẩm N02).

        Ảnh unresolved trong mapping có video_id rỗng nên tự bị bỏ qua; việc xác minh nằm ở N02.
        """
        result: dict[int, str] = {}
        need_mapping = []
        for image_id, info in self.images.items():
            vid = str(info.get("video_id", "")).strip()
            if vid:
                result[image_id] = vid
            else:
                need_mapping.append(image_id)

        if need_mapping:
            if not self.mapping_csv.exists():
                raise FileNotFoundError(
                    f"COCO không có video_id và không tìm thấy {self.mapping_csv} để tra video."
                )
            mp = pd.read_csv(self.mapping_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            name_to_video = {
                name.strip(): vid.strip()
                for name, vid in zip(mp["file_name"], mp["video_id"])
                if vid.strip()
            }
            for image_id in need_mapping:
                vid = name_to_video.get(str(self.images[image_id]["file_name"]).strip(), "")
                if vid:
                    result[image_id] = vid
        return result

    def _select_ids(self, manifest_csv: Path, split: str, fold: Optional[int]) -> list[int]:
        manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        required = {"video_id", "split", "fold", "mapping_verified"}
        missing = required - set(manifest.columns)
        if missing:
            raise ValueError(f"manifest thiếu cột: {sorted(missing)}")

        manifest["video_id"] = manifest["video_id"].str.strip()
        manifest["split"] = manifest["split"].str.strip().str.lower()
        manifest["fold"] = pd.to_numeric(manifest["fold"], errors="coerce")
        verified = manifest["mapping_verified"].str.strip().str.lower().isin(_TRUE_VALUES)
        manifest = manifest[verified]

        is_test = manifest["split"] == self.test_split_name
        test_videos = set(manifest.loc[is_test, "video_id"])
        dev = manifest[~is_test]

        if split == "test":
            videos = test_videos
        else:
            valid_folds = sorted(dev["fold"].dropna().astype(int).unique().tolist())
            if fold not in valid_folds:
                raise ValueError(f"fold={fold!r} không có trong manifest; các fold hợp lệ: {valid_folds}")
            in_fold = dev["fold"] == fold
            videos = set(dev.loc[in_fold if split == "val" else (~in_fold & dev["fold"].notna()), "video_id"])

        img_to_video = self._image_to_video()
        unmapped = [i for i in self.images if i not in img_to_video]
        if unmapped:
            warnings.warn(f"{len(unmapped)} ảnh trong COCO không có video_id; bị bỏ qua.")

        ids = sorted(i for i, v in img_to_video.items() if v in videos)
        if not ids:
            raise ValueError(f"Không có ảnh nào cho split={split!r}, fold={fold!r}. Kiểm tra manifest/mapping.")
        return ids

    # ---- chuyển đổi ----------------------------------------------------
    @staticmethod
    def _coco_to_xyxy(bbox_xywh: list[float]) -> list[float]:
        """COCO [x, y, w, h] -> [x1, y1, x2, y2]."""
        x, y, w, h = bbox_xywh
        return [x, y, x + w, y + h]

    def _load_image(self, file_name: str) -> Image.Image:
        path = self.image_root / file_name
        if not path.exists():
            path = self.image_root / Path(file_name).name  # file_name trong COCO có thể kèm thư mục
        if not path.exists():
            raise FileNotFoundError(f"Không thấy ảnh: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")

    def _build_target(self, image_id: int) -> dict:
        boxes, labels, areas, crowds = [], [], [], []
        for ann in self.anns[image_id]:
            x1, y1, x2, y2 = self._coco_to_xyxy(ann["bbox"])
            if x2 <= x1 or y2 <= y1:
                continue  # bỏ box suy biến (validate_coco đã loại, đây là lớp bảo vệ thứ hai)
            boxes.append([x1, y1, x2, y2])
            labels.append(int(ann["category_id"]) + self.label_offset)
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            crowds.append(int(ann.get("iscrowd", 0)))

        return {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(crowds, dtype=torch.int64),
        }

    # ---- Dataset API ---------------------------------------------------
    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        image_id = self.ids[idx]
        image = self._load_image(self.images[image_id]["file_name"])
        target = self._build_target(image_id)

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        image, target = ToTensor()(image, target)  # PIL -> Tensor [3,H,W]; Tensor thì giữ nguyên
        return image, target

    def get_image_ids(self) -> list[int]:
        """Danh sách image_id đang dùng (so sánh giữa 4 model để chắc chắn cùng IDs)."""
        return list(self.ids)