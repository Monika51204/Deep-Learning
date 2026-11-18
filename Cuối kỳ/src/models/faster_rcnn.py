"""N07 - Faster R-CNN adapter và smoke test (người phụ trách: Nghi).

Bao ``fasterrcnn_resnet50_fpn`` của torchvision thành adapter tuân thủ giao diện chung
``src/models/interface.py``.

Nội dung chính
    build_faster_rcnn()           Dựng adapter từ config (pretrained COCO / ImageNet / không).
    FasterRCNNAdapter.forward()   Trả dict loss, dùng được ở cả train và eval (validation loss).
    FasterRCNNAdapter.predict()   Trả bbox xyxy, class ID chung, confidence và image_id.
    smoke_test()                  Chạy thử 1 batch train, 1 batch val và 1 lần predict.

Quy ước nhãn
    * Contract chung (dataset, evaluator): 0 = Drowning, 1 = Swimming.
    * torchvision dành 0 cho background, nên bên trong dùng 1 = Drowning, 2 = Swimming
      (num_classes = NUM_CLASSES + 1 = 3).
    * Adapter tự cộng 1 khi nhận targets (forward) và tự trừ 1 khi trả prediction (predict),
      vì vậy Dataset phải dùng ``label_offset=0``. Nếu dùng ``label_offset=1`` nhãn sẽ bị cộng
      hai lần; forward() báo lỗi rõ ràng khi gặp nhãn >= NUM_CLASSES.

Chuẩn hóa ảnh
    * Mặc định ``internal_normalize: true``: Dataset trả ảnh trong [0, 1] (không Normalize),
      torchvision tự normalize theo mean/std của ImageNet.
    * Nếu transforms chung đã Normalize, đặt ``internal_normalize: false`` để không chuẩn hóa 2 lần.

Ngưỡng score
    ``box_score_thresh`` (ngưỡng nội bộ của torchvision) phải <= ``inference.eval_score_threshold``,
    nếu không các box điểm thấp bị cắt trước khi tính mAP. build_faster_rcnn() kiểm tra điều này.

Cách chạy smoke test
        python -m src.models.faster_rcnn --real-data --fold 1 --common-config configs/common/default.yaml
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torchvision
from torch import Tensor
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.models.interface import (
    DEFAULT_SCORE_THRESHOLD,
    NUM_CLASSES,
    DetectionModelAdapter,
    DetectionPrediction,
    DetectionTarget,
    LossDict,
    validate_image_ids,
    validate_images,
    validate_targets,
)

LABEL_OFFSET = 1  # chua cho background = 0 (torchvision)
DEFAULT_CONFIG_PATH = "configs/baselines/faster_rcnn.yaml"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PRETRAINED_CHOICES = ("coco", "imagenet", "none")

ARCHITECTURE = "fasterrcnn_resnet50_fpn"

MODEL_DEFAULTS: Dict[str, Any] = {
    "architecture": ARCHITECTURE,  # chi ho tro ResNet-50 FPN cua torchvision
    "pretrained": "coco",  # coco | imagenet | none
    "trainable_backbone_layers": 3,  # chi ap dung khi co pretrained (0..5)
    "num_classes": NUM_CLASSES,
    "min_size": 640,
    "max_size": 640,
    "internal_normalize": True,
    "box_score_thresh": 0.001,  # nguong noi bo torchvision; PHAI <= inference.eval_score_threshold
    "box_nms_thresh": 0.5,
    "box_detections_per_img": 100,  # = maxDets cua COCOeval trong metrics.py
}


# ==========================================================
# CONFIG
# ==========================================================
def _load_cfg(cfg: Union[dict, str, Path, None]) -> Dict[str, Any]:
    """Đọc config từ dict hoặc đường dẫn yaml; trả về toàn bộ nội dung (mục ``model``, ``inference``, ...)."""
    if cfg is None:
        cfg = DEFAULT_CONFIG_PATH
    if not isinstance(cfg, dict):
        import yaml  # import tre de file van import duoc khi chua cai PyYAML

        with open(cfg, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    return dict(cfg)


# ==========================================================
# ADAPTER
# ==========================================================
class FasterRCNNAdapter(DetectionModelAdapter):
    """Adapter Faster R-CNN (ResNet-50 FPN) tuân thủ ``DetectionModelAdapter``.

    Attributes:
        detector: mô hình torchvision, đầu phân loại đã thay thành NUM_CLASSES + 1 lớp.
        meta: thông tin ghi vào báo cáo (kiến trúc, nguồn pretrained, phiên bản thư viện, ...).
    """

    def __init__(self, detector: torch.nn.Module, meta: Optional[Dict[str, Any]] = None) -> None:
        """
        Args:
            detector: ``FasterRCNN`` của torchvision.
            meta: dict mô tả cấu hình, do build_faster_rcnn() điền.
        """
        super().__init__()
        self.detector = detector
        self.meta: Dict[str, Any] = meta or {}

    # ---------- helpers ----------
    @staticmethod
    def _as_image_list(images: Union[Tensor, Sequence[Tensor]]) -> List[Tensor]:
        """Chuẩn hóa đầu vào ảnh thành list Tensor [3, H, W].

        Args:
            images: Tensor [B, 3, H, W] hoặc list/tuple Tensor [3, H, W].

        Raises:
            TypeError: đầu vào không phải Tensor hay list khác rỗng.
            ValueError: có phần tử không phải Tensor [3, H, W].
        """
        if isinstance(images, Tensor):
            validate_images(images)
            return list(images.unbind(0))
        if isinstance(images, (list, tuple)) and len(images) > 0:
            for i, im in enumerate(images):
                if not isinstance(im, Tensor) or im.ndim != 3 or im.shape[0] != 3:
                    raise ValueError(f"images[{i}] phai la Tensor [3,H,W]")
            return list(images)
        raise TypeError("images phai la Tensor [B,3,H,W] hoac list Tensor [3,H,W] khong rong")

    @staticmethod
    def _to_torchvision_targets(targets: List[DetectionTarget], device: torch.device) -> List[Dict[str, Tensor]]:
        """Đổi targets chung sang định dạng torchvision (boxes xyxy float32, labels + 1).

        Raises:
            ValueError: label ngoài [0, NUM_CLASSES - 1] (thường do Dataset dùng label_offset=1).
        """
        out = []
        for i, t in enumerate(targets):
            boxes = t["boxes"].to(device=device, dtype=torch.float32).reshape(-1, 4)
            labels = t["labels"].to(device=device, dtype=torch.int64)
            if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES):
                raise ValueError(
                    f"targets[{i}]: labels phai thuoc [0, {NUM_CLASSES - 1}] (contract chung). "
                    "Dataset phai dung label_offset=0; adapter tu cong 1 noi bo."
                )
            out.append({"boxes": boxes, "labels": labels + LABEL_OFFSET})
        return out

    @contextlib.contextmanager
    def _loss_mode(self):
        """Context manager cho phép tính loss khi model đang ở eval mode (để lấy validation loss).
        torchvision chỉ trả loss khi ``training=True``. Ở đây chỉ lật cờ ``training`` của 3 module
        cấp cao (detector, rpn, roi_heads), không động vào backbone, nên BatchNorm (khi train from
        scratch) không cập nhật running stats; Faster R-CNN không có Dropout. Trạng thái cũ được
        khôi phục khi thoát.
        """
        parts = [self.detector, self.detector.rpn, self.detector.roi_heads]
        prev = [m.training for m in parts]
        for m in parts:
            m.training = True
        try:
            yield
        finally:
            for m, p in zip(parts, prev):
                m.training = p

    # ---------- training contract ----------
    def forward(self, images: Tensor, targets: List[DetectionTarget] | None = None) -> LossDict:
        """Tính loss huấn luyện hoặc validation.
        Args:
            images: Tensor [B, 3, H, W] (hoặc list Tensor [3, H, W]).
            targets: list độ dài B theo contract chung (labels 0/1, boxes xyxy).

        Returns:
            Dict loss scalar: ``loss_classifier``, ``loss_box_reg``, ``loss_objectness``,
            ``loss_rpn_box_reg``. Ở eval mode vẫn trả loss (gọi trong ``torch.no_grad()`` để
            không tính gradient).

        Raises:
            ValueError: ``targets`` là None (muốn lấy bbox hãy dùng predict()).
        """
        image_list = self._as_image_list(images)
        if targets is None:
            raise ValueError("forward() can targets de tra loss. Dung predict() de suy luan.")
        validate_targets(targets, len(image_list))
        tv_targets = self._to_torchvision_targets(targets, image_list[0].device)

        ctx = contextlib.nullcontext() if self.detector.training else self._loss_mode()
        with ctx:
            losses = self.detector(image_list, tv_targets)
        return dict(losses)

    # ---------- prediction contract ----------
    @torch.no_grad()
    def predict(
        self,
        images: Union[Tensor, Sequence[Tensor]],
        image_ids: Optional[Sequence[Tensor]] = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> List[DetectionPrediction]:
        """Chạy suy luận và chuẩn hóa kết quả theo contract chung.
        Args:
            images: Tensor [B, 3, H, W] (hoặc list Tensor [3, H, W]).
            image_ids: danh sách ID ảnh, độ dài B. Tùy chọn (khác interface.py một chút) vì
                ``metrics.measure_latency`` gọi ``predict([img])`` không kèm image_ids;
                khi thiếu, ``image_id`` = -1.
            score_threshold: chỉ giữ box có score >= ngưỡng. Khi tính mAP nên dùng ngưỡng thấp
                (0.001); khi demo dùng 0.25.

        Returns:
            List độ dài B, mỗi phần tử gồm ``boxes`` [N, 4] xyxy, ``labels`` [N]
            (0 = Drowning, 1 = Swimming), ``scores`` [N] và ``image_id`` [1].

        Notes:
            Mode train/eval của model được khôi phục như trước khi gọi.
        """
        image_list = self._as_image_list(images)
        if image_ids is not None:
            validate_image_ids(image_ids, len(image_list))

        was_training = self.training
        self.eval()
        try:
            outputs = self.detector(image_list)
        finally:
            self.train(was_training)

        results: List[DetectionPrediction] = []
        for i, out in enumerate(outputs):
            keep = out["scores"] >= score_threshold
            boxes = out["boxes"][keep].float()
            labels = (out["labels"][keep] - LABEL_OFFSET).to(torch.int64)
            scores = out["scores"][keep].float()
            if image_ids is not None:
                image_id = image_ids[i].reshape(1).to(device=boxes.device, dtype=torch.int64)
            else:
                image_id = torch.full((1,), -1, dtype=torch.int64, device=boxes.device)
            results.append({"boxes": boxes, "labels": labels, "scores": scores, "image_id": image_id})
        return results


# ==========================================================
# FACTORY
# ==========================================================
def build_faster_rcnn(cfg: Union[dict, str, Path, None] = None, **overrides: Any) -> FasterRCNNAdapter:
    """Dựng FasterRCNNAdapter từ config.

    Args:
        cfg: dict hoặc đường dẫn yaml (mặc định ``configs/baselines/faster_rcnn.yaml``).
            Đọc mục ``model`` và ``inference.eval_score_threshold``.
        **overrides: ghi đè khóa trong mục ``model`` (ví dụ ``pretrained="none"`` cho RQ2).
            ``pretrained`` nhận ``coco | imagenet | none``; ``true`` / ``false`` được hiểu
            lần lượt là ``coco`` / ``none``.

    Returns:
        FasterRCNNAdapter; ``adapter.meta`` chứa phiên bản thư viện và nguồn pretrained để ghi báo cáo.

    Raises:
        ValueError: architecture không được hỗ trợ, ``pretrained`` không hợp lệ, ``num_classes``
            khác NUM_CLASSES, hoặc ``box_score_thresh`` lớn hơn ngưỡng evaluation.
    """
    full = _load_cfg(cfg)
    m = {**MODEL_DEFAULTS, **full.get("model", full), **overrides}
    if m["architecture"] != ARCHITECTURE:
        raise ValueError(f"architecture={m['architecture']!r} khong duoc ho tro; chi co {ARCHITECTURE!r}")
    # Dong bo voi evaluation: nguong noi bo cao hon nguong eval se cat bot box truoc khi tinh mAP.
    eval_thr = (full.get("inference") or {}).get("eval_score_threshold")
    if eval_thr is not None and float(m["box_score_thresh"]) > float(eval_thr):
        raise ValueError(
            f"box_score_thresh={m['box_score_thresh']} > inference.eval_score_threshold={eval_thr}: "
            "ha box_score_thresh xuong <= nguong eval."
        )
    # Chấp nhận cả kiểu cũ của config: true -> coco, false -> none.
    raw = m["pretrained"]
    pretrained = ("coco" if raw else "none") if isinstance(raw, bool) else str(raw).strip().lower()
    pretrained = {"true": "coco", "false": "none"}.get(pretrained, pretrained)
    if pretrained not in PRETRAINED_CHOICES:
        raise ValueError(f"pretrained phai thuoc {PRETRAINED_CHOICES}, nhan duoc {pretrained!r}")
    if int(m["num_classes"]) != NUM_CLASSES:
        raise ValueError(f"num_classes={m['num_classes']} khac NUM_CLASSES={NUM_CLASSES} cua interface")

    weights = weights_backbone = None
    if pretrained == "coco":
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    elif pretrained == "imagenet":
        weights_backbone = ResNet50_Weights.IMAGENET1K_V1

    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if m["internal_normalize"] else ([0.0] * 3, [1.0] * 3)
    kwargs: Dict[str, Any] = dict(
        weights=weights,
        weights_backbone=weights_backbone,
        min_size=int(m["min_size"]),
        max_size=int(m["max_size"]),
        image_mean=mean,
        image_std=std,
        box_score_thresh=float(m["box_score_thresh"]),
        box_nms_thresh=float(m["box_nms_thresh"]),
        box_detections_per_img=int(m["box_detections_per_img"]),
    )
    if pretrained != "none":  # torchvision canh bao/ghi de neu truyen khi khong co pretrained
        kwargs["trainable_backbone_layers"] = int(m["trainable_backbone_layers"])

    # Khong truyen num_classes o day: weights COCO bat buoc 91 lop. Thay head ngay sau do.
    detector = fasterrcnn_resnet50_fpn(**kwargs)
    in_features = detector.roi_heads.box_predictor.cls_score.in_features
    detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)

    meta = {
        "architecture": ARCHITECTURE,
        "pretrained": pretrained,
        "pretrained_source": {
            "coco": "torchvision FasterRCNN_ResNet50_FPN_Weights.COCO_V1 (toan bo detector, COCO train2017)",
            "imagenet": "torchvision ResNet50_Weights.IMAGENET1K_V1 (chi backbone; FPN/RPN/head khoi tao ngau nhien)",
            "none": "khong dung pretrained (train from scratch)",
        }[pretrained],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "label_offset_internal": LABEL_OFFSET,
        "internal_normalize": bool(m["internal_normalize"]),
        "min_size": int(m["min_size"]),
        "max_size": int(m["max_size"]),
        "box_score_thresh": float(m["box_score_thresh"]),
        "box_detections_per_img": int(m["box_detections_per_img"]),
    }
    return FasterRCNNAdapter(detector, meta=meta)


# ==========================================================
# SMOKE TEST
# ==========================================================
def _check(cond: bool, msg: str) -> None:
    """Ném RuntimeError nếu điều kiện sai, để smoke test dừng ngay tại điểm lỗi."""
    if not cond:
        raise RuntimeError(f"SMOKE TEST FAIL: {msg}")


def _synthetic_batch(batch_size: int, size: int, device: torch.device):
    """Sinh 1 batch dữ liệu giả (ảnh ngẫu nhiên, 2 box mỗi ảnh) đúng contract Dataset, để smoke test chạy độc lập."""
    images = torch.rand(batch_size, 3, size, size, device=device)
    targets = []
    for i in range(batch_size):
        n = 2
        xy = torch.rand(n, 2) * (size * 0.4)
        wh = torch.rand(n, 2) * (size * 0.3) + 32
        boxes = torch.cat([xy, xy + wh], dim=1)
        targets.append(
            {
                "boxes": boxes.to(device),
                "labels": torch.randint(0, NUM_CLASSES, (n,), device=device),
                "image_id": torch.tensor([i + 1], dtype=torch.int64, device=device),
                "area": ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).to(device),
                "iscrowd": torch.zeros(n, dtype=torch.int64, device=device),
            }
        )
    return images, targets


def _real_batches(common_cfg: str, fold: int, batch_size: int, image_size: int,
                  normalize: bool, device: torch.device):
    """Lấy 1 batch train và 1 batch val từ pipeline dữ liệu chung.

    Dùng đúng các thành phần chung của dự án, không tự viết loader:
        * ``build_transforms()`` (src/data/transforms.py): Resize về ``image_size`` của model;
          train có augmentation, val không.
        * ``DrowningDetectionDataset`` (src/data/dataset.py) với ``label_offset=0``
          (adapter tự cộng 1 bên trong).
        * ``collate_fn`` (src/data/collate.py): stack ảnh [B, 3, H, W], giữ targets dạng list[dict],
          kiểm tra batch không rỗng, ảnh cùng kích thước, target đủ khóa bắt buộc.

    Args:
        common_cfg: đường dẫn ``configs/common/default.yaml``.
        fold: fold CV (1, 2 hoặc 3 theo manifest).
        batch_size: số ảnh mỗi batch.
        image_size: kích thước đầu vào của model (lấy từ config, không hardcode).
        normalize: False khi model tự normalize (``internal_normalize=true``) để tránh chuẩn hóa 2 lần.
        device: thiết bị đưa batch lên.

    Returns:
        ``[(images_train, targets_train), (images_val, targets_val)]``.
    """
    import yaml
    from torch.utils.data import DataLoader

    from src.data.collate import collate_fn
    from src.data.dataset import DrowningDetectionDataset
    from src.data.transforms import build_transforms

    with open(common_cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out = []
    for split in ("train", "val"):
        tf = build_transforms(cfg, train=(split == "train"), augment=True,
                              image_size=image_size, normalize=normalize)
        ds = DrowningDetectionDataset.from_config(cfg, split=split, fold=fold,
                                                  transforms=tf, label_offset=0)
        images, targets = next(iter(DataLoader(ds, batch_size=batch_size, shuffle=False,
                                               collate_fn=collate_fn)))
        out.append((images.to(device), [{k: v.to(device) for k, v in t.items()} for t in targets]))
    return out


def smoke_test(
    cfg: Union[dict, str, Path, None] = None,
    device: str = "cuda",
    batch_size: int = 2,
    real_data: bool = False,
    common_cfg: str = "configs/common/default.yaml",
    fold: int = 1,
    **overrides: Any,
) -> Dict[str, Any]:
    """
    Kiểm tra: kích thước ảnh, nhãn đầu vào (0/1), mapping nhãn thực tế (+1 khi vào torchvision,
    -1 khi ra), loss hữu hạn ở cả train và eval, cấu trúc và giá trị của prediction (shape, dtype,
    score trong [0, 1], bbox xyxy hữu hạn, image_id khớp), mode train/eval được khôi phục, và
    kiểu gọi ``predict([img])`` của ``metrics.measure_latency``.

    Args:
        cfg: config model (dict hoặc yaml); mặc định ``configs/baselines/faster_rcnn.yaml``.
        device: ``"cuda"`` hoặc ``"cpu"`` (tự chuyển sang cpu nếu không có GPU).
        batch_size: số ảnh mỗi batch.
        real_data: True dùng Dataset thật qua pipeline chung, False dùng dữ liệu giả.
        common_cfg: ``configs/common/default.yaml`` (chỉ dùng khi ``real_data=True``).
        fold: fold CV (chỉ dùng khi ``real_data=True``).
        **overrides: ghi đè mục ``model`` (ví dụ ``pretrained="none"``).

    Returns:
        Dict thông tin lần chạy (thiết bị, kích thước ảnh, phân bố nhãn, ``meta`` của model).

    Raises:
        RuntimeError: một kiểm tra thất bại.
    """
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = build_faster_rcnn(cfg, **overrides).to(dev)

    size = model.meta["min_size"]  # kich thuoc dau vao lay tu config, khong hardcode
    if real_data:
        (tr_x, tr_t), (va_x, va_t) = _real_batches(
            common_cfg, fold, batch_size, size,
            normalize=not model.meta["internal_normalize"], device=dev)
    else:
        tr_x, tr_t = _synthetic_batch(batch_size, size, dev)
        va_x, va_t = _synthetic_batch(batch_size, size, dev)

    for x in (tr_x, va_x):
        _check(tuple(x.shape[-2:]) == (size, size), f"anh phai co kich thuoc {size}x{size}, nhan {tuple(x.shape[-2:])}")
    for t in tr_t + va_t:
        _check(bool(torch.isfinite(t["boxes"]).all()), "boxes dau vao chua NaN/inf")
        _check(t["labels"].numel() == 0 or (int(t["labels"].min()) >= 0 and int(t["labels"].max()) < NUM_CLASSES),
               "label dau vao ngoai {0,1}: dataset phai dung label_offset=0")

    # 1) train batch
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3, momentum=0.9)
    seen: list = []

    def _grab(module, args):  # doc targets thuc su duoc dua vao torchvision
        seen.append([t["labels"].clone() for t in args[1]])

    handle = model.detector.register_forward_pre_hook(_grab)
    losses = model(tr_x, tr_t)
    handle.remove()
    for got, t in zip(seen[0], tr_t):
        _check(torch.equal(got.cpu(), t["labels"].cpu() + 1), "torchvision phai nhan label = label chung + 1")
    _check(isinstance(losses, dict) and len(losses) > 0, "forward(train) phai tra dict loss")
    for k, v in losses.items():
        _check(v.ndim == 0 and torch.isfinite(v), f"loss {k} phai la scalar huu han, nhan {v}")
    total = sum(losses.values())
    opt.zero_grad()
    total.backward()
    opt.step()
    _check(model.training, "model phai van o train mode sau forward(train)")

    # 2) validation batch (eval mode, van tra loss)
    model.eval()
    with torch.no_grad():
        val_losses = model(va_x, va_t)
    _check(set(val_losses) == set(losses), "val loss phai co cung khoa voi train loss")
    _check(all(torch.isfinite(v) and v.ndim == 0 for v in val_losses.values()), "val loss khong hop le")
    _check(not model.training and not model.detector.rpn.training, "eval mode bi lat sau khi tinh val loss")

    # 3) predict (score_threshold=0 de chac chan co box de kiem tra shape/label)
    ids = [t["image_id"] for t in va_t]
    cap: list = []
    h = model.detector.register_forward_hook(lambda module, args, out: cap.append(out))
    preds = model.predict(va_x, ids, score_threshold=0.0)
    h.remove()
    for r, p in zip(cap[0], preds):  # raw torchvision (nhan 1..2) -> predict (nhan 0..1)
        if r["labels"].numel():
            _check(1 <= int(r["labels"].min()) and int(r["labels"].max()) <= NUM_CLASSES,
                   "label torchvision phai thuoc {1,2}")
        _check(torch.equal(r["labels"] - 1, p["labels"]), "predict phai tra label torchvision - 1")
        _check(torch.equal(r["boxes"], p["boxes"]), "predict phai giu nguyen box cua torchvision")
    _check(len(preds) == va_x.shape[0], "predict phai tra B phan tu")
    for p, iid in zip(preds, ids):
        _check(set(p) == {"boxes", "labels", "scores", "image_id"}, f"khoa prediction sai: {set(p)}")
        n = p["boxes"].shape[0]
        _check(p["boxes"].shape == (n, 4) and p["labels"].shape == (n,) and p["scores"].shape == (n,), "shape sai")
        _check(p["labels"].dtype == torch.int64, "labels phai int64")
        if n:
            _check(int(p["labels"].min()) >= 0 and int(p["labels"].max()) < NUM_CLASSES, "label ngoai {0,1}")
            _check(float(p["scores"].min()) >= 0 and float(p["scores"].max()) <= 1, "score ngoai [0,1]")
            _check(bool(torch.isfinite(p["boxes"]).all() and torch.isfinite(p["scores"]).all()), "box/score chua NaN/inf")
            _check(bool((p["boxes"][:, 2] >= p["boxes"][:, 0]).all() and (p["boxes"][:, 3] >= p["boxes"][:, 1]).all()),
                   "box khong phai xyxy (can x2>=x1 va y2>=y1)")
        _check(int(p["image_id"]) == int(iid), "image_id khong khop")
    _check(not model.training, "predict phai tra lai mode ban dau (eval)")

    # 3b) kieu goi cua metrics.measure_latency: predict([img]) khong co image_ids
    lat = model.predict([va_x[0]])
    _check(len(lat) == 1 and int(lat[0]["image_id"]) == -1, "predict([img]) khong kem image_ids bi loi")

    lab = torch.cat([t["labels"].cpu() for t in tr_t + va_t])
    dist = {c: int((lab == c).sum()) for c in range(NUM_CLASSES)}
    info = {"device": str(dev), "image_size": size, "labels_in_batches": dist,
            "n_preds_first_image": int(preds[0]["boxes"].shape[0]), **model.meta}
    print("SMOKE TEST PASS")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="N07 Faster R-CNN smoke test")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--pretrained", choices=PRETRAINED_CHOICES, default=None)
    ap.add_argument("--real-data", action="store_true")
    ap.add_argument("--common-config", default="configs/common/default.yaml")
    ap.add_argument("--fold", type=int, default=1)
    a = ap.parse_args()
    ov = {"pretrained": a.pretrained} if a.pretrained else {}
    smoke_test(a.config, a.device, a.batch_size, a.real_data, a.common_config, a.fold, **ov)