"""N06 - Unit tests cho src/data/{dataset,transforms,collate}.py.

Chạy từ thư mục gốc của repo:
    pytest tests/test_dataset.py -v

Phần lớn test dùng dữ liệu GIẢ dựng trong thư mục tạm (không cần dữ liệu thật).
Nhóm test cuối ("real data") chỉ chạy khi có data/processed/annotations_coco.json,
manifest và mapping thật; nếu thiếu thì tự skip.

Tiêu chí nghiệm thu N06 được phủ bởi:
    - Output ảnh/target đúng contract         -> test_item_follows_contract, test_empty_annotation_image
    - bbox đúng vị trí, class_id đúng         -> test_bbox_xywh_to_xyxy, test_class_ids_and_label_offset
    - Mọi model đọc cùng image IDs            -> test_same_image_ids_across_instances,
                                                 test_real_*_same_ids_for_all_models
    - Không rò rỉ dữ liệu giữa train/val/test -> test_folds_partition_development_set (chống leakage do N05 đảm bảo)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

# Hỗ trợ cả hai cách chạy:
# 1) Trong repository: pytest tests/test_dataset.py -v
# 2) Khi 4 file được upload riêng cùng một thư mục: pytest test_dataset.py -v
_REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = _REPO_ROOT if (_REPO_ROOT / "src" / "data").is_dir() else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.data.collate import collate_fn  
    from src.data.dataset import CLASS_NAMES, DrowningDetectionDataset  
    from src.data.transforms import (  
        Compose,
        Normalize,
        RandomHorizontalFlip,
        Resize,
        ToTensor,
        build_transforms,
        filter_boxes,
    )
except ModuleNotFoundError:
    from collate import collate_fn  
    from dataset import CLASS_NAMES, DrowningDetectionDataset 
    from transforms import (  
        Compose,
        Normalize,
        RandomHorizontalFlip,
        Resize,
        ToTensor,
        build_transforms,
        filter_boxes,
    )

IMG_W, IMG_H = 100, 80
DEV_VIDEOS = {1: ["v1", "v2"], 2: ["v3", "v4"], 3: ["v5", "v6"]}
TEST_VIDEOS = ["t1", "t2"]
IMAGES_PER_VIDEO = 2


# --------------------------------------------------------------------------
# Fixture dữ liệu giả
# --------------------------------------------------------------------------
@pytest.fixture()
def fake_data(tmp_path):
    """Dựng COCO + ảnh + manifest + mapping giả: 8 video x 2 ảnh = 16 ảnh."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    manifest_rows, mapping_rows, images, annotations = [], [], [], []
    image_id, ann_id = 0, 0

    video_list = [(v, "development", fold) for fold, vs in DEV_VIDEOS.items() for v in vs]
    video_list += [(v, "test", "NA") for v in TEST_VIDEOS]

    for video_id, split, fold in video_list:
        manifest_rows.append(
            dict(
                video_id=video_id, split=split, fold=fold, source_video=f"{video_id}_mp4",
                mapping_verified="True", manifest_version="manifest_v1",
            )
        )
        for k in range(IMAGES_PER_VIDEO):
            image_id += 1
            file_name = f"{video_id}_mp4-{k}_jpg.rf.hash{image_id}.jpg"
            Image.new("RGB", (IMG_W, IMG_H), (image_id * 10 % 256, 60, 120)).save(img_dir / file_name)
            images.append(dict(id=image_id, file_name=file_name, width=IMG_W, height=IMG_H))
            mapping_rows.append(
                dict(
                    image_id=f"IMG_{image_id:04d}", file_name=file_name, video_id=video_id,
                    source_video=f"{video_id}_mp4", source_reference="test", verification_status="verified",
                )
            )
            # Ảnh số 1 không có annotation; ảnh còn lại có 1 box, mỗi ảnh thứ 3 có thêm 1 box lớp 1.
            if image_id == 1:
                continue
            ann_id += 1
            annotations.append(
                dict(id=ann_id, image_id=image_id, category_id=image_id % 2,
                     bbox=[10, 20, 40, 30], area=1200, iscrowd=0)
            )
            if image_id % 3 == 0:
                ann_id += 1
                annotations.append(
                    dict(id=ann_id, image_id=image_id, category_id=1,
                         bbox=[60, 40, 20, 20], area=400, iscrowd=0)
                )

    coco = dict(
        images=images,
        annotations=annotations,
        categories=[{"id": 0, "name": "Drowning"}, {"id": 1, "name": "Swimming"}],
    )
    coco_path = tmp_path / "annotations_coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    manifest_path = tmp_path / "video_group_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    mapping_path = tmp_path / "video_mapping.csv"
    pd.DataFrame(mapping_rows).to_csv(mapping_path, index=False)

    return dict(
        coco_json=coco_path, image_root=img_dir, manifest_csv=manifest_path,
        mapping_csv=mapping_path, coco=coco, manifest_rows=manifest_rows, n_images=image_id,
    )


def make_ds(fake, split="train", fold=1, **kwargs):
    return DrowningDetectionDataset(
        coco_json=fake["coco_json"], image_root=fake["image_root"],
        manifest_csv=fake["manifest_csv"], mapping_csv=fake["mapping_csv"],
        split=split, fold=None if split == "test" else fold, **kwargs,
    )


# --------------------------------------------------------------------------
# Contract & bbox
# --------------------------------------------------------------------------
def test_item_follows_contract(fake_data):
    ds = make_ds(fake_data, "train", fold=1, transforms=build_transforms({}, train=False, image_size=64))
    image, target = ds[0]

    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32 and image.shape == (3, 64, 64)
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0

    assert set(target) >= {"boxes", "labels", "image_id", "area", "iscrowd"}
    n = target["boxes"].shape[0]
    assert target["boxes"].dtype == torch.float32 and target["boxes"].shape == (n, 4)
    assert target["labels"].dtype == torch.int64 and target["labels"].shape == (n,)
    assert target["image_id"].dtype == torch.int64 and target["image_id"].shape == (1,)
    assert target["area"].shape == (n,) and target["iscrowd"].shape == (n,)


def test_dataset_contract_documentation(fake_data):
    """Đảm bảo quy ước dataset được ghi rõ để thành viên cùng triển khai."""
    try:
        import src.data.dataset as dataset_module
    except ModuleNotFoundError:
        import dataset as dataset_module

    required_target_fields = {"boxes", "labels", "image_id"}

    # 1) Quy ước phải được ghi trong docstring đầu dataset.py (các thành viên đọc ở đó).
    doc = dataset_module.__doc__ or ""
    for term in required_target_fields | {"xyxy", "Drowning", "Swimming", "label_offset"}:
        assert term in doc, f"docstring dataset.py chưa ghi rõ {term!r}"

    # 2) Quy ước ghi trong tài liệu phải khớp với target thật.
    _, target = make_ds(fake_data, "val", fold=1)[0]
    assert required_target_fields <= set(target)


def test_bbox_xywh_to_xyxy(fake_data):
    assert DrowningDetectionDataset._coco_to_xyxy([10, 20, 40, 30]) == [10, 20, 50, 50]

    ds = make_ds(fake_data, "val", fold=1)  # fold 1 val: v1, v2 -> image id 2 có box [10,20,40,30]
    idx = ds.ids.index(2)
    _, target = ds[idx]
    assert target["boxes"].tolist() == [[10.0, 20.0, 50.0, 50.0]]


def test_class_ids_and_label_offset(fake_data):
    raw = make_ds(fake_data, "val", fold=1)
    shifted = make_ds(fake_data, "val", fold=1, label_offset=1)
    for i in range(len(raw)):
        _, t0 = raw[i]
        _, t1 = shifted[i]
        assert set(t0["labels"].tolist()) <= set(CLASS_NAMES)          # {0, 1} đúng audit
        assert (t1["labels"] == t0["labels"] + 1).all()                # offset chỉ cộng 1
    # ảnh id 2 -> category_id = 2 % 2 = 0 (Drowning)
    _, t = raw[raw.ids.index(2)]
    assert t["labels"].tolist() == [0]


def test_empty_annotation_image(fake_data):
    ds = make_ds(fake_data, "val", fold=1)  # fold 1 val có ảnh id 1 (không annotation)
    _, target = ds[ds.ids.index(1)]
    assert target["boxes"].shape == (0, 4)
    assert target["labels"].shape == (0,) and target["labels"].dtype == torch.int64


def test_category_mismatch_raises(fake_data):
    coco = fake_data["coco"]
    coco["categories"] = [{"id": 0, "name": "Swimming"}, {"id": 1, "name": "Drowning"}]
    fake_data["coco_json"].write_text(json.dumps(coco), encoding="utf-8")
    with pytest.raises(ValueError):
        make_ds(fake_data, "train", fold=1)


# --------------------------------------------------------------------------
# Chia dữ liệu theo manifest
# --------------------------------------------------------------------------
def test_folds_partition_development_set(fake_data):
    test_ids = set(make_ds(fake_data, "test").ids)
    dev_total = len(DEV_VIDEOS) * 2 * IMAGES_PER_VIDEO
    assert len(test_ids) == len(TEST_VIDEOS) * IMAGES_PER_VIDEO

    for fold in (1, 2, 3):
        train = set(make_ds(fake_data, "train", fold=fold).ids)
        val = set(make_ds(fake_data, "val", fold=fold).ids)
        assert not (train & val), f"fold {fold}: train và val giao nhau"
        assert not (train & test_ids) and not (val & test_ids), f"fold {fold}: lẫn ảnh Test"
        assert len(train | val) == dev_total


def test_val_images_come_from_fold_videos_only(fake_data):
    ds = make_ds(fake_data, "val", fold=2)
    mapping = pd.read_csv(fake_data["mapping_csv"])
    names = {fake_data["coco"]["images"][i - 1]["file_name"] for i in ds.ids}
    videos = set(mapping.loc[mapping.file_name.isin(names), "video_id"])
    assert videos == set(DEV_VIDEOS[2])


def test_split_and_fold_argument_validation(fake_data):
    with pytest.raises(ValueError):
        make_ds(fake_data, "train", fold=None)           # train/val bắt buộc có fold
    with pytest.raises(ValueError):
        DrowningDetectionDataset(                        # test không được có fold
            coco_json=fake_data["coco_json"], image_root=fake_data["image_root"],
            manifest_csv=fake_data["manifest_csv"], mapping_csv=fake_data["mapping_csv"],
            split="test", fold=1,
        )
    with pytest.raises(ValueError):
        make_ds(fake_data, "train", fold=0)              # fold hợp lệ là 1, 2, 3
    with pytest.raises(ValueError):
        make_ds(fake_data, "valid", fold=1)              # tên split sai
    with pytest.raises(ValueError):
        make_ds(fake_data, "train", fold=1, label_offset=2)


def test_same_image_ids_across_instances(fake_data):
    """4 model dựng Dataset riêng (offset khác nhau) vẫn phải thấy cùng image IDs, cùng thứ tự."""
    ids = [
        make_ds(fake_data, "train", fold=1, label_offset=off).get_image_ids()
        for off in (0, 1, 0, 1)
    ]
    assert all(x == ids[0] for x in ids)
    assert ids[0] == sorted(ids[0])


def test_unverified_video_excluded(fake_data):
    df = pd.read_csv(fake_data["manifest_csv"], dtype=str, keep_default_na=False)
    df.loc[df.video_id == "v1", "mapping_verified"] = "False"
    df.to_csv(fake_data["manifest_csv"], index=False)

    ids_in_any_split = set(make_ds(fake_data, "test").ids)
    for fold in (1, 2, 3):
        ids_in_any_split |= set(make_ds(fake_data, "train", fold=fold).ids)
        ids_in_any_split |= set(make_ds(fake_data, "val", fold=fold).ids)
    v1_images = {1, 2}  # video v1 có image id 1 và 2
    assert not (v1_images & ids_in_any_split)


def test_unresolved_images_are_excluded(fake_data):
    mp = pd.read_csv(fake_data["mapping_csv"], dtype=str, keep_default_na=False)
    mp.loc[mp.video_id == "v3", "video_id"] = ""      # N02 đánh dấu unresolved = video_id rỗng
    mp.to_csv(fake_data["mapping_csv"], index=False)
    with pytest.warns(UserWarning):
        ids = set(make_ds(fake_data, "val", fold=1).ids) | set(make_ds(fake_data, "train", fold=1).ids)
    assert not ({5, 6} & ids)                          # video v3 có image id 5 và 6


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------
def _sample_target(box=(10.0, 20.0, 50.0, 60.0), label=0):
    return {
        "boxes": torch.tensor([box], dtype=torch.float32),
        "labels": torch.tensor([label], dtype=torch.int64),
        "image_id": torch.tensor([7], dtype=torch.int64),
        "area": torch.tensor([(box[2] - box[0]) * (box[3] - box[1])], dtype=torch.float32),
        "iscrowd": torch.zeros(1, dtype=torch.int64),
    }


def test_resize_scales_boxes():
    image = Image.new("RGB", (100, 80))
    out_img, out = Resize(size=(40, 50))(image, _sample_target())   # (H, W) = (40, 50): x*0.5, y*0.5
    assert out_img.size == (50, 40)
    assert out["boxes"].tolist() == [[5.0, 10.0, 25.0, 30.0]]
    assert out["area"].tolist() == [400.0]


def test_horizontal_flip_updates_boxes():
    image = Image.new("RGB", (100, 80))
    _, out = RandomHorizontalFlip(p=1.0)(image, _sample_target())   # x1' = 100-50, x2' = 100-10
    assert out["boxes"].tolist() == [[50.0, 20.0, 90.0, 60.0]]
    _, same = RandomHorizontalFlip(p=0.0)(image, _sample_target())
    assert same["boxes"].tolist() == [[10.0, 20.0, 50.0, 60.0]]


def test_horizontal_flip_twice_is_identity():
    image = Image.new("RGB", (100, 80))
    flip = RandomHorizontalFlip(p=1.0)
    _, once = flip(image, _sample_target())
    _, twice = flip(image, once)
    assert twice["boxes"].tolist() == [[10.0, 20.0, 50.0, 60.0]]


def test_filter_boxes_clips_and_syncs_fields():
    target = {
        "boxes": torch.tensor([[-5.0, 10.0, 30.0, 40.0], [10.0, 10.0, 10.4, 40.0], [20.0, 20.0, 200.0, 70.0]]),
        "labels": torch.tensor([0, 1, 1], dtype=torch.int64),
        "image_id": torch.tensor([1]),
        "area": torch.tensor([1.0, 1.0, 1.0]),
        "iscrowd": torch.zeros(3, dtype=torch.int64),
    }
    out = filter_boxes(target, width=100, height=80, min_size=1.0)
    assert out["boxes"].tolist() == [[0.0, 10.0, 30.0, 40.0], [20.0, 20.0, 100.0, 70.0]]  # box hẹp 0.4px bị loại
    assert out["labels"].tolist() == [0, 1]
    assert out["area"].tolist() == [900.0, 4000.0]
    assert out["iscrowd"].shape == (2,)


def test_val_pipeline_is_deterministic_and_has_no_augmentation():
    image = Image.new("RGB", (100, 80), (200, 100, 50))
    tf = build_transforms({}, train=False, image_size=64)
    names = [type(t).__name__ for t in tf.transforms]
    assert names == ["Resize", "ToTensor"]
    a, ta = tf(image, _sample_target())
    b, tb = tf(image, _sample_target())
    assert torch.equal(a, b) and torch.equal(ta["boxes"], tb["boxes"])


def test_augment_flag_controls_train_pipeline():
    with_aug = [type(t).__name__ for t in build_transforms({}, train=True, augment=True, image_size=64).transforms]
    no_aug = [type(t).__name__ for t in build_transforms({}, train=True, augment=False, image_size=64).transforms]
    assert "RandomHorizontalFlip" in with_aug and "ColorJitter" in with_aug
    assert no_aug == ["Resize", "ToTensor"]                       # RQ2: "No Augmentation"
    val = [type(t).__name__ for t in build_transforms({}, train=False, augment=True, image_size=64).transforms]
    assert val == ["Resize", "ToTensor"]                          # val/test không bao giờ augment


def test_normalize_and_config_override():
    cfg = {"transforms": {"normalize": True, "mean": [0.5] * 3, "std": [0.5] * 3}}
    tf = build_transforms(cfg, train=False, image_size=32)
    image, _ = tf(Image.new("RGB", (100, 80), (255, 255, 255)), _sample_target())
    assert image.shape == (3, 32, 32)
    assert torch.allclose(image, torch.ones_like(image))          # (1 - 0.5) / 0.5 = 1
    assert isinstance(tf, Compose) and any(isinstance(t, Normalize) for t in tf.transforms)


def test_image_size_is_required_and_validated():
    with pytest.raises(TypeError):
        build_transforms({}, train=False)                       # thiếu image_size
    with pytest.raises(TypeError):
        build_transforms({"transforms": {"image_size": 64}}, train=False)  # cfg không thay thế được
    for bad in (None, 0, -3, (64,), (64, 0), "64", 32.5, True):
        with pytest.raises(ValueError):
            build_transforms({}, train=False, image_size=bad)
    for good in (300, (300, 300), [416, 416]):
        assert isinstance(build_transforms({}, train=False, image_size=good), Compose)


def test_geometric_transform_requires_pil_before_totensor():
    tensor_image, target = ToTensor()(Image.new("RGB", (100, 80)), _sample_target())
    with pytest.raises(TypeError):
        Resize(32)(tensor_image, target)


# --------------------------------------------------------------------------
# collate_fn
# --------------------------------------------------------------------------
def test_collate_batches_variable_box_counts(fake_data):
    tf = build_transforms({}, train=False, image_size=64)
    ds = make_ds(fake_data, "train", fold=1, transforms=tf)
    batch = [ds[i] for i in range(4)]
    images, targets = collate_fn(batch)
    assert images.shape == (4, 3, 64, 64)
    assert isinstance(targets, list) and len(targets) == 4
    assert [t["boxes"].shape[0] for t in targets] == [b[1]["boxes"].shape[0] for b in batch]


def test_collate_errors():
    with pytest.raises(ValueError):
        collate_fn([])
    good = (torch.zeros(3, 8, 8), _sample_target())
    with pytest.raises(ValueError):                                # khác kích thước ảnh
        collate_fn([good, (torch.zeros(3, 9, 8), _sample_target())])
    bad_target = {"boxes": torch.zeros(0, 4)}
    with pytest.raises(ValueError):                                # thiếu labels/image_id
        collate_fn([(torch.zeros(3, 8, 8), bad_target)])


def test_dataloader_integration(fake_data):
    tf = build_transforms({}, train=True, augment=True, image_size=64)
    ds = make_ds(fake_data, "train", fold=1, transforms=tf)
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=collate_fn)
    seen = []
    for images, targets in loader:
        assert images.shape[1:] == (3, 64, 64) and len(targets) == images.shape[0]
        for t in targets:
            assert (t["boxes"][:, 2] > t["boxes"][:, 0]).all() and (t["boxes"][:, 3] > t["boxes"][:, 1]).all()
            assert (t["boxes"] >= 0).all() and (t["boxes"] <= 64).all()
        seen += [int(t["image_id"]) for t in targets]
    assert seen == ds.get_image_ids()


# --------------------------------------------------------------------------
# Dữ liệu thật (tự skip nếu thiếu file)
# --------------------------------------------------------------------------
REAL = {
    "coco": ROOT / "data/processed/annotations_coco.json",
    "manifest": ROOT / "data/splits/video_group_manifest.csv",
    "mapping": ROOT / "data/metadata/video_mapping.csv",
}
needs_real = pytest.mark.skipif(
    not all(p.exists() for p in REAL.values()), reason="chưa có dữ liệu thật (COCO/manifest/mapping)"
)


def real_ds(split, fold=None, **kw):
    return DrowningDetectionDataset(
        coco_json=REAL["coco"], manifest_csv=REAL["manifest"], mapping_csv=REAL["mapping"],
        split=split, fold=fold, **kw,
    )


@needs_real
def test_real_folds_are_disjoint_from_each_other_and_from_test():
    test_ids = set(real_ds("test").ids)
    assert test_ids
    for fold in (1, 2, 3):
        train, val = set(real_ds("train", fold).ids), set(real_ds("val", fold).ids)
        assert train and val
        assert not (train & val) and not (train & test_ids) and not (val & test_ids)


@needs_real
def test_real_val_sets_of_three_folds_are_disjoint_and_cover_dev():
    vals = [set(real_ds("val", f).ids) for f in (1, 2, 3)]
    assert not (vals[0] & vals[1]) and not (vals[0] & vals[2]) and not (vals[1] & vals[2])
    for fold in (1, 2, 3):
        train = set(real_ds("train", fold).ids)
        assert train | vals[fold - 1] == vals[0] | vals[1] | vals[2]


@needs_real
def test_real_same_ids_for_all_models():
    ref = real_ds("val", 1).get_image_ids()
    for offset in (0, 1, 0, 1):  # SSD, Faster R-CNN, YOLOv3, DETR dựng riêng
        assert real_ds("val", 1, label_offset=offset).get_image_ids() == ref


@needs_real
def test_real_samples_are_valid():
    ds = real_ds("val", 1, transforms=build_transforms({}, train=False, image_size=640))
    for i in range(min(20, len(ds))):
        image, target = ds[i]
        assert image.shape == (3, 640, 640)
        boxes = target["boxes"]
        if boxes.numel():
            assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()
            assert (boxes >= 0).all() and (boxes <= 640).all()
            assert set(target["labels"].tolist()) <= set(CLASS_NAMES)