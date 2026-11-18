"""N05 - Chia Development/Test và 3-Fold theo video_id (group-aware).

Đúng 3 hàm theo phân công:
    create_video_holdout()    chọn video cho Test (15% số ảnh), phần còn lại là Development
    create_group_folds()      chia Development thành K=3 fold theo video, ghi manifest/config,
                              dựng thư mục data/splits/...
    assert_no_video_leakage() kiểm tra tự động không rò rỉ video

Quy ước manifest:
    video_id; split; fold; source_video; mapping_verified; manifest_version
    - split : "test" hoặc "development" (giá trị "train" được chấp nhận nhưng không dùng ở mức video,
              vì train/valid của từng fold được suy ra từ cột fold).
    - fold  : với video Development, fold = lượt mà video đó nằm ở VALIDATION (1/2/3);
              ở fold k, train = các video Development có fold != k.
              Video Test có fold = "NA".

Chỉ dùng ảnh có verification_status == "verified" VÀ có trong annotations_coco.json.
Ảnh unresolved không bao giờ được đưa vào split.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_COLUMNS = [
    "video_id",
    "split",
    "fold",
    "source_video",
    "mapping_verified",
    "manifest_version",
]
MANIFEST_VERSION = "manifest_v1"
VALID_SPLITS = {"train", "development", "test"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def create_video_holdout(
    mapping_path: str | Path = "data/metadata/video_mapping.csv",
    coco_path: str | Path = "data/processed/annotations_coco.json",
    test_ratio: float = 0.15,
    seed: int = 42,
    n_trials: int = 5000,
) -> pd.DataFrame:
    """Chọn các video vào Test sao cho Test ~ test_ratio tổng số ảnh (không chia từng frame).

    Cách làm: thử n_trials hoán vị video (seed cố định, tái lập được), mỗi lượt thêm video vào Test
    đến khi đạt ~test_ratio số ảnh; chọn lượt có tỷ lệ ảnh gần test_ratio nhất và tỷ lệ
    Drowning/(Drowning+Swimming) gần với toàn bộ dữ liệu nhất.

    Returns:
        DataFrame 1 dòng / video: video_id, source_video, n_images, n_boxes, n_drowning,
        n_swimming, split ("test" | "development"). df.attrs ghi lại seed, tỷ lệ thực tế, số ảnh bị loại.
    """
    mapping = pd.read_csv(mapping_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    is_verified = (mapping["verification_status"] == "verified") & (mapping["video_id"].str.strip() != "")
    n_unresolved = int((~is_verified).sum())
    mapping = mapping[is_verified].drop_duplicates("file_name")

    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)
    images = pd.DataFrame(coco["images"])[["id", "file_name"]]
    ann = pd.DataFrame(coco["annotations"])
    counts = (
        ann.groupby(["image_id", "category_id"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    )
    counts.columns = ["n_drowning", "n_swimming"]
    images = images.merge(counts, left_on="id", right_index=True, how="left").fillna({"n_drowning": 0, "n_swimming": 0})
    images = images.merge(mapping[["file_name", "video_id", "source_video"]], on="file_name", how="inner")
    if images.empty:
        raise ValueError("Không có ảnh nào vừa nằm trong COCO vừa có mapping verified.")

    videos = (
        images.groupby("video_id")
        .agg(
            source_video=("source_video", "first"),
            n_images=("file_name", "size"),
            n_drowning=("n_drowning", "sum"),
            n_swimming=("n_swimming", "sum"),
        )
        .reset_index()
        .sort_values("video_id")
        .reset_index(drop=True)
    )
    videos["n_boxes"] = videos["n_drowning"] + videos["n_swimming"]

    n_img = videos["n_images"].to_numpy(dtype=float)
    n_dr = videos["n_drowning"].to_numpy(dtype=float)
    n_bx = videos["n_boxes"].to_numpy(dtype=float)
    total_img = n_img.sum()
    target = test_ratio * total_img
    global_dr_share = n_dr.sum() / max(n_bx.sum(), 1.0)

    rng = np.random.RandomState(seed)
    best_score, best_idx = None, None
    for _ in range(n_trials):
        chosen, count = [], 0.0
        for i in rng.permutation(len(videos)):
            if count + n_img[i] <= target * 1.03:
                chosen.append(i)
                count += n_img[i]
            if count >= target * 0.97:
                break
        if not chosen:
            continue
        img_err = abs(count / total_img - test_ratio) / test_ratio
        dr_share = n_dr[chosen].sum() / max(n_bx[chosen].sum(), 1.0)
        score = img_err + abs(dr_share - global_dr_share)
        if best_score is None or score < best_score:
            best_score, best_idx = score, chosen
    if best_idx is None:
        raise RuntimeError("Không chọn được tập video Test; kiểm tra test_ratio/dữ liệu.")

    videos["split"] = "development"
    videos.loc[best_idx, "split"] = "test"
    videos = videos[
        ["video_id", "source_video", "n_images", "n_boxes", "n_drowning", "n_swimming", "split"]
    ].astype({"n_images": int, "n_boxes": int, "n_drowning": int, "n_swimming": int})

    test_imgs = int(videos.loc[videos["split"] == "test", "n_images"].sum())
    videos.attrs.update(
        seed=seed,
        test_ratio_target=test_ratio,
        test_ratio_actual=round(test_imgs / total_img, 4),
        n_images_total=int(total_img),
        n_unresolved_excluded=n_unresolved,
        n_coco_images_without_mapping=int(len(coco["images"]) - len(images)),
    )
    return videos


def create_group_folds(
    video_table: pd.DataFrame,
    mapping_path: str | Path = "data/metadata/video_mapping.csv",
    coco_path: str | Path = "data/processed/annotations_coco.json",
    splits_dir: str | Path = "data/splits",
    raw_image_dirs: tuple[str, ...] = ("data/raw/images", "data/raw/test"),
    raw_label_dirs: tuple[str, ...] = ("data/raw/labels", "data/raw/test/labels"),
    n_folds: int = 3,
    seed: int = 42,
    n_trials: int = 5000,
    materialize: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Chia các video Development thành n_folds fold (group-aware), ghi manifest + config, dựng thư mục.

    Mỗi video Development nằm ở validation của đúng 1 fold (cột fold) và ở train của các fold còn lại.
    Cân bằng giữa các fold theo số ảnh và số bbox Drowning (thử n_trials lượt phân bổ tham lam, seed cố định).

    Ghi ra:
        data/splits/video_group_manifest.csv
        data/splits/split_config.yaml        (JSON hợp lệ YAML: seed, tham số, thống kê, sha256 manifest)
        data/splits/test/{images,labels}/
        data/splits/folds/fold_k/{train,valid}/{images,labels}/

    Returns:
        manifest DataFrame theo MANIFEST_COLUMNS.
    """
    splits_dir = Path(splits_dir)
    if not {"video_id", "split", "n_images", "n_drowning", "source_video"} <= set(video_table.columns):
        raise ValueError("video_table phải là kết quả của create_video_holdout().")
    if materialize and (splits_dir / "test").exists() and any((splits_dir / "test").iterdir()) and not overwrite:
        raise FileExistsError(
            f"{splits_dir / 'test'} đã có dữ liệu. Test đã được khóa; chỉ dùng overwrite=True khi chắc chắn "
            "chưa tuning/huấn luyện bằng split cũ."
        )

    dev = video_table[video_table["split"] == "development"].reset_index(drop=True)
    test = video_table[video_table["split"] == "test"].reset_index(drop=True)
    if len(dev) < n_folds:
        raise ValueError(f"Chỉ có {len(dev)} video Development, không đủ chia {n_folds} fold.")

    n_img = dev["n_images"].to_numpy(dtype=float)
    n_dr = dev["n_drowning"].to_numpy(dtype=float)
    img_total, dr_total = n_img.sum(), max(n_dr.sum(), 1.0)
    rng = np.random.RandomState(seed)

    best_score, best_assign = None, None
    for _ in range(n_trials):
        order = np.argsort(-(n_img * (1.0 + 0.3 * rng.rand(len(dev)))), kind="stable")
        load_img, load_dr = np.zeros(n_folds), np.zeros(n_folds)
        assign = np.zeros(len(dev), dtype=int)
        for i in order:
            cost = load_img / img_total + load_dr / dr_total
            k = int(np.argmin(cost + 1e-9 * rng.rand(n_folds)))
            assign[i] = k
            load_img[k] += n_img[i]
            load_dr[k] += n_dr[i]
        score = np.ptp(load_img) / img_total + np.ptp(load_dr) / dr_total
        if best_score is None or score < best_score:
            best_score, best_assign = score, assign.copy()
    dev["fold"] = (best_assign + 1).astype(str)
    test["fold"] = "NA"

    manifest = pd.concat([test, dev], ignore_index=True)
    manifest["mapping_verified"] = True
    manifest["manifest_version"] = MANIFEST_VERSION
    manifest = manifest[MANIFEST_COLUMNS].sort_values(["split", "fold", "video_id"]).reset_index(drop=True)

    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = splits_dir / "video_group_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8")

    stats = {}
    for k in range(1, n_folds + 1):
        v = dev[dev["fold"] == str(k)]
        stats[f"fold_{k}_valid"] = {
            "videos": int(len(v)),
            "images": int(v["n_images"].sum()),
            "drowning_boxes": int(v["n_drowning"].sum()),
            "swimming_boxes": int(v["n_swimming"].sum()),
        }
    stats["test"] = {
        "videos": int(len(test)),
        "images": int(test["n_images"].sum()),
        "drowning_boxes": int(test["n_drowning"].sum()),
        "swimming_boxes": int(test["n_swimming"].sum()),
    }
    config = {
        "manifest_version": MANIFEST_VERSION,
        "seed": seed,
        "n_folds": n_folds,
        "n_trials": n_trials,
        "test_ratio_target": video_table.attrs.get("test_ratio_target"),
        "test_ratio_actual": video_table.attrs.get("test_ratio_actual"),
        "n_images_used": video_table.attrs.get("n_images_total"),
        "n_unresolved_excluded": video_table.attrs.get("n_unresolved_excluded"),
        "group_key": "video_id (verified only)",
        "fold_semantics": "fold = validation fold of a development video; train = other development videos",
        "test_locked": True,
        "test_policy": "Test chỉ dùng cho đánh giá cuối; không tuning/chọn mô hình/chọn threshold trên Test.",
        "inputs": {"mapping": str(mapping_path), "coco": str(coco_path)},
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "stats": stats,
    }
    # JSON là tập con hợp lệ của YAML -> không cần thư viện yaml.
    (splits_dir / "split_config.yaml").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not materialize:
        return manifest

    mapping = pd.read_csv(mapping_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    mapping = mapping[mapping["verification_status"] == "verified"].drop_duplicates("file_name")
    with open(coco_path, encoding="utf-8") as f:
        coco_names = {im["file_name"] for im in json.load(f)["images"]}
    mapping = mapping[mapping["file_name"].isin(coco_names)]
    video_of = dict(zip(mapping["file_name"], mapping["video_id"]))
    fold_of = dict(zip(manifest["video_id"], manifest["fold"]))
    split_of = dict(zip(manifest["video_id"], manifest["split"]))

    image_src: dict[str, Path] = {}
    for d in raw_image_dirs:
        if Path(d).exists():
            for p in Path(d).rglob("*"):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    image_src.setdefault(p.name, p)
    label_src: dict[str, Path] = {}
    for d in raw_label_dirs:
        if Path(d).exists():
            for p in Path(d).rglob("*.txt"):
                label_src.setdefault(p.stem, p)

    if overwrite:
        for sub in (splits_dir / "test", splits_dir / "folds"):
            if sub.exists():
                shutil.rmtree(sub)

    def_targets = []
    for file_name, vid in video_of.items():
        if vid not in split_of:
            continue
        if split_of[vid] == "test":
            def_targets.append((file_name, splits_dir / "test"))
        else:
            for k in range(1, n_folds + 1):
                part = "valid" if fold_of[vid] == str(k) else "train"
                def_targets.append((file_name, splits_dir / "folds" / f"fold_{k}" / part))

    for file_name, target in def_targets:
        img_p = image_src.get(file_name)
        lbl_p = label_src.get(Path(file_name).stem)
        if img_p is None or lbl_p is None:
            raise FileNotFoundError(f"Thiếu ảnh hoặc nhãn cho {file_name} (ảnh: {img_p}, nhãn: {lbl_p})")
        (target / "images").mkdir(parents=True, exist_ok=True)
        (target / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_p, target / "images" / file_name)
        shutil.copy2(lbl_p, target / "labels" / lbl_p.name)

    assert_no_video_leakage(manifest, mapping_path=mapping_path, splits_dir=splits_dir, n_folds=n_folds)
    return manifest


def assert_no_video_leakage(
    manifest: str | Path | pd.DataFrame = "data/splits/video_group_manifest.csv",
    mapping_path: str | Path | None = "data/metadata/video_mapping.csv",
    splits_dir: str | Path | None = None,
    n_folds: int = 3,
) -> dict:
    """Kiểm tra không rò rỉ video; raise AssertionError nếu có lỗi, ngược lại trả báo cáo.

    Kiểm tra manifest: đúng schema; video_id duy nhất (1 video <-> 1 split); split hợp lệ;
    Test có fold=NA; Development có fold trong 1..n_folds; mapping_verified đều True.
    Nếu có mapping_path: mọi video trong manifest phải là video verified.
    Nếu có splits_dir: quét thư mục thật, ánh xạ file_name -> video_id rồi xác nhận
        - Test không chung video với Development;
        - ở từng fold, train và valid không chung video;
        - valid của fold k đúng bằng các video có fold == k; train là phần còn lại của Development;
        - mỗi ảnh có đúng 1 nhãn .txt cùng tên.
    """
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False) if not isinstance(manifest, pd.DataFrame) else manifest.copy()
    df = df.astype(str)
    errors: list[str] = []

    if list(df.columns) != MANIFEST_COLUMNS:
        raise AssertionError(f"Sai schema manifest: cần {MANIFEST_COLUMNS}, có {list(df.columns)}")
    dup = df.loc[df["video_id"].duplicated(keep=False), "video_id"].unique().tolist()
    if dup:
        errors.append(f"video_id xuất hiện nhiều hơn 1 dòng (1 video chỉ thuộc 1 split): {dup[:5]}")
    bad_split = df.loc[~df["split"].isin(VALID_SPLITS), "video_id"].tolist()
    if bad_split:
        errors.append(f"split không hợp lệ: {bad_split[:5]}")
    bad_test_fold = df.loc[(df["split"] == "test") & (df["fold"] != "NA"), "video_id"].tolist()
    if bad_test_fold:
        errors.append(f"video Test phải có fold=NA: {bad_test_fold[:5]}")
    valid_folds = {str(k) for k in range(1, n_folds + 1)}
    bad_dev_fold = df.loc[(df["split"] != "test") & (~df["fold"].isin(valid_folds)), "video_id"].tolist()
    if bad_dev_fold:
        errors.append(f"video Development phải có fold thuộc {sorted(valid_folds)}: {bad_dev_fold[:5]}")
    unverified = df.loc[df["mapping_verified"].str.lower() != "true", "video_id"].tolist()
    if unverified:
        errors.append(f"video chưa mapping_verified: {unverified[:5]}")

    test_vids = set(df.loc[df["split"] == "test", "video_id"])
    dev_vids = set(df.loc[df["split"] != "test", "video_id"])
    if test_vids & dev_vids:
        errors.append(f"Video vừa ở Test vừa ở Development: {sorted(test_vids & dev_vids)[:5]}")

    mapping = None
    if mapping_path is not None:
        mapping = pd.read_csv(mapping_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        verified_ids = set(mapping.loc[mapping["verification_status"] == "verified", "video_id"])
        not_verified = sorted(set(df["video_id"]) - verified_ids)
        if not_verified:
            errors.append(f"Manifest chứa video không có trong mapping verified: {not_verified[:5]}")

    report: dict = {"n_videos": int(len(df)), "n_test_videos": len(test_vids), "n_dev_videos": len(dev_vids)}

    if splits_dir is not None:
        if mapping is None:
            raise ValueError("Cần mapping_path để quét splits_dir.")
        splits_dir = Path(splits_dir)
        video_of = dict(zip(mapping["file_name"], mapping["video_id"]))

        def scan(part_dir: Path) -> set[str]:
            vids: set[str] = set()
            img_dir, lbl_dir = part_dir / "images", part_dir / "labels"
            for p in (img_dir.glob("*") if img_dir.exists() else []):
                if p.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                vid = video_of.get(p.name)
                if vid is None:
                    errors.append(f"{part_dir}: ảnh {p.name} không có mapping video")
                    continue
                vids.add(vid)
                if not (lbl_dir / f"{p.stem}.txt").exists():
                    errors.append(f"{part_dir}: ảnh {p.name} thiếu nhãn")
            return vids

        test_dir_vids = scan(splits_dir / "test")
        if test_dir_vids - test_vids:
            errors.append("Thư mục test chứa video không thuộc Test trong manifest.")
        if test_dir_vids & dev_vids:
            errors.append("Rò rỉ: video Test xuất hiện trong Development.")
        report["test_dir_videos"] = len(test_dir_vids)

        for k in range(1, n_folds + 1):
            fold_dir = splits_dir / "folds" / f"fold_{k}"
            tr, va = scan(fold_dir / "train"), scan(fold_dir / "valid")
            if tr & va:
                errors.append(f"fold_{k}: rò rỉ train/valid, video chung: {sorted(tr & va)[:5]}")
            if (tr | va) & test_vids:
                errors.append(f"fold_{k}: có video Test lọt vào train/valid")
            expected_valid = set(df.loc[df["fold"] == str(k), "video_id"])
            if va != expected_valid:
                errors.append(f"fold_{k}: valid không khớp manifest")
            if tr != dev_vids - expected_valid:
                errors.append(f"fold_{k}: train không khớp manifest")
            report[f"fold_{k}"] = {"train_videos": len(tr), "valid_videos": len(va)}

    if errors:
        raise AssertionError("Rò rỉ/không hợp lệ:\n- " + "\n- ".join(errors))
    report["ok"] = True
    return report