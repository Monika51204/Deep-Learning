"""Summary statistics for N04 EDA.

This module intentionally contains exactly four public functions. Plotting is
implemented separately in visualization/eda_plots.py.

COCO bbox format: [x, y, width, height] in absolute pixels (xywh).
"""
from collections import Counter, defaultdict
from pathlib import Path
import math

import pandas as pd


def summarize_images(coco_data, image_dir=None, inventory_df=None):
    """Summarize image counts, image-level bbox counts and readability.

    Parameters
    ----------
    coco_data : dict
        COCO dictionary containing images and annotations.
    image_dir : str or Path, optional
        Directory containing the image files. If omitted, readability is
        reported as unknown rather than assumed to be valid.
    inventory_df : pandas.DataFrame, optional
        N01 raw_inventory.csv, when available. Used for raw annotation/readable
        image counts; it is not silently mixed with the COCO-only population.

    Returns
    -------
    dict with ``summary`` (dict) and ``per_image`` (DataFrame).
    """
    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])
    counts = Counter(int(a["image_id"]) for a in annotations if "image_id" in a)
    rows = []
    root = Path(image_dir) if image_dir is not None else None

    for image in images:
        image_id = int(image["id"])
        file_name = image.get("file_name", "")
        image_path = root / file_name if root is not None else None
        readable = image_path.is_file() if image_path is not None else None
        rows.append({
            "image_id": image_id,
            "file_name": file_name,
            "width": image.get("width"),
            "height": image.get("height"),
            "num_boxes": int(counts.get(image_id, 0)),
            "image_readable": readable,
        })

    per_image = pd.DataFrame(rows)
    if per_image.empty:
        box_distribution = {"0": 0, "1": 0, "2": 0, "3+": 0}
    else:
        n = per_image["num_boxes"]
        box_distribution = {
            "0": int((n == 0).sum()),
            "1": int((n == 1).sum()),
            "2": int((n == 2).sum()),
            "3+": int((n >= 3).sum()),
        }

    readable_count = None
    unreadable_count = None
    if root is not None:
        readable_count = int(per_image["image_readable"].fillna(False).sum())
        unreadable_count = int(len(per_image) - readable_count)

    summary = {
        "coco_image_count": int(len(images)),
        "annotation_count": int(len(annotations)),
        "images_without_bbox": box_distribution["0"],
        "images_with_1_bbox": box_distribution["1"],
        "images_with_2_bbox": box_distribution["2"],
        "images_with_3plus_bbox": box_distribution["3+"],
        "bbox_count_distribution": box_distribution,
        "readable_images": readable_count,
        "unreadable_images": unreadable_count,
        "readability_checked": root is not None,
    }

    if inventory_df is not None and not inventory_df.empty:
        inv = inventory_df.copy()
        summary["raw_inventory_image_count"] = int(len(inv))
        if "image_readable" in inv:
            values = inv["image_readable"].astype(str).str.lower().isin(["true", "1", "yes"])
            summary["raw_inventory_readable_images"] = int(values.sum())
            summary["raw_inventory_unreadable_images"] = int((~values).sum())
        if "label_exists" in inv:
            values = inv["label_exists"].astype(str).str.lower().isin(["true", "1", "yes"])
            summary["raw_images_missing_label"] = int((~values).sum())
        if "num_boxes" in inv:
            values = pd.to_numeric(inv["num_boxes"], errors="coerce").fillna(0)
            summary["raw_images_without_bbox"] = int((values == 0).sum())

    return {"summary": summary, "per_image": per_image}


def summarize_videos(coco_data, mapping_df):
    """Summarize image/frame distribution by mapped source video.

    Mapping is joined by ``file_name``. A source assignment is evidence-verified
    when its status is ``verified``, video_id/source_video exist, and
    source_reference is populated. The ``confirm`` token is the explicit
    confirmation value emitted by the video-mapping workflow.
    """
    images = pd.DataFrame(coco_data.get("images", []))
    required = ["file_name", "video_id", "source_video", "source_reference", "verification_status"]
    mapping = mapping_df.copy() if mapping_df is not None else pd.DataFrame(columns=required)
    for column in required:
        if column not in mapping:
            mapping[column] = ""
    mapping["file_name"] = mapping["file_name"].fillna("").astype(str)
    mapping["verification_status"] = mapping["verification_status"].fillna("").astype(str).str.lower().str.strip()

    duplicate_names = int(mapping["file_name"].duplicated(keep=False).sum()) if not mapping.empty else 0
    mapping_unique = mapping.drop_duplicates("file_name", keep="first")
    joined = images.merge(mapping_unique[required], on="file_name", how="left") if not images.empty else images
    if not joined.empty:
        joined["video_id"] = joined["video_id"].fillna("").astype(str).str.strip()
        joined["source_video"] = joined["source_video"].fillna("").astype(str).str.strip()
        joined["source_reference"] = joined["source_reference"].fillna("").astype(str).str.strip()
        joined["is_status_verified"] = (joined["verification_status"] == "verified") & (joined["video_id"] != "") & (joined["source_video"] != "")
        placeholders = {"", "confirmed", "n/a", "na", "none", "unknown", "-", "todo"}
        joined["has_source_evidence"] = ~joined["source_reference"].str.lower().isin(placeholders)
        joined["is_verified"] = joined["is_status_verified"] & joined["has_source_evidence"]
    else:
        joined["is_status_verified"] = pd.Series(dtype=bool)
        joined["has_source_evidence"] = pd.Series(dtype=bool)
        joined["is_verified"] = pd.Series(dtype=bool)

    # Status-verified groups are used for source-video EDA and split diagnostics.
    declared = joined[joined["is_status_verified"]].copy()
    evidence_verified = joined[joined["is_verified"]].copy()
    if declared.empty:
        per_video = pd.DataFrame(columns=["video_id", "source_video", "image_count", "frame_count"])
    else:
        per_video = (declared.groupby(["video_id", "source_video"], dropna=False)
                     .size().rename("image_count").reset_index())
        per_video["frame_count"] = per_video["image_count"]
        per_video = per_video.sort_values("image_count", ascending=False).reset_index(drop=True)

    counts = per_video["image_count"] if not per_video.empty else pd.Series(dtype=float)
    verified_image_count = int(evidence_verified["file_name"].nunique()) if not evidence_verified.empty else 0
    summary = {
        "coco_image_count": int(len(images)),
        "mapping_row_count": int(len(mapping)),
        "declared_mapped_image_count": int(declared["file_name"].nunique()) if not declared.empty else 0,
        "source_evidence_verified_image_count": verified_image_count,
        "unmapped_or_unverified_image_count": int(len(images) - verified_image_count),
        "declared_candidate_video_count": int(declared["video_id"].nunique()) if not declared.empty else 0,
        "source_evidence_verified_video_count": int(evidence_verified["video_id"].nunique()) if not evidence_verified.empty else 0,
        "mapping_rows_missing_source_evidence": int((~joined["has_source_evidence"]).sum()) if not joined.empty else 0,
        "mapping_duplicate_file_name_rows": duplicate_names,
        "images_per_video_min": float(counts.min()) if len(counts) else None,
        "images_per_video_median": float(counts.median()) if len(counts) else None,
        "images_per_video_mean": float(counts.mean()) if len(counts) else None,
        "images_per_video_max": float(counts.max()) if len(counts) else None,
        "video_mapping_complete": bool(len(images) > 0 and verified_image_count == len(images)),
    }
    mapping_audit = joined[[c for c in ["id", "file_name", "video_id", "source_video", "source_reference", "verification_status", "is_status_verified", "has_source_evidence", "is_verified"] if c in joined]].copy()
    mapping_audit = mapping_audit.rename(columns={"id": "coco_image_id"})
    return {"summary": summary, "per_video": per_video, "mapping_audit": mapping_audit}


def summarize_classes(coco_data, mapping_df=None):
    """Summarize bbox counts and image presence for each COCO category.

    An image containing multiple instances of one category is counted once in
    image-level class prevalence, but every instance contributes to bbox count.
    """
    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])
    categories = {int(c["id"]): c.get("name", str(c["id"])) for c in coco_data.get("categories", [])}
    image_ids = [int(i["id"]) for i in images]
    bbox_counts = Counter(int(a["category_id"]) for a in annotations if "category_id" in a)
    image_sets = defaultdict(set)
    image_bbox_counts = defaultdict(Counter)
    for ann in annotations:
        image_id = int(ann["image_id"])
        category_id = int(ann["category_id"])
        image_sets[image_id].add(category_id)
        image_bbox_counts[image_id][category_id] += 1

    class_rows = []
    for category_id, name in categories.items():
        bbox_count = int(bbox_counts.get(category_id, 0))
        image_count = sum(category_id in image_sets[i] for i in image_ids)
        class_rows.append({"category_id": category_id, "class_name": name,
                           "bbox_count": bbox_count, "bbox_percentage": 0.0,
                           "image_count": int(image_count),
                           "image_percentage": (100 * image_count / len(image_ids)) if image_ids else 0.0})
    total_boxes = sum(bbox_counts.values())
    for row in class_rows:
        row["bbox_percentage"] = 100 * row["bbox_count"] / total_boxes if total_boxes else 0.0
    class_table = pd.DataFrame(class_rows)

    image_rows = []
    for image_id in image_ids:
        present = image_sets.get(image_id, set())
        row = {"image_id": image_id, "num_boxes": sum(image_bbox_counts[image_id].values())}
        for category_id, name in categories.items():
            row[f"has_{name}"] = int(category_id in present)
            row[f"{name}_bbox_count"] = int(image_bbox_counts[image_id].get(category_id, 0))
        row["has_both_classes"] = int(len(present.intersection(categories)) > 1)
        row["has_no_class"] = int(len(present) == 0)
        image_rows.append(row)
    image_class_table = pd.DataFrame(image_rows)

    per_video_class = pd.DataFrame()
    if mapping_df is not None and not mapping_df.empty:
        mapping = mapping_df.copy()
        if "verification_status" in mapping:
            mapping = mapping[mapping["verification_status"].astype(str).str.lower().str.strip() == "verified"]
        if "file_name" in mapping:
            image_lookup = {int(i["id"]): i.get("file_name", "") for i in images}
            id_lookup = {v: k for k, v in image_lookup.items()}
            mapping["coco_image_id"] = mapping["file_name"].map(id_lookup)
            mapping = mapping.dropna(subset=["coco_image_id"])
            mapping["coco_image_id"] = mapping["coco_image_id"].astype(int)
            merged = mapping.merge(image_class_table, left_on="coco_image_id", right_on="image_id", how="inner")
            if "video_id" in merged:
                agg = {f"has_{name}": "sum" for name in categories.values()}
                agg.update({f"{name}_bbox_count": "sum" for name in categories.values()})
                agg["coco_image_id"] = "nunique"
                per_video_class = merged.groupby("video_id").agg(agg).reset_index().rename(columns={"coco_image_id": "image_count"})

    total = int(len(annotations))
    positive_counts = [r["bbox_count"] for r in class_rows if r["bbox_count"] > 0]
    imbalance_ratio = (max(positive_counts) / min(positive_counts)) if positive_counts else None
    summary = {
        "image_count": int(len(images)),
        "bbox_count": total,
        "class_imbalance_ratio_max_over_min": float(imbalance_ratio) if imbalance_ratio is not None else None,
        "images_with_both_classes": int(image_class_table["has_both_classes"].sum()) if not image_class_table.empty else 0,
        "images_without_any_class": int(image_class_table["has_no_class"].sum()) if not image_class_table.empty else 0,
    }
    return {"summary": summary, "class_counts": class_table,
            "image_class_counts": image_class_table, "per_video_class": per_video_class}


def summarize_boxes(coco_data, small_area_fraction=0.01, medium_area_fraction=0.10):
    """Calculate bbox geometry, normalized geometry and basic quality checks.

    Object-size convention (predeclared and configurable): small <= 1% of image
    area; medium >1% and <=10%; large >10%. This is an EDA convention, not a
    universal detection benchmark definition.
    """
    image_lookup = {int(i["id"]): i for i in coco_data.get("images", [])}
    category_lookup = {int(c["id"]): c.get("name", str(c["id"])) for c in coco_data.get("categories", [])}
    rows = []
    duplicate_keys = Counter()
    for ann in coco_data.get("annotations", []):
        image_id = int(ann.get("image_id", -1))
        image = image_lookup.get(image_id, {})
        image_w, image_h = float(image.get("width", 0) or 0), float(image.get("height", 0) or 0)
        bbox = ann.get("bbox", [])
        if len(bbox) == 4:
            x, y, width, height = [float(v) for v in bbox]
        else:
            x = y = width = height = float("nan")
        area = width * height
        image_area = image_w * image_h
        aspect_ratio = width / height if height > 0 else float("nan")
        center_x, center_y = x + width / 2, y + height / 2
        x2, y2 = x + width, y + height
        area_fraction = area / image_area if image_area > 0 else float("nan")
        valid = (math.isfinite(x) and math.isfinite(y) and math.isfinite(width) and math.isfinite(height)
                 and width > 0 and height > 0 and area > 0 and image_w > 0 and image_h > 0
                 and x >= 0 and y >= 0 and x2 <= image_w and y2 <= image_h)
        if area_fraction <= small_area_fraction:
            size_group = "small"
        elif area_fraction <= medium_area_fraction:
            size_group = "medium"
        else:
            size_group = "large"
        key = (image_id, int(ann.get("category_id", -1)), tuple(bbox) if len(bbox) == 4 else ())
        duplicate_keys[key] += 1
        rows.append({
            "annotation_id": ann.get("id"), "image_id": image_id,
            "file_name": image.get("file_name", ""),
            "category_id": int(ann.get("category_id", -1)),
            "class_name": category_lookup.get(int(ann.get("category_id", -1)), "unknown"),
            "x": x, "y": y, "width": width, "height": height, "area": area,
            "aspect_ratio": aspect_ratio, "center_x": center_x, "center_y": center_y,
            "width_norm": width / image_w if image_w else float("nan"),
            "height_norm": height / image_h if image_h else float("nan"),
            "center_x_norm": center_x / image_w if image_w else float("nan"),
            "center_y_norm": center_y / image_h if image_h else float("nan"),
            "area_fraction": area_fraction, "size_group": size_group,
            "x2": x2, "y2": y2, "is_valid": bool(valid),
            "negative_coordinate": bool(x < 0 or y < 0),
            "out_of_bounds": bool(x < 0 or y < 0 or x2 > image_w or y2 > image_h),
            "nonpositive_dimensions": bool(width <= 0 or height <= 0),
            "nonpositive_area": bool(area <= 0),
        })
    bbox_table = pd.DataFrame(rows)
    duplicate_annotation_count = int(sum(v - 1 for v in duplicate_keys.values() if v > 1))
    quality = {
        "annotation_count": int(len(bbox_table)),
        "invalid_bbox_count": int((~bbox_table["is_valid"]).sum()) if not bbox_table.empty else 0,
        "negative_coordinate_count": int(bbox_table["negative_coordinate"].sum()) if not bbox_table.empty else 0,
        "out_of_bounds_count": int(bbox_table["out_of_bounds"].sum()) if not bbox_table.empty else 0,
        "nonpositive_dimensions_count": int(bbox_table["nonpositive_dimensions"].sum()) if not bbox_table.empty else 0,
        "nonpositive_area_count": int(bbox_table["nonpositive_area"].sum()) if not bbox_table.empty else 0,
        "duplicate_bbox_count": duplicate_annotation_count,
        "small_area_fraction_threshold": float(small_area_fraction),
        "medium_area_fraction_threshold": float(medium_area_fraction),
    }
    size_counts = (bbox_table.groupby(["class_name", "size_group"]).size().rename("bbox_count").reset_index()
                   if not bbox_table.empty else pd.DataFrame(columns=["class_name", "size_group", "bbox_count"]))
    return {"boxes": bbox_table, "quality": quality, "size_counts": size_counts}
