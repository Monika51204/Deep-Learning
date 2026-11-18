"""N03 - Chuẩn hóa annotation YOLO -> COCO JSON và validate bbox.

Dùng 3 hàm :
    convert_to_coco()   đọc nhãn YOLO (.txt) + raw_inventory.csv + video_mapping.csv,
                        xuất data/processed/annotations_coco.json 
    validate_coco()     kiểm tra cấu trúc + bbox của một COCO dict / file JSON
    validate_bbox()     kiểm tra một bbox đơn lẻ (dùng chung cho 2 hàm trên)

Contract tọa độ:
    - YOLO gốc  : class_id xc yc w h, chuẩn hóa 0-1.
    - COCO      : bbox = [x, y, w, h], PIXEL tuyệt đối, (x, y) là góc TRÊN-TRÁI.
    - Target nội bộ của model: xyxy (model owner tự đổi từ COCO xywh: x2 = x + w, y2 = y + h).

Class ID:
    - Giữ nguyên class_id của YOLO (0=Drowning, 1=Swimming) làm category_id trong COCO (category_id_offset = 0).
    - Thứ tự tên lớp lấy từ tham số class_names (index = class_id). PHẢI khớp data.yaml gốc.
    - Model cần chừa 0 cho background (vd torchvision Faster R-CNN) thì tự +1 ở phía model,
      hoặc gọi lại với category_id_offset=1. Không tự đổi ý nghĩa lớp.

Nguyên tắc:
    - Không sửa/xóa dữ liệu gốc.
    - Ghép ảnh <-> nhãn theo TÊN FILE (stem), không theo thứ tự.
    - Không âm thầm bỏ gì: mọi bbox/ảnh bị loại hoặc bị chỉnh đều ghi vào báo cáo.
    - Dữ liệu đã GỘP train + test thành một pool duy nhất (chống leakage) và chỉ giữ ảnh
      có video_id đã verified. Việc chia train/val/test do N04 làm theo video_id, nên COCO
      này KHÔNG mang split cố định. Ảnh không verified (nếu còn sót) bị loại khỏi COCO và
      ghi vào báo cáo (require_verified=True); đặt False để giữ lại và đánh dấu.

Dependencies: pandas.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

DEFAULT_CLASS_NAMES = ("Drowning", "Swimming")  
_COCO_KEYS = ("images", "categories", "annotations")


def validate_bbox(
    bbox,
    img_width: float,
    img_height: float,
    fmt: str = "xywh",
    tol_px: float = 0.0,
) -> list[str]:
    """Kiểm tra một bbox theo pixel; trả về danh sách lỗi (rỗng = hợp lệ).

    Args:
        bbox: [x, y, w, h] nếu fmt="xywh" (COCO) hoặc [x1, y1, x2, y2] nếu fmt="xyxy".
        img_width, img_height: kích thước ảnh (pixel) mà bbox thuộc về.
        fmt: "xywh" hoặc "xyxy".
        tol_px: sai số cho phép khi vượt biên (pixel), dùng cho lỗi làm tròn của Roboflow.
            Vượt biên <= tol_px vẫn tính hợp lệ; vượt hơn thì báo lỗi.

    Các lỗi phát hiện: bbox không đủ 4 số / không phải số hữu hạn, kích thước ảnh không hợp lệ,
    tọa độ âm, w/h <= 0, vượt khỏi ảnh.
    """
    if fmt not in ("xywh", "xyxy"):
        raise ValueError("fmt phải là 'xywh' hoặc 'xyxy'")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return ["bbox phải gồm Dùng 4 giá trị"]
    try:
        a, b, c, d = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return ["bbox chứa giá trị không phải số"]
    if not all(math.isfinite(v) for v in (a, b, c, d)):
        return ["bbox chứa NaN/inf"]
    try:
        img_w, img_h = float(img_width), float(img_height)
    except (TypeError, ValueError):
        return ["kích thước ảnh không hợp lệ"]
    if not (math.isfinite(img_w) and math.isfinite(img_h)) or img_w <= 0 or img_h <= 0:
        return ["kích thước ảnh không hợp lệ (<= 0)"]

    x1, y1 = a, b
    x2, y2 = (a + c, b + d) if fmt == "xywh" else (c, d)
    w, h = x2 - x1, y2 - y1

    errors: list[str] = []
    if x1 < -tol_px or y1 < -tol_px:
        errors.append(f"tọa độ âm (x={x1:.2f}, y={y1:.2f})")
    if w <= 0 or h <= 0:
        errors.append(f"chiều rộng/cao <= 0 (w={w:.2f}, h={h:.2f})")
    if x2 > img_w + tol_px or y2 > img_h + tol_px:
        errors.append(f"vượt khỏi ảnh {img_w:.0f}x{img_h:.0f} (x2={x2:.2f}, y2={y2:.2f})")
    return errors


def validate_coco(
    coco: dict | str | Path = "data/processed/annotations_coco.json",
    tol_px: float = 0.0,
    expected_class_names: list[str] | tuple[str, ...] | None = None,
    category_id_offset: int = 0,
    raise_on_error: bool = False,
    require_verified: bool = False,
) -> dict:
    """Kiểm tra cấu trúc COCO và từng bbox; trả về {ok, errors, warnings, stats}.

    require_verified=True: mọi ảnh phải có mapping_status == "verified" và video_id,
    nếu không là LỖI (dùng cho pool đã gộp chỉ gồm ảnh verified). Mặc định False thì
    ảnh unresolved chỉ là cảnh báo.

    Lỗi (ok=False): thiếu key images/categories/annotations; id ảnh/lớp/annotation trùng;
    file_name ảnh trùng; ảnh có width/height không hợp lệ; annotation trỏ tới image_id hoặc
    category_id không tồn tại; bbox sai (validate_bbox); area/iscrowd thiếu hoặc lệch;
    (nếu có expected_class_names) tên/ID lớp không khớp class mapping.
    Cảnh báo: ảnh không có annotation; ảnh mapping unresolved (nếu có trường mapping_status).

    Args:
        coco: dict COCO hoặc đường dẫn file JSON.
        tol_px: sai số vượt biên cho phép (pixel) khi kiểm tra bbox.
        expected_class_names: nếu truyền, so với categories (index + offset = id).
        category_id_offset: category_id của lớp đầu tiên (0 hoặc 1).
        raise_on_error: True thì raise ValueError khi có lỗi.
    """
    if not isinstance(coco, dict):
        coco = json.loads(Path(coco).read_text(encoding="utf-8"))

    errors: list[str] = []
    warnings: list[str] = []
    stats: dict = {}

    missing = [k for k in _COCO_KEYS if k not in coco]
    if missing:
        errors.append(f"thiếu key COCO: {missing}")
        report = {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}
        if raise_on_error:
            raise ValueError("COCO không hợp lệ:\n- " + "\n- ".join(errors))
        return report

    images, categories, annotations = coco["images"], coco["categories"], coco["annotations"]

    # --- categories ---
    cat_ids = [c.get("id") for c in categories]
    if len(cat_ids) != len(set(cat_ids)):
        errors.append(f"category id trùng: {[k for k, v in Counter(cat_ids).items() if v > 1]}")
    cat_set = set(cat_ids)
    if expected_class_names is not None:
        expected = {i + category_id_offset: n for i, n in enumerate(expected_class_names)}
        actual = {c.get("id"): c.get("name") for c in categories}
        if actual != expected:
            errors.append(f"categories không khớp class mapping: cần {expected}, đang có {actual}")

    # --- images ---
    img_ids = [im.get("id") for im in images]
    if len(img_ids) != len(set(img_ids)):
        errors.append(f"image id trùng: {[k for k, v in Counter(img_ids).items() if v > 1][:5]}")
    names = [im.get("file_name") for im in images]
    dup_names = [k for k, v in Counter(names).items() if v > 1]
    if dup_names:
        errors.append(f"file_name ảnh trùng ({len(dup_names)}): {dup_names[:5]}")
    img_by_id = {}
    for im in images:
        w, h = im.get("width"), im.get("height")
        if not (isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0):
            errors.append(f"ảnh id={im.get('id')} ({im.get('file_name')}) có width/height không hợp lệ: {w}x{h}")
        img_by_id[im.get("id")] = im

    # --- annotations ---
    ann_ids = [a.get("id") for a in annotations]
    if len(ann_ids) != len(set(ann_ids)):
        errors.append(f"annotation id trùng: {[k for k, v in Counter(ann_ids).items() if v > 1][:5]}")

    per_image = Counter()
    per_class = Counter()
    for ann in annotations:
        aid = ann.get("id")
        im = img_by_id.get(ann.get("image_id"))
        if im is None:
            errors.append(f"annotation {aid}: image_id={ann.get('image_id')} không tồn tại")
            continue
        if ann.get("category_id") not in cat_set:
            errors.append(f"annotation {aid} ({im.get('file_name')}): category_id={ann.get('category_id')} không tồn tại")
        else:
            per_class[ann["category_id"]] += 1
        per_image[ann["image_id"]] += 1

        bbox_errors = validate_bbox(ann.get("bbox"), im.get("width"), im.get("height"), "xywh", tol_px)
        for e in bbox_errors:
            errors.append(f"annotation {aid} ({im.get('file_name')}): {e}")
        if not bbox_errors:
            area = ann.get("area")
            real = float(ann["bbox"][2]) * float(ann["bbox"][3])
            if area is None or abs(float(area) - real) > max(1.0, 0.01 * real):
                errors.append(f"annotation {aid} ({im.get('file_name')}): area={area} lệch w*h={real:.2f}")
        if "iscrowd" not in ann:
            errors.append(f"annotation {aid}: thiếu iscrowd")

    no_ann = [im.get("file_name") for im in images if per_image[im.get("id")] == 0]
    if no_ann:
        warnings.append(f"{len(no_ann)} ảnh không có annotation (ảnh nền/âm tính hoặc thiếu nhãn): {no_ann[:5]}")
    unresolved = [
        im.get("file_name") for im in images
        if im.get("mapping_status") != "verified" or not im.get("video_id")
    ]
    if unresolved:
        msg = f"{len(unresolved)} ảnh chưa verified/thiếu video_id: {unresolved[:5]}"
        if require_verified:
            errors.append(msg)
        else:
            warnings.append(msg + " - không được đưa vào split chống leakage")

    stats.update(
        num_images=len(images),
        num_annotations=len(annotations),
        num_images_without_annotation=len(no_ann),
        num_unresolved_images=len(unresolved),
        annotations_per_category={int(k): v for k, v in sorted(per_class.items())},
    )

    report = {"ok": not errors, "errors": errors, "warnings": warnings, "stats": stats}
    if raise_on_error and errors:
        raise ValueError("COCO không hợp lệ:\n- " + "\n- ".join(errors[:20]))
    return report


def convert_to_coco(
    inventory: str | Path | pd.DataFrame = "data/raw_inventory.csv",
    mapping: str | Path | pd.DataFrame = "data/metadata/video_mapping.csv",
    label_dirs: tuple[str | Path, ...] = ("data/raw/labels",),
    output_path: str | Path | None = "data/processed/annotations_coco.json",
    report_path: str | Path | None = "reports/annotation_audit.md",
    class_names: tuple[str, ...] | list[str] = DEFAULT_CLASS_NAMES,
    category_id_offset: int = 0,
    tol_px: float = 0.5,
    require_verified: bool = True,
) -> dict:
    """Chuyển nhãn YOLO sang COCO JSON, validate, xuất file JSON.

    Pool đã gộp (train+test) và chỉ còn ảnh verified: ảnh nào không có dòng mapping hoặc
    verification_status != "verified" bị loại (action="image_skipped") và ghi vào báo cáo,
    không âm thầm bỏ. Đặt require_verified=False để giữ lại và đánh dấu unresolved.

    Quy trình:
        1. Đọc raw_inventory.csv (width/height/split/image_path/label_path) và video_mapping.csv.
        2. Mỗi ảnh đọc được -> 1 mục `images` (giữ thêm: split gốc, video_id, source_video,
           mapping_status, image_code). Ảnh không đọc được/kích thước sai bị loại và ghi vào báo cáo.
        3. Tìm nhãn: ưu tiên label_path trong inventory, nếu không có thì tìm theo stem trong
           label_dirs. Nhãn phải cùng stem với ảnh (tránh gắn sai ảnh). Nhiều file trùng stem -> lỗi.
        4. Mỗi dòng YOLO (class xc yc w h) -> bbox COCO xywh pixel. Dòng sai định dạng, class_id
           ngoài mapping, bbox sai -> KHÔNG đưa vào COCO nhưng ghi vào báo cáo (action="rejected").
           Bbox vượt biên <= tol_px (lỗi làm tròn) được cắt về biên và ghi (action="clipped").
        5. validate_coco() trên kết quả; ghi JSON và báo cáo markdown.

    Args:
        inventory, mapping: đường dẫn CSV hoặc DataFrame (N01, N02).
        label_dirs: thư mục chứa .txt (mặc định chỉ data/raw/labels sau khi gộp).
        require_verified: True thì chỉ nhận ảnh verified (xem trên).
        output_path / report_path: None thì không ghi file.
        class_names: tên lớp theo thứ tự class_id YOLO. Mặc định ("Drowning", "Swimming")
            -> 0=Drowning, 1=Swimming. Đã xác nhận: 0=Drowning, 1=Swimming.
        category_id_offset: category_id của lớp đầu tiên (0 = giữ nguyên YOLO).
        tol_px: sai số vượt biên (pixel) được cắt thay vì loại.

    Returns:
        dict {coco, issues, stats, validation}.
    """

    def _read(src):
        if isinstance(src, pd.DataFrame):
            return src.copy().fillna("").astype(str)
        return pd.read_csv(src, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    inv = _read(inventory)
    for col in ("image_id", "file_name", "width", "height"):
        if col not in inv.columns:
            raise ValueError(f"inventory thiếu cột bắt buộc: {col}")
    for col in ("split", "image_path", "label_path", "image_readable"):
        if col not in inv.columns:
            inv[col] = ""
    mp = _read(mapping)
    for col in ("image_id", "file_name", "video_id", "source_video", "verification_status"):
        if col not in mp.columns:
            raise ValueError(f"video_mapping thiếu cột bắt buộc: {col}")
    mp_by_id = {r["image_id"]: r for r in mp.to_dict("records")}
    mp_by_name = {r["file_name"]: r for r in mp.to_dict("records")}

    class_names = list(class_names)
    categories = [
        {"id": i + category_id_offset, "name": n, "supercategory": "person"}
        for i, n in enumerate(class_names)
    ]

    # Chỉ mục nhãn theo stem
    label_map: dict[str, list[Path]] = {}
    for d in label_dirs:
        d = Path(d)
        if d.exists():
            for p in d.rglob("*.txt"):
                label_map.setdefault(p.stem, []).append(p)

    issues: list[dict] = []

    def log(file_name, code, detail, action, label_path=None, line=None):
        issues.append(
            {"file_name": file_name, "label_path": str(label_path) if label_path else "",
             "line": line, "code": code, "detail": detail, "action": action}
        )

    images: list[dict] = []
    annotations: list[dict] = []
    ann_id = 1
    seen_names: set[str] = set()
    boxes_in_file = 0
    labels_per_split: dict[str, Counter] = {}

    for row in inv.to_dict("records"):
        name = row["file_name"]
        try:
            width, height = int(float(row["width"])), int(float(row["height"]))
        except ValueError:
            width = height = 0
        readable = row["image_readable"].strip().lower() in ("true", "1", "yes", "")

        if name in seen_names:
            log(name, "duplicate_file_name", "file_name trùng trong inventory", "image_skipped")
            continue
        seen_names.add(name)
        if not readable or width <= 0 or height <= 0:
            log(name, "image_unreadable", f"ảnh không đọc được hoặc kích thước sai ({row['width']}x{row['height']})", "image_skipped")
            continue

        m = mp_by_id.get(row["image_id"]) or mp_by_name.get(name)
        if m is None:
            if require_verified:
                log(name, "no_mapping", "ảnh không có dòng trong video_mapping.csv", "image_skipped")
                continue
            m = {"file_name": name, "video_id": "", "source_video": "", "verification_status": "unresolved"}
            log(name, "no_mapping", "ảnh không có dòng trong video_mapping.csv", "warning")
        elif m["file_name"] != name:
            log(name, "mapping_name_mismatch", f"mapping trỏ tới file_name khác: {m['file_name']}", "warning")
        status = m["verification_status"] or "unresolved"
        if status != "verified" or not m["video_id"]:
            if require_verified:
                log(name, "not_verified", f"status={status}, video_id='{m['video_id']}'", "image_skipped")
                continue
            log(name, "unresolved_video", "chưa xác định video_id; không được đưa vào split chống leakage", "warning")

        coco_id = len(images) + 1
        images.append(
            {
                "id": coco_id,
                "file_name": name,
                "width": width,
                "height": height,
                "image_code": row["image_id"],
                "split": row["split"] or None,  # split gốc cũ (nếu còn); split thật do N04 quyết định
                "image_path": row["image_path"],
                "video_id": m["video_id"] or None,
                "source_video": m["source_video"] or None,
                "mapping_status": status,
            }
        )
        labels_per_split.setdefault(row["split"] or "all", Counter())

        # --- tìm file nhãn ---
        stem = Path(name).stem
        label_path = None
        inv_label = row["label_path"].strip()
        if inv_label and Path(inv_label).exists():
            label_path = Path(inv_label)
        else:
            cands = label_map.get(stem, [])
            if len(cands) == 1:
                label_path = cands[0]
            elif len(cands) > 1:
                log(name, "ambiguous_label", "nhiều file nhãn cùng tên: " + "; ".join(map(str, cands)), "warning")
                continue
        if label_path is None:
            log(name, "missing_label", "không tìm thấy file nhãn", "warning")
            continue
        if label_path.stem != stem:
            log(name, "label_name_mismatch", f"nhãn {label_path.name} không cùng tên với ảnh", "rejected", label_path)
            continue

        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except Exception as exc:  # noqa: BLE001
            log(name, "label_unreadable", str(exc), "warning", label_path)
            continue
        if not any(ln.strip() for ln in lines):
            log(name, "empty_label", "file nhãn rỗng (coi là ảnh không có đối tượng)", "warning", label_path)
            continue

        for ln_no, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            boxes_in_file += 1
            vals = line.split()
            if len(vals) != 5:
                hint = " (có thể là polygon/segmentation)" if len(vals) > 5 else ""
                log(name, "bad_format", f"cần 5 giá trị, có {len(vals)}{hint}", "rejected", label_path, ln_no)
                continue
            try:
                cls_f = float(vals[0])
                xc, yc, w, h = (float(v) for v in vals[1:])
                if not cls_f.is_integer():
                    raise ValueError("class_id không phải số nguyên")
                if not all(math.isfinite(v) for v in (xc, yc, w, h)):
                    raise ValueError("tọa độ NaN/inf")
            except ValueError as exc:
                log(name, "bad_value", str(exc), "rejected", label_path, ln_no)
                continue
            cls = int(cls_f)
            if not 0 <= cls < len(class_names):
                log(name, "unknown_class", f"class_id={cls} ngoài mapping 0..{len(class_names) - 1}", "rejected", label_path, ln_no)
                continue
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                log(name, "bbox_out_of_range", f"giá trị YOLO ngoài [0,1]: {xc} {yc} {w} {h}", "rejected", label_path, ln_no)
                continue

            x = (xc - w / 2) * width
            y = (yc - h / 2) * height
            bw, bh = w * width, h * height
            errs = validate_bbox([x, y, bw, bh], width, height, "xywh", tol_px)
            if errs:
                log(name, "invalid_bbox", "; ".join(errs), "rejected", label_path, ln_no)
                continue

            # cắt lỗi làm tròn nhỏ về biên ảnh (có ghi nhận)
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
            if (x1, y1, x2, y2) != (x, y, x + bw, y + bh):
                log(name, "bbox_clipped", f"vượt biên <= {tol_px}px, đã cắt về biên ảnh", "clipped", label_path, ln_no)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                log(name, "invalid_bbox", "bbox rỗng sau khi cắt", "rejected", label_path, ln_no)
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": coco_id,
                    "category_id": cls + category_id_offset,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            labels_per_split[row["split"] or "all"][cls] += 1
            ann_id += 1

    coco = {
        "info": {
            "description": "Pool drowning detection - COCO annotations (N03)",
            "bbox_format": "xywh absolute pixels, origin top-left",
            "category_id_offset": category_id_offset,
        },
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }

    validation = validate_coco(
        coco, tol_px=0.0, expected_class_names=class_names,
        category_id_offset=category_id_offset, require_verified=require_verified,
    )

    code_counts = Counter((i["action"], i["code"]) for i in issues)
    stats = {
        "num_inventory_images": len(inv),
        "num_coco_images": len(images),
        "num_images_skipped": sum(1 for i in issues if i["action"] == "image_skipped"),
        "boxes_in_label_files": boxes_in_file,
        "num_annotations": len(annotations),
        "num_rejected_boxes": sum(1 for i in issues if i["action"] == "rejected"),
        "num_clipped_boxes": sum(1 for i in issues if i["action"] == "clipped"),
        "annotations_per_class": {
            class_names[k]: v for k, v in sorted(Counter(a["category_id"] - category_id_offset for a in annotations).items())
        },
        "annotations_per_split": {s: {class_names[k]: v for k, v in sorted(c.items())} for s, c in labels_per_split.items()},
        "issue_counts": {f"{a}:{c}": n for (a, c), n in sorted(code_counts.items())},
        "boxes_balance_ok": boxes_in_file == len(annotations) + sum(1 for i in issues if i["action"] == "rejected" and i["line"] is not None),
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        md = ["# Báo cáo audit annotation (N03)", ""]
        md += ["## 1. Tổng quan", "", "| Chỉ số | Giá trị |", "|---|---|"]
        md += [
            f"| Ảnh trong inventory | {stats['num_inventory_images']} |",
            f"| Ảnh đưa vào COCO | {stats['num_coco_images']} |",
            f"| Ảnh bị loại | {stats['num_images_skipped']} |",
            f"| Bbox trong file nhãn | {stats['boxes_in_label_files']} |",
            f"| Annotation trong COCO | {stats['num_annotations']} |",
            f"| Bbox bị loại (rejected) | {stats['num_rejected_boxes']} |",
            f"| Bbox bị cắt biên (clipped) | {stats['num_clipped_boxes']} |",
            f"| COCO validate | {'OK' if validation['ok'] else 'CÓ LỖI'} |",
            "",
            "## 2. Class mapping",
            "",
            "| class_id (YOLO) | category_id (COCO) | Tên lớp | Số bbox |",
            "|---|---|---|---|",
        ]
        for i, n in enumerate(class_names):
            md.append(f"| {i} | {i + category_id_offset} | {n} | {stats['annotations_per_class'].get(n, 0)} |")
        md += ["", "Số bbox theo split gốc: `" + json.dumps(stats["annotations_per_split"], ensure_ascii=False) + "`", ""]
        md += ["## 3. Số lượng vấn đề theo loại", "", "| Hành động | Loại | Số lượng |", "|---|---|---|"]
        for (a, c), n in sorted(code_counts.items()):
            md.append(f"| {a} | {c} | {n} |")
        if not code_counts:
            md.append("| - | không có vấn đề | 0 |")
        md += ["", "## 4. Chi tiết (không bỏ sót)", ""]
        for key in sorted(code_counts):
            action, code = key
            md += [f"### {action} / {code} ({code_counts[key]})", "", "| File ảnh | Dòng | Chi tiết |", "|---|---|---|"]
            for i in issues:
                if (i["action"], i["code"]) == key:
                    md.append(f"| {i['file_name']} | {i['line'] if i['line'] is not None else ''} | {str(i['detail']).replace('|', '/')} |")
            md.append("")
        md += ["## 5. Kết quả validate_coco", ""]
        md += [f"- Lỗi: {len(validation['errors'])}", f"- Cảnh báo: {len(validation['warnings'])}", ""]
        md += [f"- ERROR: {e}" for e in validation["errors"][:100]]
        md += [f"- WARNING: {w}" for w in validation["warnings"]]
        rp.write_text("\n".join(md) + "\n", encoding="utf-8")

    return {"coco": coco, "issues": issues, "stats": stats, "validation": validation}