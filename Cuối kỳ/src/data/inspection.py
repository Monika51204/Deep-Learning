"""
Kiểm tra chất lượng ảnh, annotation YOLO và metadata nguồn video.

File gồm 3 hàm:
    1. inspect_dataset()
       Kiểm kê ảnh trong data/raw/images.
    2. inspect_annotations()
       Kiểm tra nhãn YOLO bằng cách đối chiếu tên file ảnh và tên file .txt.
    3. inspect_video_metadata()
       Đối chiếu ảnh/frame với metadata video đã có.

Quy ước:
    - Không thay đổi, di chuyển hoặc xóa dữ liệu gốc.
    - Không ghép ảnh với nhãn theo thứ tự; luôn đối chiếu theo tên file
      (stem), ví dụ frame_001.jpg <-> frame_001.txt.
    - Không tự suy đoán video_id, video_name hoặc nguồn ảnh.
    - Ảnh chưa có metadata xác minh được sẽ được đánh dấu unknown/False.
    - Các hàm trả về dict để notebook sử dụng và hiển thị kết quả.

Dependencies:
    pip install pandas pillow

Tùy chọn phát hiện near-duplicate:
    pip install ImageHash
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image


def inspect_dataset(
    raw_dir: str | Path = "data/raw",
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
    check_duplicates: bool = True,
    check_near_duplicates: bool = True,
) -> dict:
    """
    Kiểm kê và kiểm tra chất lượng ảnh trong data/raw.

    Mỗi ảnh được ghi nhận:
        image_id, file_name, image_path, width, height,
        file_size_bytes, image_readable.

    Chức năng:
        - Kiểm tra ảnh có đọc được hay không.
        - Thống kê định dạng, kích thước và dung lượng ảnh.
        - Phát hiện file trùng nội dung bằng SHA256.
        - Tùy chọn phát hiện near-duplicate bằng perceptual hash (pHash).

    Args:
        raw_dir: Thư mục data/raw.
        image_extensions: Các định dạng ảnh được kiểm tra.
        check_duplicates: Có kiểm tra ảnh trùng SHA256 hay không.
        check_near_duplicates: Có kiểm tra near-duplicate bằng ImageHash
            hay không. Nếu thiếu ImageHash, phần kiểm tra này được bỏ qua.

    Returns:
        dict gồm:
            records: Danh sách thông tin từng ảnh.
            summary: Thống kê tổng quan.
            duplicates: Các nhóm ảnh trùng SHA256.
            near_duplicates: Các cặp ảnh gần giống (nếu được bật).
            errors: Danh sách lỗi khi kiểm tra file.
    """
    raw_dir = Path(raw_dir)
    image_root = raw_dir / "images"

    extensions = {ext.lower() for ext in image_extensions}
    image_paths = sorted(
        (
            path
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        ),
        key=lambda path: str(path).lower(),
    ) if image_root.exists() else []

    records = []
    errors = []
    hash_groups = {}
    perceptual_hashes = []
    imagehash_module = None

    if check_near_duplicates:
        try:
            import imagehash as imagehash_module
        except ImportError:
            errors.append({
                "file_path": None,
                "error": "Chưa cài ImageHash; bỏ qua near-duplicate.",
            })

    for index, path in enumerate(image_paths, start=1):
        record = {
            "image_id": f"IMG_{index:04d}",
            "file_name": path.name,
            "image_path": str(path),
            "width": None,
            "height": None,
            "file_size_bytes": None,
            "image_readable": False,
        }

        try:
            record["file_size_bytes"] = path.stat().st_size
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                record["width"], record["height"] = image.size

            record["image_readable"] = True

            if check_duplicates:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hash_groups.setdefault(digest, []).append(str(path))

            if check_near_duplicates and imagehash_module is not None:
                with Image.open(path) as image:
                    perceptual_hashes.append(
                        (str(path), imagehash_module.phash(image))
                    )

        except Exception as error:
            errors.append({
                "file_path": str(path),
                "error": str(error),
            })

        records.append(record)

    duplicates = [
        {"sha256_group": digest, "file_paths": paths, "count": len(paths)}
        for digest, paths in hash_groups.items()
        if len(paths) > 1
    ]

    near_duplicates = []
    if imagehash_module is not None:
        for i in range(len(perceptual_hashes)):
            path_a, hash_a = perceptual_hashes[i]
            for j in range(i + 1, len(perceptual_hashes)):
                path_b, hash_b = perceptual_hashes[j]
                distance = hash_a - hash_b
                if 0 < distance <= 5:
                    near_duplicates.append({
                        "file_path_1": path_a,
                        "file_path_2": path_b,
                        "hash_distance": int(distance),
                    })

    summary = {
        "total_images": len(records),
        "readable_images": sum(row["image_readable"] for row in records),
        "unreadable_images": sum(not row["image_readable"] for row in records),
        "format_distribution": {},
        "size_distribution": {},
        "total_size_bytes": sum(
            row["file_size_bytes"] or 0 for row in records
        ),
    }

    for row in records:
        extension = Path(row["file_name"]).suffix.lower()
        summary["format_distribution"][extension] = (
            summary["format_distribution"].get(extension, 0) + 1
        )

        if row["width"] is not None and row["height"] is not None:
            size = f'{row["width"]}x{row["height"]}'
            summary["size_distribution"][size] = (
                summary["size_distribution"].get(size, 0) + 1
            )

    return {
        "records": records,
        "summary": summary,
        "duplicates": duplicates,
        "near_duplicates": near_duplicates,
        "errors": errors,
    }


def inspect_annotations(
    image_records: list[dict],
    label_dirs: list[str | Path] | None = None,
    class_names: list[str] | None = None,
    num_classes: int | None = None,
) -> dict:
    """
    Kiểm tra annotation YOLO và ghép nhãn với ảnh theo tên file.
    Không sử dụng thứ tự file, thứ tự duyệt thư mục hoặc image_id để ghép
    ảnh với nhãn. Việc đối chiếu sử dụng tên file không kèm phần mở rộng.

    Chức năng:
        - Kiểm tra ảnh có file .txt tương ứng hay không.
        - Kiểm tra định dạng YOLO: class_id x_center y_center width height.
        - Kiểm tra class_id và tọa độ bounding box.
        - Đếm số bbox và phân bố lớp cho từng ảnh.
        - Ghi nhận file nhãn rỗng, thiếu nhãn và annotation lỗi.

    Args:
        image_records: Danh sách records trả về từ inspect_dataset()["records"].
        label_dirs: Các thư mục tìm file .txt. Mặc định là data/raw/labels.
        class_names: Danh sách tên lớp theo thứ tự class_id trong data.yaml.
            Nếu có, số lớp được xác định từ độ dài danh sách này.
        num_classes: Số lớp nếu không truyền class_names.

    Returns:
        dict gồm:
            records: Thông tin annotation tương ứng từng ảnh.
            summary: Thống kê annotation và phân bố lớp.
            errors: Danh sách lỗi theo file nhãn và dòng.
            duplicate_label_names: Tên nhãn bị trùng ở nhiều đường dẫn.
    """
    if label_dirs is None:
        label_dirs = [Path("data/raw/labels")]

    label_map = {}
    for label_dir in label_dirs:
        label_dir = Path(label_dir)
        if label_dir.exists():
            for label_path in label_dir.rglob("*.txt"):
                label_map.setdefault(label_path.stem, []).append(label_path)

    duplicate_label_names = {
        name: [str(path) for path in paths]
        for name, paths in label_map.items()
        if len(paths) > 1
    }

    if class_names is not None:
        num_classes = len(class_names)

    records = []
    errors = []
    total_class_counts = {}
    bbox_records = []

    for image in image_records:
        image_stem = Path(image["file_name"]).stem
        matching_labels = label_map.get(image_stem, [])

        label_path = None
        label_exists = len(matching_labels) > 0
        num_boxes = 0
        class_counts = {}
        valid_boxes = 0
        invalid_boxes = 0
        annotation_status = "missing"

        if len(matching_labels) == 1:
            label_path = matching_labels[0]
            annotation_status = "valid"

            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()

                for line_number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue

                    values = line.split()
                    if len(values) != 5:
                        invalid_boxes += 1
                        errors.append({
                            "label_path": str(label_path),
                            "line": line_number,
                            "error": "Mỗi dòng YOLO phải có đúng 5 giá trị.",
                            "content": line,
                        })
                        continue

                    try:
                        class_value = float(values[0])
                        coordinates = [float(value) for value in values[1:]]

                        if not class_value.is_integer():
                            raise ValueError("class_id phải là số nguyên.")

                        class_id = int(class_value)
                        x_center, y_center, width, height = coordinates

                        if not all(math.isfinite(value) for value in coordinates):
                            raise ValueError("Tọa độ không hợp lệ hoặc không hữu hạn.")

                        if class_id < 0:
                            raise ValueError("class_id không được âm.")

                        if num_classes is not None and class_id >= num_classes:
                            raise ValueError("class_id nằm ngoài danh sách lớp.")

                        if not (
                            0 <= x_center <= 1
                            and 0 <= y_center <= 1
                            and 0 < width <= 1
                            and 0 < height <= 1
                        ):
                            raise ValueError("Tọa độ bbox nằm ngoài khoảng YOLO.")

                        if (
                            x_center - width / 2 < 0
                            or x_center + width / 2 > 1
                            or y_center - height / 2 < 0
                            or y_center + height / 2 > 1
                        ):
                            raise ValueError("Bounding box vượt khỏi ảnh.")

                        num_boxes += 1
                        valid_boxes += 1
                        class_counts[class_id] = class_counts.get(class_id, 0) + 1
                        total_class_counts[class_id] = (
                            total_class_counts.get(class_id, 0) + 1
                        )
                        bbox_records.append({
                            "image_id": image["image_id"],
                            "file_name": image["file_name"],
                            "class_id": class_id,
                            "x_center": x_center,
                            "y_center": y_center,
                            "bbox_width": width,
                            "bbox_height": height,
                            "bbox_area": width * height,
                            "line_number": line_number,
                        })

                    except (ValueError, OverflowError) as error:
                        invalid_boxes += 1
                        errors.append({
                            "label_path": str(label_path),
                            "line": line_number,
                            "error": str(error),
                            "content": line,
                        })

                if invalid_boxes:
                    annotation_status = "invalid"
                elif not any(line.strip() for line in lines):
                    annotation_status = "empty"

            except Exception as error:
                annotation_status = "unreadable"
                errors.append({
                    "label_path": str(label_path),
                    "line": None,
                    "error": str(error),
                    "content": None,
                })

        elif len(matching_labels) > 1:
            annotation_status = "ambiguous"
            errors.append({
                "label_path": "; ".join(str(path) for path in matching_labels),
                "line": None,
                "error": "Có nhiều file nhãn cùng tên; không tự chọn file.",
                "content": None,
            })

        class_distribution = "; ".join(
            f"{class_id}:{count}"
            for class_id, count in sorted(class_counts.items())
        )

        records.append({
            "image_id": image["image_id"],
            "file_name": image["file_name"],
            "label_path": str(label_path) if label_path else None,
            "label_exists": label_exists,
            "num_boxes": num_boxes,
            "class_distribution": class_distribution,
            "valid_boxes": valid_boxes,
            "invalid_boxes": invalid_boxes,
            "annotation_status": annotation_status,
        })

    summary = {
        "total_images": len(image_records),
        "images_with_label": sum(row["label_exists"] for row in records),
        "images_without_label": sum(not row["label_exists"] for row in records),
        "images_without_boxes": sum(
            row["label_exists"] and row["num_boxes"] == 0 for row in records
        ),
        "total_boxes": sum(row["num_boxes"] for row in records),
        "valid_boxes": sum(row["valid_boxes"] for row in records),
        "invalid_boxes": sum(row["invalid_boxes"] for row in records),
        "class_distribution": total_class_counts,
        "annotation_status_distribution": {},
    }

    for row in records:
        status = row["annotation_status"]
        summary["annotation_status_distribution"][status] = (
            summary["annotation_status_distribution"].get(status, 0) + 1
        )

    return {
        "records": records,
        "summary": summary,
        "errors": errors,
        "duplicate_label_names": duplicate_label_names,
        "bbox_records": bbox_records,
    }


def inspect_video_metadata(
    image_records: list[dict],
    metadata_path: str | Path = "data/metadata/video_mapping_template.csv",
) -> dict:
    """
    Kiểm tra mapping ảnh/frame với video nguồn từ file video_mapping_template.csv

    Cấu trúc CSV:
        image_id, file_name, video_id, source_video,
        source_reference, verification_status

    File template hiện có thể chỉ chứa hàng tiêu đề, chưa có mapping.
    Trong trường hợp đó, tất cả ảnh/frame được ghi nhận là chưa xác định
    nguồn; hàm không tự tạo hoặc suy đoán thông tin video

    Chức năng:
        - Đọc metadata
        - Đối chiếu ảnh với metadata theo file_name; dùng image_id làm
        phương án đối chiếu khi metadata không có file_name.
        - Kiểm tra video_id và mapping_verified.
        - Phát hiện ảnh thiếu metadata, mapping trùng hoặc chưa xác minh.
        - Chỉ gán source_type="video" và source_group_id khi mapping
          có video_id và verification_status là trạng thái đã xác minh.
        - Không tự suy đoán hoặc tự gán video_id.

    Args:
        image_records: Danh sách records từ inspect_dataset()["records"].
        metadata_path: Đường dẫn file CSV mapping video.

    Returns:
        dict gồm:
            records: Mapping nguồn tương ứng từng ảnh/frame.
            summary: Thống kê metadata và tình trạng mapping.
            issues: Danh sách ảnh/mapping cần nhóm xác minh.
            duplicate_mappings: Các tên ảnh hoặc image_id bị mapping trùng.
    """

    
    metadata_path = Path(metadata_path)
    metadata_path = Path(metadata_path)
    expected_columns = (
        "image_id",
        "file_name",
        "video_id",
        "source_video",
        "source_reference",
        "verification_status",
    )
    metadata_columns = []
    metadata_rows = []

    if metadata_path.exists():
        metadata_df = pd.read_csv(metadata_path, dtype=str).fillna("")
        metadata_columns = list(metadata_df.columns)
        metadata_rows = metadata_df.to_dict("records")

    missing_columns = sorted(set(expected_columns) - set(metadata_columns))
    metadata_by_name = {}
    metadata_by_id = {}

    for row in metadata_rows:
        file_name = str(row.get("file_name", "")).strip()
        image_id = str(row.get("image_id", "")).strip()

        if file_name:
            metadata_by_name.setdefault(
                Path(file_name).name.casefold(), []
            ).append(row)
        if image_id:
            metadata_by_id.setdefault(image_id.casefold(), []).append(row)

    duplicate_mappings = {
        "file_name": {
            name: rows for name, rows in metadata_by_name.items()
            if len(rows) > 1
        },
        "image_id": {
            image_id: rows for image_id, rows in metadata_by_id.items()
            if len(rows) > 1
        },
    }

    verified_statuses = {
        "verified",
        "confirmed",
        "true",
        "1",
        "yes",
        "đã xác minh",
        "da xac minh",
    }
    unresolved_values = {"", "nan", "none", "unresolved", "unknown"}

    records = []
    issues = []
    verified_video_ids = set()

    if not metadata_path.exists():
        issues.append({
            "file_name": None,
            "issue": f"Không tìm thấy file metadata: {metadata_path}",
        })
    else:
        if missing_columns:
            issues.append({
                "file_name": None,
                "issue": (
                    "Metadata thiếu cột theo template: "
                    + ", ".join(missing_columns)
                ),
            })
    if metadata_path.exists() and not metadata_rows:
        issues.append({
            "file_name": None,
            "issue": (
                "File video_mapping_template.csv chưa có bản ghi mapping. "
                "Chưa thể xác định video nguồn cho các ảnh/frame."
            ),
        })

    for image in image_records:
        file_name = image["file_name"]
        image_id = str(image.get("image_id", "")).strip()

        # Ưu tiên ghép theo tên file. Chỉ dùng image_id nếu không có
        # file_name trong metadata tương ứng.
        matches = metadata_by_name.get(Path(file_name).name.casefold(), [])
        if not matches and image_id:
            matches = metadata_by_id.get(image_id.casefold(), [])

        video_id = None
        source_video = None
        source_reference = None
        verification_status = "unmapped"
        mapping_verified = False
        source_type = "unknown"
        source_group_id = None
        mapping_found = bool(matches)

        if len(matches) == 1:
            metadata = matches[0]
            video_id_value = str(metadata.get("video_id", "")).strip()
            video_id = (
                None
                if video_id_value.casefold() in unresolved_values
                else video_id_value
            )
            source_video_value = str(metadata.get("source_video", "")).strip()
            source_video = source_video_value or None
            source_reference_value = str(
                metadata.get("source_reference", "")
            ).strip()
            source_reference = source_reference_value or None
            verification_status = (
                str(metadata.get("verification_status", "")).strip()
                or "unverified"
            )

            mapping_verified = (
                verification_status.casefold() in verified_statuses
                and video_id is not None
            )

            if mapping_verified:
                source_type = "video"
                source_group_id = video_id
                verified_video_ids.add(video_id)
            else:
                if not video_id:
                    issues.append({
                        "file_name": file_name,
                        "issue": "Mapping thiếu video_id đã xác định.",
                    })
                if not mapping_verified:
                    issues.append({
                        "file_name": file_name,
                        "issue": (
                            "Mapping chưa được xác minh hoặc thiếu "
                            "verification_status."
                        ),
                    })
        elif len(matches) == 0:
            issues.append({
                "file_name": file_name,
                "issue": "Chưa có mapping ảnh/frame với video nguồn.",
            })

        else:
            verification_status = "duplicate_mapping"
            issues.append({
                "file_name": file_name,
                "issue": (
                    "Có nhiều dòng mapping cho ảnh này; cần nhóm xác minh."
                ),
            })

        records.append({
            "image_id": image_id,
            "file_name": file_name,
            "mapping_found": mapping_found,
            "source_type": source_type,
            "source_group_id": source_group_id,
            "mapping_verified": mapping_verified,
            "video_id": video_id,
            "source_video": source_video,
            "source_reference": source_reference,
            "verification_status": verification_status,
        })

    summary = {
        "metadata_path": str(metadata_path),
        "metadata_file_exists": metadata_path.exists(),
        "metadata_columns": metadata_columns,
        "missing_columns": missing_columns,
        "metadata_records": len(metadata_rows),
        "total_images": len(image_records),
        "images_with_mapping": sum(
            row["mapping_found"] for row in records
        ),
        "images_without_mapping": sum(
            not row["mapping_found"] for row in records
        ),
        "verified_images": sum(row["mapping_verified"] for row in records),
        "unverified_images": sum(
            row["mapping_found"] and not row["mapping_verified"]
            for row in records
        ),
        "verified_video_count": len(verified_video_ids),
        "duplicate_file_name_count": len(
            duplicate_mappings["file_name"]
        ),
        "duplicate_image_id_count": len(
            duplicate_mappings["image_id"]
        ),
        "ready_for_group_split": bool(
            image_records
            and not missing_columns
            and all(row["mapping_verified"] for row in records)
            and not duplicate_mappings["file_name"]
            and not duplicate_mappings["image_id"]
        ),
    }

    return {
        "records": records,
        "summary": summary,
        "issues": issues,
        "duplicate_mappings": duplicate_mappings,
    }