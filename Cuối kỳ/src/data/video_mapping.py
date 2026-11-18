"""N02 - Mapping frame.

Chỉ có đúng 2 hàm theo phân công:
    build_video_mapping()     tạo data/metadata/video_mapping.csv (1 dòng / ảnh)
    validate_video_mapping()  kiểm tra mapping (dùng cho manifest/split chống leakage)

Quy ước mapping: video_id được parse từ TÊN FILE.
Tên file Roboflow có dạng  <video>_<ext>-<frame>_jpg.rf.<hash>.jpg
    ví dụ  How-to-swim_mp4-12_jpg.rf.ab12....jpg  ->  video_id = "How-to-swim"
Ảnh KHÔNG khớp pattern video (ví dụ 1054_jpg, dr119_jpg, output29_jpg) thì KHÔNG đoán,
đánh dấu `unresolved`. Ảnh unresolved cần xác minh trước khi gán vào nhóm video.

Schema video_mapping.csv:
    image_id, file_name, video_id, source_video, source_reference, verification_status
Thứ tự frame (frame_index) không nằm trong schema chung; khi cần chia fold thì parse lại
từ file_name (số sau "-" cuối cùng, trước "_jpg") hoặc join theo file_name.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

MAPPING_COLUMNS = [
    "image_id",
    "file_name",
    "video_id",
    "source_video",
    "source_reference",
    "verification_status",
]
STATUS_VERIFIED = "verified"
STATUS_UNRESOLVED = "unresolved"
SOURCE_REFERENCE_CONFIRMED = "confirm"

# Bỏ hậu tố Roboflow ".rf.<hash>.jpg" trước khi parse.
_RF_SUFFIX = re.compile(r"\.rf\.[0-9A-Za-z]+\.(?:jpe?g|png)$", re.IGNORECASE)
# <video>_<ext>-<frame>_<jpg|jpeg|png>
_VIDEO_FRAME = re.compile(
    r"^(?P<source>.+?[_-](?:mp4|mov|avi|mkv|webm))-(?P<frame>\d+)_(?:jpe?g|png)$",
    re.IGNORECASE,
)
_EXT_SUFFIX = re.compile(r"[_-](?:mp4|mov|avi|mkv|webm)$", re.IGNORECASE)


def build_video_mapping(
    inventory: str | Path | pd.DataFrame = "data/raw_inventory.csv",
    output_path: str | Path | None = "data/metadata/video_mapping.csv",
) -> pd.DataFrame:
    """Tạo bảng mapping ảnh -> video (một dòng / ảnh, giữ thứ tự inventory).

    Args:
        inventory: đường dẫn raw_inventory.csv hoặc DataFrame có cột image_id, file_name.
        output_path: nơi ghi video_mapping.csv; None thì chỉ trả DataFrame, không ghi file.

    Returns:
        DataFrame theo MAPPING_COLUMNS.
        - Khớp pattern: video_id = tên video bỏ đuôi định dạng, bỏ "-"/"_" ở hai đầu
          (giữ nguyên hoa/thường); source_video = token video nguyên văn trong tên file;
          source_reference = "confirm"; verification_status = "verified".
        - Không khớp: video_id/source_video rỗng, verification_status = "unresolved".
    """
    if isinstance(inventory, pd.DataFrame):
        inv = inventory.copy()
    else:
        inv = pd.read_csv(inventory, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in ("image_id", "file_name") if c not in inv.columns]
    if missing:
        raise ValueError(f"inventory thiếu cột bắt buộc: {missing}")

    rows = []
    for image_id, file_name in zip(inv["image_id"].astype(str), inv["file_name"].astype(str)):
        match = _VIDEO_FRAME.match(_RF_SUFFIX.sub("", file_name))
        video_id = _EXT_SUFFIX.sub("", match["source"]).strip("-_") if match else ""
        if match and video_id:
            rows.append(
                (
                    image_id,
                    file_name,
                    video_id,
                    match["source"],
                    SOURCE_REFERENCE_CONFIRMED,
                    STATUS_VERIFIED,
                )
            )
        else:
            rows.append(
                (image_id, file_name, "", "", "no_video_pattern_in_file_name", STATUS_UNRESOLVED)
            )
    mapping = pd.DataFrame(rows, columns=MAPPING_COLUMNS)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mapping.to_csv(out, index=False, encoding="utf-8")
    return mapping


def validate_video_mapping(
    mapping: str | Path | pd.DataFrame = "data/metadata/video_mapping.csv",
    inventory: str | Path | pd.DataFrame | None = None,
    raise_on_error: bool = False,
) -> dict:
    """Kiểm tra video_mapping.csv; trả về báo cáo {ok, errors, warnings, stats}.

    Lỗi (errors, ok=False): sai schema; image_id trùng (phải một dòng/ảnh); status không hợp lệ;
    dòng verified thiếu video_id/source_reference; dòng unresolved lại có video_id;
    (nếu có inventory) thiếu/thừa ảnh so với inventory, hoặc video_id/status không khớp
    kết quả parse lại từ file_name (ảnh bị gán nhầm video).
    Cảnh báo (warnings): có ảnh unresolved cần xác minh nguồn; một video có nhiều cách viết
    id (khác hoa/thường/dấu phân cách).

    Args:
        mapping: đường dẫn CSV hoặc DataFrame.
        inventory: raw_inventory.csv (hoặc DataFrame) để đối chiếu; bỏ qua nếu None.
        raise_on_error: True thì raise ValueError khi có lỗi.
    """
    if isinstance(mapping, pd.DataFrame):
        df = mapping.copy()
    else:
        df = pd.read_csv(mapping, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = df.fillna("")

    errors: list[str] = []
    warnings: list[str] = []
    stats: dict = {}

    if list(df.columns) != MAPPING_COLUMNS:
        errors.append(f"schema sai: cần {MAPPING_COLUMNS}, đang có {list(df.columns)}")
    else:
        dup = df.loc[df["image_id"].duplicated(keep=False), "image_id"].unique().tolist()
        if dup:
            errors.append(f"image_id trùng ({len(dup)}): {dup[:5]}")

        bad_status = df.loc[
            ~df["verification_status"].isin([STATUS_VERIFIED, STATUS_UNRESOLVED]), "image_id"
        ].tolist()
        if bad_status:
            errors.append(f"verification_status không hợp lệ ({len(bad_status)}): {bad_status[:5]}")

        verified = df["verification_status"] == STATUS_VERIFIED
        unresolved = df["verification_status"] == STATUS_UNRESOLVED
        no_id = df.loc[verified & (df["video_id"].str.strip() == ""), "image_id"].tolist()
        if no_id:
            errors.append(f"dòng verified thiếu video_id ({len(no_id)}): {no_id[:5]}")
        no_ref = df.loc[verified & (df["source_reference"].str.strip() == ""), "image_id"].tolist()
        if no_ref:
            errors.append(f"dòng verified thiếu source_reference/bằng chứng ({len(no_ref)}): {no_ref[:5]}")
        guessed = df.loc[unresolved & (df["video_id"].str.strip() != ""), "image_id"].tolist()
        if guessed:
            errors.append(f"dòng unresolved nhưng có video_id ({len(guessed)}): {guessed[:5]}")

        n_unres = int(unresolved.sum())
        if n_unres:
            warnings.append(f"{n_unres} ảnh unresolved - cần xác minh nguồn video")

        ids = sorted(set(df.loc[verified, "video_id"]) - {""})
        by_key: dict[str, list[str]] = {}
        for vid in ids:
            by_key.setdefault(re.sub(r"[^a-z0-9]", "", vid.lower()), []).append(vid)
        variants = [v for v in by_key.values() if len(v) > 1]
        if variants:
            warnings.append(f"video có nhiều cách viết id, cần xem tay xem có phải cùng video: {variants}")

        stats.update(
            num_images=len(df),
            num_verified=int(verified.sum()),
            num_unresolved=n_unres,
            num_videos=len(ids),
            verified_rate=round(float(verified.mean()), 4) if len(df) else 0.0,
        )

        if inventory is not None:
            inv = (
                inventory.copy()
                if isinstance(inventory, pd.DataFrame)
                else pd.read_csv(inventory, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            )
            missing_in_map = sorted(set(inv["image_id"]) - set(df["image_id"]))
            extra_in_map = sorted(set(df["image_id"]) - set(inv["image_id"]))
            if missing_in_map:
                errors.append(f"{len(missing_in_map)} ảnh có trong inventory nhưng thiếu trong mapping: {missing_in_map[:5]}")
            if extra_in_map:
                errors.append(f"{len(extra_in_map)} ảnh có trong mapping nhưng không có trong inventory: {extra_in_map[:5]}")

            expected = build_video_mapping(inv, output_path=None).set_index("image_id")
            cmp = df.drop_duplicates("image_id").set_index("image_id").join(
                expected[["file_name", "video_id", "verification_status"]], rsuffix="_expected", how="inner"
            )
            wrong = cmp.index[
                (cmp["file_name"] != cmp["file_name_expected"])
                | (cmp["video_id"] != cmp["video_id_expected"])
                | (cmp["verification_status"] != cmp["verification_status_expected"])
            ].tolist()
            if wrong:
                errors.append(f"{len(wrong)} dòng không khớp kết quả parse lại từ file_name: {wrong[:5]}")

    report = {"ok": not errors, "errors": errors, "warnings": warnings, "stats": stats}
    if raise_on_error and errors:
        raise ValueError("video_mapping không hợp lệ:\n- " + "\n- ".join(errors))
    return report