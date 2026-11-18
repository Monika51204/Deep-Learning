"""Plotting functions for N04. Statistical calculations belong in src/data/eda.py."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_bar(data, x, y, title, xlabel, ylabel, output_path, rotation=0):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(data[x].astype(str), data[y])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="x", labelrotation=rotation)
    _save(fig, output_path)


def save_histogram(values, title, xlabel, output_path, bins=30):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=bins)
    ax.set(title=title, xlabel=xlabel, ylabel="Frequency")
    _save(fig, output_path)


def save_boxplot(data, group, value, title, xlabel, ylabel, output_path):
    groups = [g[value].dropna().values for _, g in data.groupby(group)]
    labels = [str(k) for k in data[group].dropna().unique()]
    fig, ax = plt.subplots(figsize=(8, 5))
    if groups:
        ax.boxplot(groups, labels=labels, showfliers=False)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    _save(fig, output_path)


def save_stacked_bar(data, x, columns, title, xlabel, ylabel, output_path, rotation=45):
    fig, ax = plt.subplots(figsize=(11, 6))
    bottom = [0] * len(data)
    for column in columns:
        values = pd.to_numeric(data[column], errors="coerce").fillna(0).tolist()
        ax.bar(data[x].astype(str), values, bottom=bottom, label=column)
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="x", labelrotation=rotation)
    ax.legend()
    _save(fig, output_path)


def save_scatter(data, x, y, hue, title, xlabel, ylabel, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, group in data.groupby(hue):
        ax.scatter(group[x], group[y], s=14, alpha=0.45, label=str(name))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    _save(fig, output_path)


def save_contact_sheet(image_records, output_path, max_images=16):
    """Draw COCO bbox overlays for supplied records: (image_path, boxes, title)."""
    from PIL import Image, ImageDraw
    records = list(image_records)[:max_images]
    if not records:
        return
    cols = 4
    rows = (len(records) + cols - 1) // cols
    cell_w, cell_h = 320, 350
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (image_path, boxes, title) in enumerate(records):
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((cell_w - 12, cell_h - 42))
        x0 = (index % cols) * cell_w + (cell_w - image.width) // 2
        y0 = (index // cols) * cell_h + 28
        sheet.paste(image, (x0, y0))
        sx = image.width / max(1, Image.open(image_path).width)
        sy = image.height / max(1, Image.open(image_path).height)
        for x, y, w, h, label in boxes:
            draw.rectangle((x0 + x * sx, y0 + y * sy, x0 + (x + w) * sx, y0 + (y + h) * sy), outline="red", width=2)
            draw.text((x0 + x * sx, y0 + y * sy), str(label), fill="yellow", stroke_width=1, stroke_fill="black")
        draw.text(((index % cols) * cell_w + 6, (index // cols) * cell_h + 6), str(title)[:45], fill="black")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
