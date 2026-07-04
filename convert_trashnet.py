"""一次性脚本：将 TrashNet++ YOLO 格式转为 COCO annotations.json"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

dataset_dir = Path("datasets/detection/TrashNet++")
label_dir = dataset_dir / "test" / "labels"
image_dir = dataset_dir / "test" / "images"
out_dir = dataset_dir / "images"
out_dir.mkdir(parents=True, exist_ok=True)

images_list = []
annotations_list = []
ann_id = 1
img_id = 1

for label_file in sorted(label_dir.iterdir()):
    if not label_file.suffix == ".txt":
        continue
    stem = label_file.stem

    # Find matching image
    img_path = None
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        candidate = image_dir / (stem + ext)
        if candidate.exists():
            img_path = candidate
            break
    if img_path is None:
        print(f"WARNING: no image for {stem}")
        continue

    im = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        print(f"WARNING: cannot read {img_path}")
        continue
    h, w = im.shape[:2]

    # Copy image to flat images dir
    dst_name = f"{stem}.jpg"
    # imdecode 已经是 BGR，cv2.imwrite 配合 imencode + tofile 才能写中文路径
    ok, buf = cv2.imencode(".jpg", im)
    if ok:
        buf.tofile(str(out_dir / dst_name))
    else:
        print(f"WARNING: cannot encode {dst_name}")
        continue

    images_list.append({
        "id": img_id,
        "file_name": dst_name,
        "width": w,
        "height": h,
    })

    # Convert YOLO labels -> COCO bbox
    with open(label_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, bw, bh = [float(x) for x in parts]
            x = (cx - bw / 2) * w
            y = (cy - bh / 2) * h
            bw_abs = bw * w
            bh_abs = bh * h
            annotations_list.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 0,
                "bbox": [round(x, 2), round(y, 2), round(bw_abs, 2), round(bh_abs, 2)],
                "area": round(bw_abs * bh_abs, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    img_id += 1

coco_data = {
    "images": images_list,
    "annotations": annotations_list,
    "categories": [{"id": 0, "name": "waste"}],
}

with open(dataset_dir / "annotations.json", "w") as f:
    json.dump(coco_data, f, ensure_ascii=False)

print(f"Done: {len(images_list)} images, {len(annotations_list)} annotations")
print(f"Output: {dataset_dir / 'annotations.json'}")
