"""一次性脚本：将 VOC+JSON 格式垃圾数据集转为 COCO annotations.json"""
import json
import shutil
from pathlib import Path

dataset_dir = Path("datasets/detection/垃圾检测/MyDataset/home/aistudio/data/MyDataset")
json_dir = dataset_dir / "JSON"
image_dir = dataset_dir / "JPEGImages"
out_dir = Path("datasets/detection/垃圾检测/images")
out_dir.mkdir(parents=True, exist_ok=True)

images_list = []
annotations_list = []
ann_id = 1
img_id = 1
empty_count = 0

for jf in sorted(json_dir.iterdir()):
    if jf.suffix != ".json":
        continue

    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)

    sz = data.get("size", {})
    w = sz.get("width", 0)
    h = sz.get("height", 0)
    if w == 0 or h == 0:
        continue

    # Find and copy image
    stem = jf.stem
    img_path = None
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        candidate = image_dir / (stem + ext)
        if candidate.exists():
            img_path = candidate
            break
        candidate2 = image_dir / (stem + ext.upper())
        if candidate2.exists():
            img_path = candidate2
            break

    if img_path is None:
        print(f"WARNING: no image for {stem}")
        continue

    dst_name = f"{stem}.jpg"
    shutil.copy(img_path, out_dir / dst_name)

    images_list.append({
        "id": img_id,
        "file_name": dst_name,
        "width": w,
        "height": h,
    })

    # Extract bounding boxes
    objects = data.get("outputs", {}).get("object", [])
    if not objects:
        empty_count += 1

    for obj in objects:
        bbox = obj.get("bndbox", {})
        xmin = bbox.get("xmin", 0)
        ymin = bbox.get("ymin", 0)
        xmax = bbox.get("xmax", 0)
        ymax = bbox.get("ymax", 0)
        bw = max(0, xmax - xmin)
        bh = max(0, ymax - ymin)
        annotations_list.append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": 0,
            "bbox": [xmin, ymin, bw, bh],
            "area": bw * bh,
            "iscrowd": 0,
        })
        ann_id += 1

    img_id += 1

coco_data = {
    "images": images_list,
    "annotations": annotations_list,
    "categories": [{"id": 0, "name": "waste"}],
}

with open(Path("datasets/detection/垃圾检测") / "annotations.json", "w", encoding="utf-8") as f:
    json.dump(coco_data, f, ensure_ascii=False)

print(f"Done: {len(images_list)} images, {len(annotations_list)} annotations")
print(f"Empty images (no objects): {empty_count}")
print(f"Output: datasets/detection/垃圾检测/annotations.json")
