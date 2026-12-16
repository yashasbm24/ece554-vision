import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parents[1] / "datasets" / "belgiumts"
raw = root / "raw"
annotations = raw / "BelgiumTSD_annotations" / "BTSD_training_GT.txt"
boxes = defaultdict(list)

with annotations.open(encoding="utf-8-sig") as source:
    for row in csv.reader(source, delimiter=";"):
        if not row or not row[0].startswith("00/"):
            continue
        image_path = raw / "camera00" / row[0]
        if image_path.is_file():
            boxes[image_path].append(tuple(map(float, row[1:5])))

frames = sorted(boxes)
if len(frames) < 10:
    raise SystemExit(f"Only {len(frames)} labeled images matched. Check step 1.")

cut = int(0.8 * len(frames))
first_val_frame = int(frames[cut].stem.split(".")[-1])
train = [p for p in frames[:cut] if int(p.stem.split(".")[-1]) < first_val_frame - 10]

for split, paths in [("train", train), ("val", frames[cut:])]:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
            labels = []
            for x1, y1, x2, y2 in boxes[path]:
                x1, x2 = max(0, x1), min(width, x2)
                y1, y2 = max(0, y1), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                cx = (x1 + x2) / (2 * width)
                cy = (y1 + y2) / (2 * height)
                w, h = (x2 - x1) / width, (y2 - y1) / height
                labels.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            if labels:
                image.convert("RGB").save(image_dir / f"{path.stem}.jpg", quality=95)
                (label_dir / f"{path.stem}.txt").write_text(
                    "\n".join(labels) + "\n", encoding="utf-8"
                )
                written += 1

    print(f"{split}: {written} labeled images")
    if written == 0:
        raise SystemExit(f"No usable images in {split}. Stop before training.")

(root / "signs.yaml").write_text(
    f"path: '{root.as_posix()}'\n"
    "train: images/train\n"
    "val: images/val\n"
    "names: {0: traffic sign}\n",
    encoding="utf-8",
)