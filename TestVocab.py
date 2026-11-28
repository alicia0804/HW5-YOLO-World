import json
from ultralytics import YOLOWorld

vocab_path = "YOLO-World/data/texts/coco_class_texts.json"
with open(vocab_path, "r", encoding="utf-8") as f:
    raw_vocab = json.load(f)

print(f"Loaded {len(raw_vocab)} entries from {vocab_path}")
print("First 3 raw entries:", raw_vocab[:3])

classes = []
for item in raw_vocab:
    if isinstance(item, list) and len(item) > 0:
        classes.append(str(item[0]))
    elif isinstance(item, str):
        classes.append(item)

subset_classes = classes[:20]
print("Using first 20 classes:", subset_classes)

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(subset_classes)

results = model.predict(
    "YOLO-World/demo/sample_images/bus.jpg",
    conf=0.25,
    device="mps",
)

print("Model active names:", model.names)
print("Detections on bus.jpg with subset vocab:")
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = results[0].names[cls_id]
    conf = float(box.conf[0])
    print(f"  - {label}: {conf:.2f}")