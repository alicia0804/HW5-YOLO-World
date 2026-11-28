from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["person", "tie", "sports ball"])

results = model.predict(
    "YOLO-World/demo/sample_images/zidane.jpg",
    conf=0.25,
    device="mps",
)

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = results[0].names[cls_id]
    conf = float(box.conf[0])
    print(f"Detected: {label} ({conf:.2f})")

results[0].save(filename="zidane_pred.jpg")
print("Saved zidane_pred.jpg")