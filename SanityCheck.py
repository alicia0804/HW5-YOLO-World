from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["person", "bus", "car", "dog"])

results = model.predict("YOLO-World/demo/sample_images/bus.jpg", device="mps")
results[0].show()