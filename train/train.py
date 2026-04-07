from ultralytics import YOLO

# Önceden eğitilmiş küçük YOLO modeli
model = YOLO("yolov8n.pt")
# model = YOLO("runs/detect/train6/weights/best.pt") -> devam eğitimi


# Eğitim
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8
)



