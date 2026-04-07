import cv2
from ultralytics import YOLO

# Eğitilmiş modeli yükle
model = YOLO(r"C:\Users\Usser\Desktop\Görüntü İşlemeyle Kalite Kontrol\train\runs\detect\train9\weights\best.pt")

# iVCam kamera (gerekirse 1 veya 2 yap)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera acilamadi!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO tahmin
    results = model(frame, conf=0.30)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                "DEFECT",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    cv2.imshow("iPhone iVCam ile Kusur Tespiti", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
