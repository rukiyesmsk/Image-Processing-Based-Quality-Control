import cv2

# 0 çalışmazsa 1 veya 2 dene
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("iPhone (iVCam) baglanamadi!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("iPhone iVCam Kamerasi", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

# bu python dosyası iPhone iVCam uygulamasından 
# gelen video akışını OpenCV kullanarak gösterir.
# kamera neden açılmıyor? ivcam bağlandı mı?
# index doğru mu? gibi şeylere bakar yani debug/test dosyası

