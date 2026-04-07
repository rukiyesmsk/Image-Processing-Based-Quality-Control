import cv2
import os
import threading
import tkinter as tk
from tkinter import Label, Button, filedialog, Scale, HORIZONTAL, Frame
from ultralytics import YOLO
from PIL import Image, ImageTk
from datetime import datetime
import time

# ---------------- MODEL ----------------
#MODEL_PATH = "train/runs/detect/train/weights/best.pt"
MODEL_PATH = r"C:\Users\Usser\Desktop\Görüntü İşlemeyle Kalite Kontrol\train\runs\detect\train9\weights\best.pt"


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ best.pt bulunamadı! Yanlış model yüklenmesin diye program durduruldu.")

model = YOLO(MODEL_PATH)
MODEL_NAME = "Eğitilmiş Defect Modeli"

print("Model sınıfları:", model.names)

# ---------------- GLOBAL ----------------
cap = None
running = False
defect_count = 0
last_frame = None
last_detect_time = 0
COOLDOWN = 2.0  # saniye
confidence_threshold = 0.30  # Varsayılan değer 

# ---------------- KAYIT KLASÖRÜ ----------------
os.makedirs("saved_images", exist_ok=True)

# ---------------- KAMERA ----------------
def start_camera():
    global cap, running
    if running:
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        status_label.config(text="❌ Kamera açılamadı", fg="red")
        return

    running = True
    status_label.config(text="🟢 Kamera Çalışıyor", fg="green")
    threading.Thread(target=update_frame, daemon=True).start()

def stop_camera():
    global cap, running
    running = False
    if cap:
        cap.release()
    status_label.config(text="⏹ Kamera Durduruldu", fg="orange")

# ---------------- FOTOĞRAF YÜKLE ----------------
def load_image():
    global last_frame, defect_count, last_detect_time, confidence_threshold

    stop_camera()
    
    # Thread'in tamamen durması için biraz bekleme
    time.sleep(0.5)

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    image = cv2.imread(file_path)
    last_frame = image.copy()

    defect_detected = False
    results = model(image, conf=confidence_threshold, verbose=False)
    
    print(f"\n=== TAHMIN SONUÇLARI (Confidence: {confidence_threshold}) ===")
    print(f"Tahmin yapıldı. Sonuç sayısı: {len(results)}")
    
    for r in results:
        print(f"Box sayısı: {len(r.boxes)}")
        if len(r.boxes) == 0:
            continue

        for box in r.boxes:
            defect_detected = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            print(f"Kusur tespit edildi - Kutu: ({x1}, {y1}) - ({x2}, {y2}) | Güven: {confidence:.2%}")

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"defect ({confidence:.0%})"
            cv2.putText(image, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if defect_detected:
        result_label.config(text="❌ KUSURLU", fg="red")
        print("❌ Kusurlu ürün tespit edildi!")
        current_time = time.time()
        if current_time - last_detect_time > COOLDOWN:
            defect_count += 1
            last_detect_time = current_time
    else:
        result_label.config(text="✅ KUSURSUZ", fg="green")
        print("✅ Kusursuz ürün")

    counter_label.config(text=f"Kusurlu Ürün Sayısı: {defect_count}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(image)
    
    # Fotoğrafı ekrana sığacak şekilde yeniden boyutlandır (max 800x600)
    img.thumbnail((800, 600), Image.Resampling.LANCZOS)
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    status_label.config(text="🖼 Fotoğraf Analiz Edildi", fg="blue")

def load_image_thread():
    """Load image in background thread to prevent UI freezing"""
    threading.Thread(target=load_image, daemon=True).start()

# ---------------- FOTOĞRAF KAYDET ----------------
def save_image():
    global last_frame
    if last_frame is None:
        return

    filename = datetime.now().strftime("saved_images/%Y%m%d_%H%M%S.jpg")
    cv2.imwrite(filename, last_frame)
    status_label.config(text=f"📸 Kaydedildi: {filename}", fg="blue")

# ---------------- CANLI ANALİZ ----------------
def update_frame():
    global cap, running, defect_count, last_frame, last_detect_time, confidence_threshold

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        last_frame = frame.copy()
        defect_detected = False

        results = model(frame, conf=confidence_threshold, verbose=False)

        for r in results:
            if len(r.boxes) == 0:
                continue

            for box in r.boxes:
                defect_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                cv2.putText(frame, "defect", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2 )

        current_time = time.time()
        if defect_detected:
            result_label.config(text="❌ KUSURLU", fg="red")
            if current_time - last_detect_time > COOLDOWN:
                defect_count += 1
                last_detect_time = current_time
        else:
            result_label.config(text="✅ KUSURSUZ", fg="green")

        counter_label.config(text=f"Kusurlu Ürün Sayısı: {defect_count}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    stop_camera()

def update_confidence(value):
    """Confidence değerini güncelle"""
    global confidence_threshold
    confidence_threshold = float(value) / 100.0
    confidence_value_label.config(text=f"Güven Eşiği: {confidence_threshold:.2f}")
    print(f"Güven eşiği güncellendi: {confidence_threshold:.2f}")

# ---------------- GUI ----------------
root = tk.Tk()
root.title("Görüntü İşleme ile Kalite Kontrol Sistemi")
root.geometry("960x920")

Label(root, text="Derin Öğrenme Tabanlı Kalite Kontrol", font=("Arial", 20)).pack(pady=10)
Label(root, text=f"Kullanılan Model: {MODEL_NAME}", font=("Arial", 12)).pack()

video_label = Label(root)
video_label.pack(pady=10)

# Fotoğraf yükle butonu (video alanının altında)
load_btn_frame = tk.Frame(root)
load_btn_frame.pack(pady=5)
Button(load_btn_frame, text="🖼 Fotoğraf Yükle", width=20, command=load_image_thread).pack()

result_label = Label(root, text="Durum: -", font=("Arial", 18))
result_label.pack(pady=5)

counter_label = Label(root, text="Kusurlu Ürün Sayısı: 0", font=("Arial", 14))
counter_label.pack(pady=5)

status_label = Label(root, text="🔴 Kamera Kapalı", font=("Arial", 12))
status_label.pack(pady=5)

# Confidence Slider Frame
confidence_frame = tk.Frame(root)
confidence_frame.pack(pady=10)
Label(confidence_frame, text="Güven Eşiğini Ayarlayın:", font=("Arial", 10)).pack(side=tk.LEFT, padx=5)
confidence_slider = Scale(confidence_frame, from_=10, to=50, orient=HORIZONTAL, 
                          length=200, command=update_confidence, resolution=1)
confidence_slider.set(30)  # Varsayılan %30
confidence_slider.pack(side=tk.LEFT, padx=5)
confidence_value_label = Label(confidence_frame, text="Güven Eşiği: 0.30", font=("Arial", 10), width=15)
confidence_value_label.pack(side=tk.LEFT, padx=5)

btn_frame = tk.Frame(root)
btn_frame.pack(pady=15)

Button(btn_frame, text="📷 Kamerayı Başlat", width=20, command=start_camera).grid(row=0, column=0, padx=10)
Button(btn_frame, text="⏹ Kamerayı Durdur", width=20, command=stop_camera).grid(row=0, column=1, padx=10)
Button(btn_frame, text="💾 Fotoğraf Kaydet", width=20, command=save_image).grid(row=0, column=2, padx=10)
Button(btn_frame, text="❌ Çıkış", width=20, command=root.quit).grid(row=0, column=3, padx=10)

root.mainloop()
