import cv2
from ultralytics import YOLO
import argparse

def main(display=False, record=False): # bu fonksiyon iki parametre alır
    # Video dosyasının yolu
    video_path = '/home/ubuntu/Desktop/staj/yolo/2103099-sd_640_360_30fps.mp4'
    
    # YOLO modelini yükle (önceden eğitilmiş model)
    model = YOLO('yolov8n.pt')  # Model dosyasının yolu veya adı

    # VideoCapture nesnesi oluşturuluyor
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Video açılırken bir hata oluştu.")
        return

    # VideoWriter nesnesi oluşturuluyor (kaydetme için)
    if record:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('output.avi', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

    frame_count = 0  # Ekran görüntüsü dosya adları için sayıcı
    paused = False   # Video duraklatma durumu 

    # Video penceresini yeniden boyutlandırılabilir yapmak için namedWindow kullan
    if display:
        cv2.namedWindow('Video', cv2.WINDOW_NORMAL)

    # Toplam frame sayısını al
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Mevcut frame indeksini saklamak için değişken
    current_frame = 0

    while True:
        if not paused:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                print("Video bitti veya okunamadı.")
                break

            # YOLO modelini kullanarak nesne tespiti yap
            results = model(frame)
            annotated_frame = results[0].plot()  # Annotated frame ile birlikte nesneleri işaretle

            # Belirli bir nesne tespit edildiğinde video akışını kontrol et
            detected_objects = [result['name'] for result in results[0].boxes.data]
            if 'person' in detected_objects:  # Örneğin 'person' nesnesini tespit et
                print("Nesne tespit edildi. Video duraklatıldı.")
                paused = True
            else:
                # Mevcut frame'yi ekranda göster
                if display:
                    cv2.imshow('Video', annotated_frame)
                if record:
                    out.write(annotated_frame)
            
            # Sonraki frame'e geç
            current_frame += 1
            if current_frame >= total_frames:
                current_frame = 0  # Videonun sonuna geldiysek başa dön

        else:
            # Duraklatılmışsa, mevcut frame'yi ekranda göster
            if display:
                cv2.imshow('Video', frame)
            
            # 'space' tuşuna basıldığında video oynatmayı devam ettir
            key = cv2.waitKey(30) & 0xFF  # waitKey değeri 30ms
            if key == 32:  # space tuşunun ASCII kodu 32
                paused = False
                print("Video devam ediyor.")

        # Kullanıcıdan bir tuşa basmasını bekle
        key = cv2.waitKey(30) & 0xFF  # waitKey değeri 30ms

        # 'q' tuşuna basıldığında video penceresini kapat
        if key == ord('q'):
            print("Video durduruluyor.")
            break

        # 'd' tuşuna basıldığında video 50 frame ileri al
        if key == ord('d'):
            current_frame += 50
            if current_frame >= total_frames:
                current_frame = total_frames - 1  # Video sonunu geçme
            print(f"Video {current_frame} frame'e ilerletildi.")

        # 'a' tuşuna basıldığında video 50 frame geri al
        if key == ord('a'):
            current_frame -= 50
            if current_frame < 0:
                current_frame = 0  # Video başını geçme
            print(f"Video {current_frame} frame'e geri alındı.")

        # 's' tuşuna basıldığında ekran görüntüsü al ve JPG formatında kaydet
        if key == ord('s'):
            screenshot_filename = f'screenshot_{frame_count}.jpg'
            cv2.imwrite(screenshot_filename, annotated_frame)
            print(f"Ekran görüntüsü alındı ve '{screenshot_filename}' olarak kaydedildi.")
            frame_count += 1

    # VideoCapture ve VideoWriter nesnelerini ve pencereleri kapat
    cap.release()
    if record:
        out.release()
    cv2.destroyAllWindows()
    print("Video penceresi kapatıldı ve kaynaklar serbest bırakıldı.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Video işleme ve nesne tespiti.')
    parser.add_argument('--display', action='store_true', help='Video penceresini göster.')
    parser.add_argument('--record', action='store_true', help='Videoyu kaydet.')
    args = parser.parse_args()
    
    main(display=args.display, record=args.record)
