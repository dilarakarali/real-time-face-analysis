import cv2

# Haar kaskad dosyasının yolu
face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Haar kaskad sınıflayıcıyı yükle
face_cascade = cv2.CascadeClassifier(face_cascade_path)

# Basit bir test: boş bir görüntü oluştur
test_image = cv2.imread(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if not face_cascade.empty():
    print("Haar cascade classifier successfully loaded.")
else:
    print("Failed to load Haar cascade classifier.")
