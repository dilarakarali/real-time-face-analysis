
from deepface import DeepFace

img_path = "/home/ubuntu/Desktop/staj/deepface/img4.jpg"

results = DeepFace.analyze(img_path, actions=['age', 'gender', 'race', 'emotion'])

print("Yüz Özellikleri:")
for i, face in enumerate(results):
    print(f"\nYüz {i + 1}:")
    print(f"Yaş: {face['age']}")
    print(f"Cinsiyet: {face['gender']}")
    print(f"Irk: {face['race']}")
    print(f"Duygu: {face['emotion']}")

