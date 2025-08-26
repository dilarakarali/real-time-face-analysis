from deepface import DeepFace

image_path1 = "/home/ubuntu/Desktop/staj/deepface/img1.jpg"
image_path2 = "/home/ubuntu/Desktop/staj/deepface/img2.jpg"

result = DeepFace.verify(image_path1, image_path2)

if result['verified']:
    print("Kişiler aynı")
else:
    print("İki farklı kişi")
