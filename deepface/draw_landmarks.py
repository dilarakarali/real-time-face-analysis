
from retinaface import RetinaFace
import cv2
import matplotlib.pyplot as plt
import numpy as np

def draw_rectangles_and_landmarks(image, faces):
    for face in faces:
        facial_area = face['facial_area']
        landmarks = face['landmarks']

        cv2.rectangle(image, (facial_area[0], facial_area[1]), (facial_area[2], facial_area[3]), (0, 0, 255), 1)

        for key, points in landmarks.items():
            if isinstance(points, (list, np.ndarray)):
                for i in range(0, len(points), 2):
                    x, y = int(points[i]), int(points[i+1])
                    cv2.circle(image, (x, y), 2, (0, 0, 255), -1)
def main(image_path):
    image = cv2.imread(image_path)
    
    faces = RetinaFace.detect_faces(image_path)
    
    if faces:
        draw_rectangles_and_landmarks(image, faces.values())
   
    plt.figure(figsize=(20, 20))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
if __name__ == "__main__":
    image_path = "/home/ubuntu/Desktop/staj/deepface/img2.jpg"
    main(image_path)
