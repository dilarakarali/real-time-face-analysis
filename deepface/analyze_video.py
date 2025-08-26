
import cv2
from deepface import DeepFace
import matplotlib.pyplot as plt
import matplotlib.patches as patches

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

video_path = '/home/ubuntu/Desktop/staj/deepface/4750064-sd_640_360_30fps.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise IOError("Error: Video acilmadi.")

fourcc = cv2.VideoWriter_fourcc(*'XVID')
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output.avi', fourcc, cap.get(cv2.CAP_PROP_FPS), (frame_width, frame_height))

fig, ax = plt.subplots()

def analyze_face(face_image):
    try:
        analysis = DeepFace.analyze(img_path=face_image, actions=['emotion', 'age', 'gender', 'race'], enforce_detection=False)
        return analysis
    except Exception as e:
        print(f"Error analyzing face: {e}")
        return None

def update_frame(frame):
    ax.clear()
   
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.axis('off')

    for (x, y, w, h) in faces:
        face_image = frame[y:y+h, x:x+w]
        analysis = analyze_face(face_image)

        if analysis:
            if isinstance(analysis, list):
                analysis = analysis[0]
            
            age = analysis.get('age', 'N/A')
            gender = analysis.get('gender', 'N/A')
            dominant_race = analysis.get('dominant_race', 'N/A')
            dominant_emotion = analysis.get('dominant_emotion', 'N/A')

            rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor='r', facecolor='none')
            ax.add_patch(rect)

            info = f"Age: {age}, Gender: {gender}, Race: {dominant_race}, Emotion: {dominant_emotion}"
            ax.text(x, y - 10, info, color='blue', fontsize=8, va='bottom', ha='left', 
                    bbox=dict(facecolor='white', alpha=0.7))
    plt.draw()

def main():
    frame_skip = 5  
    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Video sonlandi veya okunamadi.")
            break

        frame_count += 1
        if frame_count % frame_skip == 0:
            frame_resized = cv2.resize(frame, (frame_width // 2, frame_height // 2))
            
            update_frame(frame_resized)
            plt.pause(0.1)
            out.write(cv2.resize(frame, (frame_width, frame_height)))

    cap.release()
    out.release()
    plt.close(fig)  

if __name__ == "__main__":
    main()
