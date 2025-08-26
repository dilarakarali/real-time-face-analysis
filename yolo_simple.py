import cv2
from ultralytics import YOLO
import argparse

video_path = 'videos/2103099-sd_640_360_30fps.mp4'

def main():
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Video acilmadi. Video yolu: {video_path}")
        return

    paused = False
    frame_skip = 50
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Videonun sonuna gelindi veya video acilmadi.")
                break
            
            cv2.imshow("Video", frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('r'):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            paused = False
        elif key == ord('d'):
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame + frame_skip)
        elif key == ord('f'):
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_frame - frame_skip))
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
