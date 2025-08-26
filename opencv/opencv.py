import cv2
import argparse

def main(display=True):
    video_path = 'C:\Users\ASUS\Desktop\staj\opencv\2103099-sd_640_360_30fps.mp4'
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Video acilmadi.")
        return
    
    paused = False
    if display:
        cv2.namedWindow('Video', cv2.WINDOW_NORMAL)
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_frame = 0
    
    while True:
        if not paused:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            if not ret:
                print("Video bitti veya okunamadi.")
                break
            
            if display:
                cv2.imshow('Video', frame)
            
            current_frame += 1
            if current_frame >= total_frames:
                current_frame = 0
        else:
            if display and 'frame' in locals():
                cv2.imshow('Video', frame)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            print("Video durduruluyor.")
            break
        elif key == 32:  # Space key
            paused = not paused
            if paused:
                print("Video duraklatildi. Devam etmek için space tuşuna basin.")
            else:
                print("Video devam ediyor.")
    
    cap.release()
    if display:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video oynatma uygulamasi.")
    parser.add_argument('--display', action='store_true', help="Video penceresini ac.")
    args = parser.parse_args()
    main(display=args.display)
