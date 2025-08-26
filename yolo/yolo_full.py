
import cv2
import argparse
from ultralytics import YOLO

def main(video_path, output_path, model_path, class_id_to_highlight):
    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Video acilamadi. Belirtilen yol: {video_path}")
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

    class_colors = {
        'car': (255, 0, 0),    
        'truck': (0, 255, 0),  
        'bus': (0, 0, 255),    
        'motorbike': (255, 255, 0)  
    }

    class_names = model.names

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video bitti veya okunamadi.")
            break

        results = model(frame)

        annotated_frame = frame.copy()
        vehicle_count = 0  
        
        for result in results:
            boxes = result.boxes.xyxy  
            scores = result.boxes.conf  
            classes = result.boxes.cls  

            for box, score, cls in zip(boxes, scores, classes):
                x1, y1, x2, y2 = map(int, box)  
                class_id = int(cls)
                label = f'{class_names[class_id]} {score:.2f}' 
                
                class_name = class_names[class_id]
                if class_id_to_highlight == 1 and class_name == 'car':
                    color = class_colors['car']  
                    vehicle_count += 1
                elif class_id_to_highlight == 2 and class_name == 'truck':
                    color = class_colors['truck']  
                    vehicle_count += 1
                else:
                    continue 

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)  
                cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)  

        text = f'Tespit Edilen Arac Sayisi: {vehicle_count}'
        cv2.putText(annotated_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Detected Video', annotated_frame)

        out.write(annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Video durduruluyor.")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 ile araç tespiti yapar ve araç sayisini görüntüler.")
    parser.add_argument('--model_path', type=str, default='/home/ubuntu/Desktop/staj/yolo/yolov8n.pt', 
                        help='YOLO model dosya yolu')
    
    args = parser.parse_args()

    video_path = '/home/ubuntu/Desktop/staj/yolo/2103099-sd_640_360_30fps.mp4'
    output_path = '/home/ubuntu/Desktop/staj/yolo/processed_video.mp4'

    class_id_to_highlight = int(input("Sinif ID'sini girin (1: Arabalar, 2: Kamyonlar): "))

    main(video_path=video_path, output_path=output_path, model_path=args.model_path, 
         class_id_to_highlight=class_id_to_highlight)

