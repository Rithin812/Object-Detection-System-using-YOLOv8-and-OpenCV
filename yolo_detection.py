import cv2
import time
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

prev_time = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        break

    # YOLO detection
    results = model(frame)

    # Draw bounding boxes
    frame = results[0].plot()

    # FPS calculation
    curr_time = time.time()
    fps = 1/(curr_time - prev_time)
    prev_time = curr_time

    # Show FPS
    cv2.putText(frame, f"FPS: {int(fps)}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    # Display
    cv2.imshow("YOLO Object Detection", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()