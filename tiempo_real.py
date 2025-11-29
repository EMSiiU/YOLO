import cv2
from ultralytics import YOLO
import time

model =  YOLO('yolov8m.pt')
cap = cv2.VideoCapture(0)
while(True):
    ret, frame = cap.read()
    if not ret:
        break
    t0 = time.time()
    results = model(frame , conf=0.5)
    fps = 1/(time.time()-t0)

    annotated = results[0].plot()

    cv2.putText(annotated, f"FPS: {fps:.2f}",(20,40),
                cv2.FONT_HERSHEY_PLAIN,1,(0,255,0),2)
    cv2.imshow('YOLO tiempo real',annotated)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()