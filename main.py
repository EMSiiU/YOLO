from sympy.printing.pretty.pretty_symbology import annotated
from ultralytics import YOLO
import cv2

model = YOLO("yolov8m.pt")

img = cv2.imread("images.jpg")
results = model(img)

annotated = results[0].plot()
cv2.imshow("Image", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
