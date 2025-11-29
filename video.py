import cv2
from ultralytics import YOLO
import time
import os

MODEL_PATH = "yolov8m.pt"
INPUT_IMAGE = "descarga3.jpeg"
INPUT_VIDEO = "video2.mp4"

OUTPUT_DIR = "resultados"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Cargando modelo...")
model = YOLO(MODEL_PATH)

print("Modelo cargado correctamente. \n")

def run_on_image(image_path):
    print(f"Procesando: {image_path}")
    #inferencia
    results = model(image_path)
    #Guardar
    results[0].save(os.path.join(OUTPUT_DIR, "resultado_imagen.jpg"))
    #mostrar
    detections = results[0].boxes
    print(f"Detections: {len(detections)}")

    for box in detections:
        cls = int(box.cls)
        conf = float(box.conf)
        print(f"    -Class: {model.names[cls]}, Confidence: {conf:.2f}")
    print(f"Resultado guardado en {OUTPUT_DIR}")

def run_on_video(video_path):
    print(f"Procesando: {video_path}")
    cap = cv2.VideoCapture(video_path)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        os.path.join(OUTPUT_DIR, "resultados.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),)

    total_counts = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start = time.time()
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        for box in results[0].boxes:
            cls = int(box.cls)
            name = model.names[cls]
            total_counts[name] = total_counts.get(name, 0) + 1

        fps_text = f"FPS: {1/(time.time()-start):.2f}"
        cv2.putText(annotated, fps_text,(10,25), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        cv2.imshow("Resultado", annotated)
        out.write(annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\nConteo total de objetos destacados: ")
    for cls, count in total_counts.items():
        print(f"{cls}: {count}")

    print("\n Video Procesado y guardado en... \n")

if __name__ == "__main__":
    if os.path.exists(INPUT_IMAGE):
        run_on_image(INPUT_IMAGE)
    else:
        print("No existe el archivo de imagen")

    if os.path.exists(INPUT_VIDEO):
        run_on_video(INPUT_VIDEO)
    else:
        print("No existe el archivo de video")




