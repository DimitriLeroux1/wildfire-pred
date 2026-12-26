
from ultralytics import YOLO

model = YOLO("runs/detect/runs/fire_detection/weights/best.pt")

results = model.predict(
    source="data/3.jpeg",
    conf=0.5,
    save=True,
    project="outputs",
    name="detections"
)

for result in results:
    for box in result.boxes:
        label = model.names[int(box.cls.item())]
        confidence = box.conf.item()

        print(f"{label} : {confidence:.2%}")
