
from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="data/d-fire/data.yaml",
        epochs=30,
        imgsz=640,
        batch=8,
        project="runs",
        name="fire_detection"
    )

if __name__ == "__main__":
    main()
