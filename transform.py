from ultralytics import YOLO

model = YOLO("/home/muellbot/muellbot/yolo/best.onnx")

model.export(
    format="engine",
    imgsz=512,
    half=True,
    device=0,
    workspace=2,
    dynamic=False
)
