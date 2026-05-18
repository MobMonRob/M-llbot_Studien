#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
import traceback
import torch
from ultralytics import YOLO


# ============================================
# FINAL TRAINING SCRIPT
# Jetson Orin Nano Super - YOLO26n
# Project: Tennis Ball Detection for MüllBot
# ============================================

# ---- Fixed project paths ----
DATA_YAML = Path("/home/muellbot/muellbot/yolo/data.yaml")
PROJECT_DIR = "/home/muellbot/muellbot/yolo/runs_muellbot"
RUN_NAME = "tennisball_yolo26n_final_jetson"

# ---- Model ----
MODEL_NAME = "yolo26n.pt"

# ---- Final-training settings for Jetson Orin Nano Super ----
EPOCHS = 120
IMGSZ = 640
BATCH_PRIMARY = 4
BATCH_FALLBACK = 2
WORKERS = 2
DEVICE = 0

# ---- Training behavior ----
PATIENCE = 25
CLOSE_MOSAIC = 10


def print_header() -> None:
    print("=" * 60)
    print("FINAL YOLO26n TRAINING - JETSON ORIN NANO SUPER")
    print("=" * 60)
    print(f"Dataset      : {DATA_YAML}")
    print(f"Project dir  : {PROJECT_DIR}")
    print(f"Run name     : {RUN_NAME}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Epochs       : {EPOCHS}")
    print(f"Image size   : {IMGSZ}")
    print(f"Batch        : {BATCH_PRIMARY} (fallback: {BATCH_FALLBACK})")
    print(f"Workers      : {WORKERS}")
    print(f"Patience     : {PATIENCE}")
    print("=" * 60)


def validate_environment() -> None:
    if not DATA_YAML.exists():
        print(f"ERROR: data.yaml nicht gefunden: {DATA_YAML}")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("ERROR: CUDA ist nicht verfügbar.")
        print("Prüfe dein Jetson-/Torch-Setup.")
        sys.exit(1)

    try:
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        gpu_name = "Unbekannte CUDA-GPU"

    print(f"CUDA verfügbar : {torch.cuda.is_available()}")
    print(f"GPU            : {gpu_name}")
    print()


def train_with_batch(batch_size: int) -> None:
    model = YOLO(MODEL_NAME)

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=batch_size,
        workers=WORKERS,
        device=DEVICE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        pretrained=True,
        cache=False,
        amp=True,
        patience=PATIENCE,
        cos_lr=True,
        close_mosaic=CLOSE_MOSAIC,
        save=True,
        save_period=10,
        exist_ok=True,
        val=True,
        plots=True,
        verbose=True,
        deterministic=False,
        single_cls=True
    )


def main() -> None:
    print_header()
    validate_environment()

    print("Starte Training mit Batch =", BATCH_PRIMARY)
    try:
        train_with_batch(BATCH_PRIMARY)
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda" in msg:
            print("\nWARNUNG: Batch 4 war zu groß. Versuche automatisch Batch 2.\n")
            torch.cuda.empty_cache()
            train_with_batch(BATCH_FALLBACK)
        else:
            print("\nFEHLER beim Training:")
            traceback.print_exc()
            sys.exit(1)
    except Exception:
        print("\nUNERWARTETER FEHLER beim Training:")
        traceback.print_exc()
        sys.exit(1)

    best_path = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    last_path = Path(PROJECT_DIR) / RUN_NAME / "weights" / "last.pt"
    results_png = Path(PROJECT_DIR) / RUN_NAME / "results.png"
    results_csv = Path(PROJECT_DIR) / RUN_NAME / "results.csv"

    print("\n" + "=" * 60)
    print("TRAINING ABGESCHLOSSEN")
    print("=" * 60)
    print(f"Best weights : {best_path}")
    print(f"Last weights : {last_path}")
    print(f"Results plot : {results_png}")
    print(f"Results csv  : {results_csv}")
    print("=" * 60)


if __name__ == "__main__":
    main()
