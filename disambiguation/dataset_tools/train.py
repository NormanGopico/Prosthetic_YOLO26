"""Train YOLO26 on a built dataset.

  python dataset_tools/train.py --data v1_baseline --model yolo26s --epochs 100
Results: dataset_thesis/runs/<data>_<model>/weights/best.pt  (copy to best.pt yourself after evaluating)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_map import DATA, REPO_ROOT, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26s", help="yolo26n / yolo26s, or a .pt to fine-tune from")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    # optimizer="auto" picked MuSGD at 0.03 and destroyed the pretrained weights, so it is set explicitly
    ap.add_argument("--lr0", type=float, default=0.001, help="0.001 from COCO weights, 0.0002 for the fine-tune")
    ap.add_argument("--optimizer", default="MuSGD", choices=["MuSGD", "AdamW", "SGD"])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    from ultralytics import YOLO
    w = args.model
    if w in ("yolo26n", "yolo26s"):
        w += ".pt"
        candidates = (os.path.join(REPO_ROOT, w), os.path.join(ROOT, w), os.path.join(DATA, "models", w))
        for c in candidates:
            if os.path.exists(c) and os.path.getsize(c) > 1e6:
                w = c
                break
    YOLO(w).train(
        data=os.path.join(DATA, "build", args.data, "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project=os.path.join(DATA, "runs"), name=args.name or f"{args.data}_{os.path.basename(args.model).replace('.pt', '')}",
        device=0, workers=6, patience=20, cos_lr=True, close_mosaic=12, seed=0, amp=True, plots=True,
        degrees=8, translate=0.15, scale=0.6, perspective=0.0003, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.45,
        mixup=0.05,
        optimizer=args.optimizer, lr0=args.lr0, lrf=0.02, momentum=0.9, warmup_epochs=2, warmup_bias_lr=0.0)


if __name__ == "__main__":
    main()
