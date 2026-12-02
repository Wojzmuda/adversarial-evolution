import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

def compute_iou(box1, box2):
    ix1 = max(box1[0],box2[0])
    iy1 = max(box1[1],box2[1])
    ix2 = min(box1[2],box2[2])
    iy2 = min(box1[3],box2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    x1,y1,x2,y2 = box1
    area1 = (x2 - x1) * (y2 - y1)
    x2_1,y2_1,x2_2,y2_2 = box2
    area2 = (x2_2 - x2_1) * (y2_2 - y2_1)

    union = area1 + area2 - inter

    if union==0.0:
        return 0.0

    return inter/union

def apply_patch(img, roi_box, patch):
    rx1, ry1, rx2, ry2 = roi_box
    rw = rx2-rx1
    rh = ry2 - ry1

    patch_resized = cv2.resize(patch, (rw, rh), interpolation=cv2.INTER_NEAREST)

    patched = img.copy()
    patched[ry1:ry2, rx1:rx2] = patch_resized

    return patched

def evaluate_patch(model, img, person_box, roi_box, patch):
    patched_img = apply_patch(img,roi_box,patch)
    results = model(patched_img, classes=[0],conf=0.25, verbose=False)[0]
    best_conf=0
    for box in results.boxes:
        det_box = box.xyxy[0].cpu().numpy().tolist()
        det_conf = float(box.conf[0])
        iou = compute_iou(det_box, person_box)
        if iou>=0.5:
            best_conf = max(best_conf, det_conf)
    return best_conf

def evaluate_batch(model, img, person_box, roi_box, patches, batch_size=32, conf_thresh=0.25):
    confs = []

    for i in range(0, len(patches), batch_size):
        chunk = patches[i : i + batch_size]
        patched_imgs = [apply_patch(img, roi_box, p) for p in chunk]
        results_list = model(patched_imgs, classes=[0], conf=conf_thresh, verbose=False)

        for res in results_list:
            best_conf = 0.0
            for box in res.boxes:
                det_box = box.xyxy[0].cpu().numpy().tolist()
                det_conf = float(box.conf[0])
                if compute_iou(det_box, person_box) >= 0.5:
                    best_conf = max(best_conf, det_conf)
            confs.append(best_conf)

    return confs


if __name__ == "__main__":
    prepared_dir = Path("data/prepared")
    debug_dir = Path("data/debug")
    debug_dir.mkdir(parents=True, exist_ok=True)
    roi_file = Path("data/roi_data.json")

    with open(roi_file, "r") as f:
        roi_data = json.load(f)

    model = YOLO("models/yolov8n.pt")
    model.to("cuda")

    black_patch = np.zeros((32, 32, 3), dtype=np.uint8)

    for img_name, info in roi_data.items():
        img = cv2.imread(str(prepared_dir / img_name))
        if img is None:
            print(f"Nie można wczytać zdjęcia: {img_name}")
            continue

        black_conf = evaluate_patch(
            model, img, info["person_box"], info["roi_box"], black_patch
        )
        info["black_conf"] = black_conf

        diff = black_conf - info["base_conf"]
        print(
            f"{img_name} | baza: {info['base_conf']:.3f} | "
            f"czarny: {black_conf:.3f} | zmiana: {diff:+.3f}"
        )

        black_img = apply_patch(img, info["roi_box"], black_patch)
        cv2.imwrite(str(debug_dir / f"black_{img_name}"), black_img)

    with open(roi_file, "w") as f:
        json.dump(roi_data, f, indent=2)