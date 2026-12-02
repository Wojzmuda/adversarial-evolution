
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

raw_data = Path("data/raw")
prepared_dir = Path("data/prepared")
debug_dir = Path("data/debug")

prepared_dir.mkdir(parents=True,exist_ok=True)
debug_dir.mkdir(parents=True,exist_ok=True)


for i, image in enumerate(sorted(raw_data.glob("*.jpg"))):
    img = cv2.imread(str(image))

    if img is None:
        print(f"Nie można wczytać: {image.name}")
        continue

    h, w = img.shape[:2]
    max_side = max(h, w)

    if max_side > 1080:
        scale = 1080 / max_side
        img = cv2.resize(
            img, (int(w * scale), int(h * scale))
        )

    if min(img.shape[:2]) < 640:
        print(f"Zdjęcie {image.name} ma za małą rozdzielczość.")
        continue

    cv2.imwrite(str(prepared_dir / f"{i}_scaled.jpg"), img)
  



#___________________________________

det_model = YOLO("models/yolov8n.pt")
pose_model = YOLO("models/yolov8n-pose.pt")
det_model.to("cuda")
pose_model.to("cuda")
roi_data ={}

for img_path in sorted(prepared_dir.glob("*.jpg")):
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"Nie można wczytać: {img_path.name}")
        continue
    results = det_model(img, classes=[0], verbose=False)[0]

    if len(results.boxes) == 0 :
        continue

    box = results.boxes[0]
    base_conf = float(box.conf[0])
    person_box = box.xyxy[0].cpu().numpy().tolist()
    print(f"conf of img: {img_path.name} = {base_conf}")
    if base_conf<=0.90:
        print(f"Odrzucono {img_path.name}: conf={base_conf:.2f}")
        continue


    pose_res = pose_model(img, verbose=False)[0]
    
    if pose_res.keypoints is None or len(pose_res.keypoints.xy) == 0:
        print(f"Brak punktów szkieletowych: {img_path.name}")
        continue

    kpts = pose_res.keypoints.xy[0].cpu().numpy()
    kpts_conf = pose_res.keypoints.conf[0].cpu().numpy()
    flag=0
    idx = [5,6,11,12]
    for id in idx:
        if kpts_conf[id]<0.5:
            flag=1
            print(f"kpts are not visible with confidence above 0.5")
            break
    if flag==0:
        xs = [kpts[i][0] for i in idx]
        ys = [kpts[i][1] for i in idx]
        rx1 = min(xs)
        rx2 = max(xs)
        ry1 = min(ys)
        ry2 = max(ys)
    else:
        px1, py1, px2, py2 = person_box
        pw, ph = px2 - px1, py2 - py1
        rx1, rx2 = px1 + 0.25 * pw, px1 + 0.75 * pw
        ry1, ry2 = py1 + 0.20 * ph, py1 + 0.60 * ph
    rw = rx2 - rx1
    rh = ry2 - ry1

    dx = 0.10 * rw
    dy = 0.10 * rh
    #nie bardzo tu rozumiem
    roi_x1 = int(rx1 + dx)
    roi_x2 = int(rx2 - dx)
    roi_y1 = int(ry1 + dy)
    roi_y2 = int(ry2 - dy)
    img_copy = img.copy()
    px1, py1, px2, py2 = [int(v) for v in person_box]
    cv2.rectangle(img_copy, (px1, py1), (px2, py2), (0, 255, 0), 2)
    cv2.rectangle(img_copy, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 0, 255), 2)
    cv2.imwrite(str(debug_dir / img_path.name), img_copy)

    roi_data[img_path.name] = {
    "base_conf": base_conf,
    "person_box": person_box,
    "roi_box": [roi_x1, roi_y1, roi_x2, roi_y2],
    "fallback_used": bool(flag)
    }
with open("data/roi_data.json", "w") as f:
    json.dump(roi_data, f, indent=2)
    

