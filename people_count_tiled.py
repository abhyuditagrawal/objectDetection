# people_count_tiled.py
import cv2, numpy as np
from ultralytics import YOLO

MODEL = "yolov8s.pt"
IMG = "image.jpg"
CONF = 0.18
TILE_SIZE = 640
OVERLAP = 0.25     # 25% overlap
NMS_IOU = 0.45

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1); interH = max(0, yB - yA + 1)
    inter = interW * interH
    areaA = (boxA[2]-boxA[0]+1)*(boxA[3]-boxA[1]+1)
    areaB = (boxB[2]-boxB[0]+1)*(boxB[3]-boxB[1]+1)
    return inter / (areaA + areaB - inter) if (areaA+areaB-inter)>0 else 0

def nms(boxes, scores, iou_thresh=0.45):
    if not boxes:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1=boxes[:,0]; y1=boxes[:,1]; x2=boxes[:,2]; y2=boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    order = scores.argsort()[::-1]
    keep=[]
    while order.size>0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2-xx1+1); h = np.maximum(0.0, yy2-yy1+1)
        inter = w*h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds+1]
    return keep

# Load
model = YOLO(MODEL)
img = cv2.imread(IMG)
H, W = img.shape[:2]

step = int(TILE_SIZE * (1 - OVERLAP))
boxes_all, scores_all = [], []

# Sliding window tiles
for y in range(0, max(1, H - TILE_SIZE + 1), step):
    for x in range(0, max(1, W - TILE_SIZE + 1), step):
        x2 = min(x + TILE_SIZE, W)
        y2 = min(y + TILE_SIZE, H)
        x1 = max(0, x2 - TILE_SIZE)
        y1 = max(0, y2 - TILE_SIZE)
        crop = img[y1:y2, x1:x2]
        # Run YOLO on crop
        results = model(crop, conf=CONF, imgsz=TILE_SIZE)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if model.names[cls] == "person":
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                    # convert to original image coords
                    full_box = [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1]
                    boxes_all.append(full_box)
                    scores_all.append(float(box.conf[0]))

# Final NMS across all tiles
keep = nms(boxes_all, scores_all, iou_thresh=NMS_IOU)
final_boxes = [boxes_all[i] for i in keep]
final_scores = [scores_all[i] for i in keep]

# Draw & save
out = img.copy()
for (x1,y1,x2,y2), s in zip(final_boxes, final_scores):
    cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(out, f"Person {s*100:.0f}%", (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 2)

count = len(final_boxes)
cv2.putText(out, f"Total People: {count}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
cv2.imwrite("people_count_tiled.jpg", out)
print(f"Detected {count} people (tiled inference). Saved as people_count_tiled.jpg")
