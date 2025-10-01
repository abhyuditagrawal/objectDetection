# people_count_merge_faces.py
import cv2
import numpy as np
from ultralytics import YOLO

# ---------- CONFIG ----------
MODEL = "yolov8s.pt"     # try yolov8m.pt if you want more accuracy (slower)
IMG = "image.jpg"
YOLO_CONF = 0.18         # lower to catch small people
NMS_IOU = 0.45
FACE_MIN_SIZE = (20, 20) # min face size for Haar cascade
# ----------------------------

def iou(boxA, boxB):
    # boxes are [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1); interH = max(0, yB - yA + 1)
    inter = interW * interH
    areaA = (boxA[2]-boxA[0]+1)*(boxA[3]-boxA[1]+1)
    areaB = (boxB[2]-boxB[0]+1)*(boxB[3]-boxB[1]+1)
    return inter / (areaA + areaB - inter) if (areaA+areaB-inter)>0 else 0

def nms(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
    areas = (x2-x1+1)*(y2-y1+1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2-xx1+1)
        h = np.maximum(0.0, yy2-yy1+1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep

# Load model & image
model = YOLO(MODEL)
img = cv2.imread(IMG)
h_img, w_img = img.shape[:2]

# 1) Run YOLOv8 on full image
results = model(img, conf=YOLO_CONF, imgsz=1280)  # large imgsz helps
person_boxes = []
person_scores = []
for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        if label == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])
            person_boxes.append([x1, y1, x2, y2])
            person_scores.append(score)

# 2) Run Haar cascade face detector (catches heads)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=FACE_MIN_SIZE)

# Convert faces to [x1,y1,x2,y2] and treat them as person proposals if not overlapping existing person
for (x, y, w, hh) in faces:
    face_box = [x, y, x + w, y + hh]
    overlaps = [iou(face_box, pb) for pb in person_boxes] if person_boxes else []
    if len(overlaps) == 0 or max(overlaps) < 0.35:
        # add face as person with medium confidence
        person_boxes.append(face_box)
        person_scores.append(0.4)  # lower score since face->person is heuristic

# 3) Final NMS and drawing
keep_idx = nms(person_boxes, person_scores, iou_thresh=NMS_IOU)
final_boxes = [person_boxes[i] for i in keep_idx]
final_scores = [person_scores[i] for i in keep_idx]

out = img.copy()
for (x1,y1,x2,y2), s in zip(final_boxes, final_scores):
    cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(out, f"Person {s*100:.0f}%", (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

count = len(final_boxes)
cv2.putText(out, f"Total People: {count}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
cv2.imwrite("people_count_merged.jpg", out)
print(f"Detected {count} people. Saved as people_count_merged.jpg")
