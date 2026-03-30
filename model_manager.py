import os, sys, cv2, urllib.request
import numpy as np

os.makedirs("models", exist_ok=True)

YOLO_PATH = "models/yolov8n.pt"
SSD_PROTO_PATH = "models/MobileNetSSD_deploy.prototxt"
SSD_WEIGHT_PATH = "models/MobileNetSSD_deploy.caffemodel"

YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
PROTO_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt"
WEIGHT_URL = "https://github.com/djmv/MobilNet_SSD_opencv/raw/master/MobileNetSSD_deploy.caffemodel"

CLR = {"yolo": (100,255,0), "ssd": (255,160,0), "cnn": (255,0,200)}

yolo_model = None
ssd_net = None


# ───────────── DOWNLOAD ─────────────
def _dl(url, dest, name):
    print(f"Downloading {name}...")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"{name} downloaded ✓")
        return True
    except Exception as e:
        print(f"{name} FAILED: {e}")
        return False


# ───────────── LOAD MODELS ─────────────
def load_yolo():
    global yolo_model
    from ultralytics import YOLO

    path = "models/best.pt" if os.path.exists("models/best.pt") else YOLO_PATH

    if not os.path.exists(path):
        _dl(YOLO_URL, YOLO_PATH, "YOLOv8")
        path = YOLO_PATH

    try:
        yolo_model = YOLO(path)
        print("YOLO loaded ✓")
    except Exception as e:
        print("YOLO error:", e)


def load_ssd():
    global ssd_net

    if not os.path.exists(SSD_PROTO_PATH):
        _dl(PROTO_URL, SSD_PROTO_PATH, "SSD prototxt")

    if not os.path.exists(SSD_WEIGHT_PATH):
        _dl(WEIGHT_URL, SSD_WEIGHT_PATH, "SSD weights")

    try:
        ssd_net = cv2.dnn.readNetFromCaffe(SSD_PROTO_PATH, SSD_WEIGHT_PATH)
        print("SSD loaded ✓")
    except Exception as e:
        print("SSD error:", e)


def load_all_models():
    print("Loading models...")
    load_yolo()
    load_ssd()
    print("HOG ready ✓")


# ───────────── DRAW HELPERS ─────────────
def _box(img, x1, y1, x2, y2, label, color):
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    cv2.putText(img, label, (x1, y1-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _banner(img, txt, color):
    cv2.rectangle(img, (0,0), (img.shape[1], 40), (0,0,0), -1)
    cv2.putText(img, txt, (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# ───────────── YOLO ─────────────
def infer_yolo(img):
    if yolo_model is None:
        return 0, 0, img.copy(), []

    out = img.copy()
    confs = []

    results = yolo_model(img, conf=0.25)

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) != 0:
                continue

            conf = float(box.conf[0])
            confs.append(conf)

            x1,y1,x2,y2 = map(int, box.xyxy[0])
            _box(out, x1, y1, x2, y2, f"Human {conf:.0%}", CLR["yolo"])

    n = len(confs)
    avg = sum(confs)/n*100 if n else 0

    _banner(out, f"YOLO | Humans: {n} | Avg: {avg:.1f}%", CLR["yolo"])

    return n, round(avg,1), out, [round(x*100,1) for x in confs]


# ───────────── SSD (FIXED) ─────────────
def infer_ssd(img):
    if ssd_net is None:
        return 0,0,img.copy(),[]

    out = img.copy()
    h, w = img.shape[:2]
    confs = []

    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300,300)),
        scalefactor=0.007843,
        size=(300,300),
        mean=127.5,
        swapRB=True
    )

    ssd_net.setInput(blob)
    detections = ssd_net.forward()

    for i in range(detections.shape[2]):
        conf = float(detections[0,0,i,2])
        class_id = int(detections[0,0,i,1])

        if class_id != 15:
            continue

        if conf < 0.10:
            continue

        confs.append(conf)

        box = detections[0,0,i,3:7] * np.array([w,h,w,h])
        x1,y1,x2,y2 = map(int, box)

        _box(out, x1,y1,x2,y2, f"Human {conf:.0%}", CLR["ssd"])

    n = len(confs)
    avg = sum(confs)/n*100 if n else 0

    _banner(out, f"SSD | Humans: {n} | Avg: {avg:.1f}%", CLR["ssd"])

    return n, round(avg,1), out, [round(x*100,1) for x in confs]


# ───────────── HOG ─────────────
def infer_hog(img):
    out = img.copy()
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    rects, weights = hog.detectMultiScale(
        img,
        winStride=(4,4),
        padding=(8,8),
        scale=1.03
    )

    confs = []

    for (x,y,w,h),wt in zip(rects, weights):
        conf = float(min(wt,1.0))
        confs.append(conf)
        _box(out, x,y,x+w,y+h, f"Human {conf:.0%}", CLR["cnn"])

    n = len(confs)
    avg = sum(confs)/n*100 if n else 0

    _banner(out, f"HOG | Humans: {n} | Avg: {avg:.1f}%", CLR["cnn"])

    return n, round(avg,1), out, [round(x*100,1) for x in confs]


# ───────────── IMAGE ─────────────
def run_all_image(img_path, out_base):
    img = cv2.imread(img_path)
    if img is None:
        return {}

    res = {}

    for key, fn in [("yolo", infer_yolo), ("ssd", infer_ssd), ("cnn", infer_hog)]:
        n, avg, out, confs = fn(img)

        path = out_base + f"_{key}.jpg"
        cv2.imwrite(path, out)

        res[key] = {
            "count": n,
            "avg": avg,
            "confs": confs,
            "path": path
        }

    return res


# ───────────── VIDEO ─────────────
def run_all_video(vid_path, out_base):
    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        return {}

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    paths = {
        "yolo": f"{out_base}_yolo.mp4",
        "ssd": f"{out_base}_ssd.mp4",
        "cnn": f"{out_base}_cnn.mp4"
    }

    writers = {
        k: cv2.VideoWriter(v, fourcc, fps, (W,H))
        for k,v in paths.items()
    }

    max_counts = {k:0 for k in paths}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        for key, fn in [("yolo", infer_yolo), ("ssd", infer_ssd), ("cnn", infer_hog)]:
            n, _, out, _ = fn(frame)
            writers[key].write(out)
            max_counts[key] = max(max_counts[key], n)

    cap.release()
    for w in writers.values():
        w.release()

    res = {}
    for k in paths:
        res[k] = {
            "count": max_counts[k],
            "avg": 0,
            "path": paths[k]
        }

    return res