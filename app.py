from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response
import os, cv2
from werkzeug.utils import secure_filename
from datetime import datetime
import model_manager as mm

app = Flask(__name__)
app.secret_key = "drone2024secret"

# Create folders
for d in ["static/uploads/images","static/uploads/videos",
          "static/detected/images","static/detected/videos"]:
    os.makedirs(d, exist_ok=True)

IMG_EXTS = {"png","jpg","jpeg","bmp","webp"}
VID_EXTS = {"mp4","avi","mov","mkv","webm"}

stats = {"total_images":0,"total_videos":0,"total_humans":0,"recent":[]}
cam_active = False

def allowed(fn, exts):
    return "." in fn and fn.rsplit(".",1)[1].lower() in exts

def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_")

def fix_path(p):
    p = p.replace("\\","/")
    if "static/" in p:
        p = p[p.index("static/")+7:]
    return p

def fix_models(m):
    if not m:
        return {}
    for k in m:
        if "path" in m[k]:
            m[k]["path"] = fix_path(m[k]["path"])
    return m

def empty_mod():
    return {"count": 0, "avg": 0, "confs": [], "path": ""}

# ---------------- ROUTES ---------------- #

@app.route("/")
def index():
    return redirect(url_for("dashboard" if "u" in session else "login"))

@app.route("/login", methods=["GET","POST"])
def login():
    err = None
    if request.method == "POST":
        if request.form.get("username")=="admin" and request.form.get("password")=="admin":
            session["u"] = "admin"
            return redirect(url_for("dashboard"))
        err = "Wrong credentials. Use admin / admin"
    return render_template("login.html", error=err)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
def dashboard():
    if "u" not in session: return redirect(url_for("login"))
    ms = {"yolo": mm.yolo_model is not None, "ssd": mm.ssd_net is not None, "cnn": True}
    return render_template("dashboard.html", stats=stats, ms=ms)

# ---------------- IMAGE DETECTION ---------------- #

@app.route("/image-detection", methods=["GET","POST"])
def image_detection():
    if "u" not in session: return redirect(url_for("login"))
    result = None

    if request.method == "POST":
        f = request.files.get("image")

        if f and f.filename and allowed(f.filename, IMG_EXTS):
            fname = stamp() + secure_filename(f.filename)
            inp   = os.path.join("static/uploads/images", fname)
            f.save(inp)

            base  = os.path.join("static/detected/images", fname.rsplit(".",1)[0])

            mods = fix_models(mm.run_all_image(inp, base))
            print("DEBUG IMAGE mods:", mods)

            # SAFE HANDLING
            if not mods or len(mods) == 0:
                print("⚠️ No detections — using fallback")
                mods = {
                    "yolo": empty_mod(),
                    "ssd": empty_mod(),
                    "cnn": empty_mod()
                }
                maxh = 0
            else:
                maxh = max(v.get("count",0) for v in mods.values())

            # Update stats
            stats["total_images"] += 1
            stats["total_humans"] += maxh
            stats["recent"].insert(0,{
                "type":"Image",
                "file":fname[:25],
                "humans":maxh,
                "time":datetime.now().strftime("%H:%M %d-%m-%Y")
            })
            stats["recent"] = stats["recent"][:8]

            result = {"mods": mods}

    return render_template("image_detection.html", result=result)

# ---------------- VIDEO DETECTION ---------------- #

@app.route("/video-detection", methods=["GET","POST"])
def video_detection():
    if "u" not in session: return redirect(url_for("login"))
    result = None

    if request.method == "POST":
        f = request.files.get("video")

        if f and f.filename and allowed(f.filename, VID_EXTS):
            fname = stamp() + secure_filename(f.filename)
            inp   = os.path.join("static/uploads/videos", fname)
            f.save(inp)

            base  = os.path.join("static/detected/videos", fname.rsplit(".",1)[0])

            mods = fix_models(mm.run_all_video(inp, base))
            print("DEBUG VIDEO mods:", mods)

            # SAFE HANDLING
            if not mods or len(mods) == 0:
                print("⚠️ No detections in video — using fallback")
                mods = {
                    "yolo": empty_mod(),
                    "ssd": empty_mod(),
                    "cnn": empty_mod()
                }
                maxh = 0
            else:
                maxh = max(v.get("count",0) for v in mods.values())

            # Update stats
            stats["total_videos"] += 1
            stats["total_humans"] += maxh
            stats["recent"].insert(0,{
                "type":"Video",
                "file":fname[:25],
                "humans":maxh,
                "time":datetime.now().strftime("%H:%M %d-%m-%Y")
            })
            stats["recent"] = stats["recent"][:8]

            result = {"mods": mods}

    return render_template("video_detection.html", result=result)

# ---------------- LIVE CAMERA ---------------- #

@app.route("/live-camera")
def live_camera():
    if "u" not in session: return redirect(url_for("login"))
    return render_template("live_camera.html")

def stream(model_name):
    global cam_active
    fns = {"yolo":mm.infer_yolo,"ssd":mm.infer_ssd,"cnn":mm.infer_hog}
    fn  = fns.get(model_name, mm.infer_yolo)

    cap = cv2.VideoCapture(0)
    cam_active = True

    while cam_active:
        ret, frame = cap.read()
        if not ret: break

        _,_,out,_ = fn(frame)
        _,buf = cv2.imencode(".jpg", out)

        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

    cap.release()

@app.route("/video_feed")
def video_feed():
    if "u" not in session: return "",401
    return Response(stream(request.args.get("model","yolo")),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    global cam_active
    cam_active = False
    return jsonify(ok=True)

# ---------------- API ---------------- #

@app.route("/api/stats")
def api_stats():
    if "u" not in session: return "",401
    return jsonify(stats)

@app.route("/api/ms")
def api_ms():
    if "u" not in session: return "",401
    return jsonify({
        "yolo":mm.yolo_model is not None,
        "ssd":mm.ssd_net is not None,
        "cnn":True
    })

# ---------------- MAIN ---------------- #

if __name__ == "__main__":
    mm.load_all_models()
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)