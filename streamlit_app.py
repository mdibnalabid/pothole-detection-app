"""Pothole Detection & Counting: the Milestone 6 web app, Streamlit version (for Streamlit Community Cloud).

It runs the model chosen in Milestone 5 exactly like the Gradio app of 06_working_app.ipynb: the same detector.py,
the same weights (model/) and the same settings (model/config.json, written from configs/deployment_model.json).

Run it on your own computer:   streamlit run streamlit_app.py
"""
import ctypes
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# Ultralytics keeps its settings file in a folder that must be writable; the temp folder always is
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from detector import MAX_DET, PotholeDetector, read_image

HERE = Path(__file__).parent
MODEL_DIR = HERE / "model"
EXAMPLES_DIR = HERE / "examples"
ULTRALYTICS_VERSION = "8.4.216"   # the version used in every notebook of the project
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
BOX_RGB = (255, 0, 255)           # predictions in magenta, as in every figure of Milestones 4-6
DISPLAY_MAX = 1600                # longest side of a picture shown in the browser (the model always sees the full photo)
GALLERY_MAX = 640                 # longest side of the batch thumbnails
MAX_BATCH = 50                    # photos per batch, so the free server stays responsive

st.set_page_config(page_title="Pothole detector", page_icon="🚧", layout="wide")


# ---------------------------------------------------------------- loading the model (once per server start)
def secret(name):
    # A Streamlit secret (app settings on Community Cloud) or an environment variable; None if neither exists
    try:
        value = st.secrets.get(name)
    except Exception:          # no secrets file, e.g. on your own computer
        value = None
    return value or os.environ.get(name)


def ensure_weights(info):
    # The weights must be in model/. A file over GitHub's 100 MB limit (Faster R-CNN, ~165 MB) can instead be attached
    # to a GitHub release; set its download link as the secret WEIGHTS_URL and the app downloads it on first start.
    path = MODEL_DIR / info["weights_file"]
    if path.exists() and path.stat().st_size > 1_000_000:    # a Git LFS pointer file is only ~130 bytes
        return path
    url = secret("WEIGHTS_URL") or info.get("weights_url")
    if not url:
        state = "is only a Git LFS pointer" if path.exists() else "is missing"
        raise RuntimeError(f"model/{info['weights_file']} {state}. Commit the weights file to the repository, or "
                           "attach it to a GitHub release and set its link as the secret WEIGHTS_URL (see README).")
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(path)
    return path


def ensure_ultralytics():
    # Ultralytics asks for the desktop build of OpenCV (opencv-python), which needs screen libraries that a cloud
    # server does not have ("ImportError: libGL.so.1"). requirements.txt therefore installs the server build
    # (opencv-python-headless) and all other dependencies of Ultralytics, and Ultralytics itself is installed here,
    # without its dependencies. On a computer that already has Ultralytics, nothing happens.
    if importlib.util.find_spec("ultralytics") is not None:
        return
    target = Path(tempfile.gettempdir()) / f"ultralytics-{ULTRALYTICS_VERSION}"
    if not (target / "ultralytics").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target),
                        f"ultralytics=={ULTRALYTICS_VERSION}"], check=True)
    sys.path.insert(0, str(target))
    importlib.invalidate_caches()


def trim_memory():
    # Give freed memory back to the system (Linux). Keeps the app well inside the free server's memory limit.
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):          # not Linux: nothing to do
        pass


@st.cache_resource(show_spinner="Loading the pothole model (the first visit after a restart takes a moment)…")
def load_detector():
    info = json.loads((MODEL_DIR / "config.json").read_text())
    ensure_weights(info)
    if info["cfg"]["family"] == "ultralytics":
        ensure_ultralytics()
    torch.set_num_threads(2)                   # Community Cloud gives an app at most 2 CPU cores
    detector = PotholeDetector(MODEL_DIR, device="cpu")
    detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))   # warm-up, so the first real photo is not slow
    trim_memory()
    return detector


def decode(data, suffix):
    # detector.read_image() reads a file with cv2.imread: the same decoding (and EXIF rotation) as the evaluation
    with tempfile.NamedTemporaryFile(suffix=suffix.lower() or ".jpg", delete=False) as f:
        f.write(data)
    try:
        return read_image(f.name)
    finally:
        os.remove(f.name)


@st.cache_data(max_entries=300, show_spinner=False)
def predict(data, suffix, nms_iou):
    # Every box >= 0.001 confidence, as Milestone 5 scored them. Cached per photo and NMS IoU, so moving the
    # confidence slider only re-counts: the model runs again only for a new photo or a new NMS IoU.
    result = load_detector().predict(decode(data, suffix), nms_iou)
    trim_memory()
    return result


# ---------------------------------------------------------------- drawing, counting, tables (as in app.py)
def shrink(img, longest):
    scale = min(1.0, longest / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def draw(img_bgr, boxes, scores, longest=DISPLAY_MAX):
    # The photo with each counted pothole boxed and numbered (1 = most confident) and the count in the corner
    out, scale = shrink(img_bgr, longest)
    out = np.ascontiguousarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    size = max(out.shape[:2])
    line = max(2, round(0.004 * size))
    font, font_scale, text_w = cv2.FONT_HERSHEY_SIMPLEX, max(0.45, size / 1500), max(1, round(size / 900))
    pad = max(2, round(size / 400))
    rects = [tuple(int(round(v * scale)) for v in b) for b in boxes]
    for x1, y1, x2, y2 in rects:
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_RGB, line)
    for i, ((x1, y1, _, _), s) in enumerate(zip(rects, scores), start=1):     # labels on top of all boxes
        label = f"{i}  {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, text_w)
        top = y1 - th - 2 * pad if y1 - th - 2 * pad >= 0 else y1
        cv2.rectangle(out, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), BOX_RGB, -1)
        cv2.putText(out, label, (x1 + pad, top + th + pad), font, font_scale, (255, 255, 255), text_w, cv2.LINE_AA)
    banner, fs = f"Potholes: {len(rects)}", font_scale * 1.4
    (tw, th), base = cv2.getTextSize(banner, font, fs, text_w + 1)
    bottom = out.shape[0]
    cv2.rectangle(out, (0, bottom - th - base - 4 * pad), (tw + 4 * pad, bottom), (20, 20, 20), -1)
    cv2.putText(out, banner, (2 * pad, bottom - base - 2 * pad), font, fs, (255, 255, 255), text_w + 1, cv2.LINE_AA)
    return out


def covered_share(boxes, width, height):
    # Share of the photo inside at least one pothole box (overlaps counted once)
    if len(boxes) == 0:
        return 0.0
    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in np.round(boxes).astype(int):
        mask[y1:y2, x1:x2] = True
    return float(mask.mean())


def detections_table(boxes, scores, width, height):
    rows = [{"#": i, "confidence": round(float(s), 3), "x1": int(round(b[0])), "y1": int(round(b[1])),
             "x2": int(round(b[2])), "y2": int(round(b[3])), "width px": int(round(b[2] - b[0])),
             "height px": int(round(b[3] - b[1])),
             "box area (% of photo)": round(100 * (b[2] - b[0]) * (b[3] - b[1]) / (width * height), 2)}
            for i, (b, s) in enumerate(zip(boxes, scores), start=1)]
    return pd.DataFrame(rows, columns=["#", "confidence", "x1", "y1", "x2", "y2", "width px", "height px",
                                       "box area (% of photo)"])


def make_result(img_bgr, boxes, scores, model_ms, conf, longest=DISPLAY_MAX):
    # The Milestone 4-5 counting rule: a pothole counts if its confidence is at least the threshold
    keep = scores >= conf
    boxes, scores = boxes[keep], scores[keep]
    h, w = img_bgr.shape[:2]
    return {"image": draw(img_bgr, boxes, scores, longest), "count": len(boxes), "scores": scores,
            "table": detections_table(boxes, scores, w, h), "covered_pct": 100 * covered_share(boxes, w, h),
            "width": w, "height": h, "model_ms": model_ms}


def jpeg_bytes(img_rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


# ---------------------------------------------------------------- the page
try:
    detector = load_detector()
except Exception as error:                 # show the reason on the page instead of a bare traceback
    st.error(f"The model could not be loaded: {error}")
    st.stop()

info = detector.info
metrics = info.get("test_metrics") or {}
thr = round(detector.conf_threshold, 3)
st.session_state.setdefault("conf", thr)
st.session_state.setdefault("nms", float(detector.nms_iou) if detector.uses_nms else 0.5)


def reset_settings():
    st.session_state.conf = thr
    st.session_state.nms = float(detector.nms_iou) if detector.uses_nms else 0.5


with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.001, 0.99, step=0.001, format="%.3f", key="conf",
                     help=f"A box is counted if its confidence is at least this. {thr:.3f} = best F1 on the "
                          "validation split.")
    if detector.uses_nms:
        nms = st.slider("NMS IoU", 0.30, 0.90, step=0.05, format="%.2f", key="nms",
                        help=f"Overlapping boxes above this IoU are merged. {detector.nms_iou} = chosen on validation.")
        nms_key = round(float(nms), 3)
    else:
        nms, nms_key = None, None
        st.caption("NMS IoU: not used (RT-DETR needs no NMS).")
    st.button("Reset to validated settings", on_click=reset_settings, width="stretch")
    st.divider()
    st.markdown(f"**Model:** {info.get('model')}  \n**Version:** {info.get('version')}")
    if metrics:
        st.markdown(f"**Test split (05b):** F1 {metrics['f1']:.3f} · mAP (IoU 0.5) {metrics['mAP50']:.3f} · "
                    f"count MAE {metrics['count_MAE']:.2f}")
    st.caption("Runs on the server's CPU.")

st.title("🚧 Pothole Detection & Counting")
st.markdown(f"Upload a road photo: the app boxes every pothole it finds and counts them. Model: "
            f"**{info.get('model')}**, chosen in Milestone 5 of our Computer Vision course project "
            "(Daffodil International University).")
if info.get("quick_test"):
    st.warning("**QUICK-TEST model: the detections are NOT meaningful.** Rebuild the app from the real Milestone 4-6 "
               "runs.")

tab_one, tab_many, tab_about = st.tabs(["📷 One photo", "🗂️ Many photos", "📊 About the model"])

# ----- one photo
with tab_one:
    examples = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES)
    source = st.radio("Photo", ["Upload a photo", "Use an example"] if examples else ["Upload a photo"],
                      horizontal=True, label_visibility="collapsed")
    data = name = None
    if source == "Upload a photo":
        upload = st.file_uploader("Road photo (on a phone you can also take a picture)", type=IMAGE_TYPES, key="one")
        if upload is not None:
            data, name = upload.getvalue(), upload.name
    else:
        example = st.selectbox("Example photo (test split)", examples, format_func=lambda p: p.name)
        data, name = example.read_bytes(), example.name

    if data is None:
        st.info("Upload a road photo, or choose **Use an example**.")
    else:
        suffix = Path(name).suffix
        try:
            boxes, scores, ms = predict(data, suffix, nms_key)
            img = decode(data, suffix)
        except ValueError as error:
            st.error(str(error))
        else:
            res = make_result(img, boxes, scores, ms, conf)
            n = res["count"]
            left, right = st.columns(2)
            left.image(cv2.cvtColor(shrink(img, DISPLAY_MAX)[0], cv2.COLOR_BGR2RGB),
                       caption=f"{name} ({res['width']}×{res['height']} px)", width="stretch")
            right.image(res["image"], caption="Detected potholes (label = rank and confidence)", width="stretch")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Potholes counted", n)
            m2.metric("Highest confidence", f"{res['scores'][0]:.2f}" if n else "–")
            m3.metric("Boxes cover", f"{res['covered_pct']:.1f}% of photo")
            m4.metric("Model time (CPU)", f"{res['model_ms']:.0f} ms")
            if n == 0:
                st.info("No box reaches this confidence. Lower the threshold in the sidebar to see weaker detections.")
            elif n >= MAX_DET:
                st.warning(f"The model reports at most {MAX_DET} boxes per photo, so the count stops at {MAX_DET}.")
            st.dataframe(res["table"], hide_index=True)
            st.download_button("Download the result image", jpeg_bytes(res["image"]),
                               file_name=f"{Path(name).stem}_potholes.jpg", mime="image/jpeg", on_click="ignore")

# ----- many photos
with tab_many:
    files = st.file_uploader(f"Road photos (up to {MAX_BATCH})", type=IMAGE_TYPES, accept_multiple_files=True,
                             key="many")
    if not files:
        st.info("Add several road photos, then press **Count potholes in all photos**. You get a count per photo and "
                "two CSV files to download.")
    else:
        if len(files) > MAX_BATCH:
            st.warning(f"Only the first {MAX_BATCH} photos are analysed.")
            files = files[:MAX_BATCH]
        batch_id = tuple((f.name, f.size) for f in files)
        if st.button("Count potholes in all photos", type="primary"):
            st.session_state.batch_id = batch_id
        if st.session_state.get("batch_id") == batch_id:
            bar = st.progress(0.0)
            rows, detections, thumbs = [], [], []
            for i, f in enumerate(files):
                bar.progress(i / len(files), text=f"Photo {i + 1} of {len(files)}: {f.name}")
                data, suffix = f.getvalue(), Path(f.name).suffix
                try:
                    boxes, scores, ms = predict(data, suffix, nms_key)
                    img = decode(data, suffix)
                except ValueError as error:
                    rows.append({"photo": f.name, "potholes": None, "highest confidence": None,
                                 "covered (% of photo)": None, "model ms": None, "note": str(error)})
                    continue
                res = make_result(img, boxes, scores, ms, conf, longest=GALLERY_MAX)
                n = res["count"]
                rows.append({"photo": f.name, "potholes": n,
                             "highest confidence": round(float(res["scores"][0]), 3) if n else None,
                             "covered (% of photo)": round(res["covered_pct"], 1), "model ms": round(ms), "note": ""})
                table = res["table"]
                table.insert(0, "photo", f.name)
                detections.append(table)
                thumbs.append((res["image"], f"{f.name}: {n} pothole{'s' if n != 1 else ''}"))
            bar.empty()
            report = pd.DataFrame(rows)
            counted = report["potholes"].dropna()
            all_detections = (pd.concat(detections, ignore_index=True) if detections
                              else detections_table([], [], 1, 1).assign(photo=[]))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Potholes in all photos", int(counted.sum()))
            m2.metric("Photos analysed", len(counted))
            m3.metric("Average per photo", f"{counted.mean():.1f}" if len(counted) else "–")
            m4.metric("Photos with a pothole", int((counted > 0).sum()))
            st.dataframe(report, hide_index=True)
            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button("Counts per photo (CSV)", report.to_csv(index=False).encode(),
                               file_name="pothole_counts_per_photo.csv", mime="text/csv", on_click="ignore")
            d2.download_button("All detections (CSV)", all_detections.to_csv(index=False).encode(),
                               file_name="pothole_detections.csv", mime="text/csv", on_click="ignore")
            st.caption(f"Confidence ≥ {conf:.3f}" + (f" · NMS IoU {nms:.2f}" if detector.uses_nms else "") +
                       ". Change the settings in the sidebar and the counts update.")
            columns = st.columns(4)
            for i, (image, caption) in enumerate(thumbs):
                columns[i % 4].image(image, caption=caption, width="stretch")

# ----- about the model (numbers measured in 05b_test_evaluation.ipynb, stored in model/config.json)
with tab_about:
    st.subheader(info.get("model", "Pothole detector"))
    nms_text = f"{detector.nms_iou}" if detector.uses_nms else "not used (RT-DETR needs no NMS)"
    st.markdown(f"**Version:** {info.get('version', '')} · **input size:** {detector.input_size} px · "
                f"**parameters:** {detector.parameters / 1e6:.1f} M · **confidence threshold:** {thr:.3f} · "
                f"**NMS IoU:** {nms_text}")
    if metrics:
        st.markdown(f"The threshold and NMS IoU were chosen on the validation split. These numbers were measured once "
                    f"on the untouched test split ({metrics.get('images', '?')} photos, "
                    f"{metrics.get('potholes', '?')} potholes) in `05b_test_evaluation.ipynb`.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F1", f"{metrics['f1']:.3f}")
        c2.metric("mAP (IoU 0.5)", f"{metrics['mAP50']:.3f}")
        c3.metric("mAP (IoU 0.5:0.95)", f"{metrics['mAP50_95']:.3f}")
        c4.metric("Count MAE", f"{metrics['count_MAE']:.2f}", help="Average counting error, potholes per photo")
        labels = [("Precision", "precision", "{:.3f}"), ("Recall", "recall", "{:.3f}"), ("F1", "f1", "{:.3f}"),
                  ("mAP (IoU 0.5)", "mAP50", "{:.3f}"), ("mAP (IoU 0.5:0.95), main COCO metric", "mAP50_95", "{:.3f}"),
                  ("Count MAE (potholes per photo)", "count_MAE", "{:.2f}"), ("Count RMSE", "count_RMSE", "{:.2f}"),
                  ("Photos counted exactly (%)", "count_exact_pct", "{:.1f}")]
        table = [{"test-split result": label, "value": fmt.format(metrics[key])}
                 for label, key, fmt in labels if metrics.get(key) is not None]
        for s in (info.get("speed_gpu"), info.get("speed_cpu")):
            if s:
                table.append({"test-split result": f"Speed on {s['device']}",
                              "value": f"{s['ms_per_image']:.1f} ms per photo ({s['fps']:.1f} FPS)"})
        st.dataframe(pd.DataFrame(table), hide_index=True)
    st.markdown("""
**How it counts:** every box with confidence at or above the threshold is one pothole. A detection is correct when it
overlaps a real pothole by IoU ≥ 0.5.

**Limits:** trained on one public dataset (Roboflow public Pothole dataset by Atikur Rahman Chitholian, ODbL v1.0) in
which every photo contains potholes, so false alarms on pothole-free roads were not measured. Box area is a share of the
photo, not a physical size: it depends on how far the camera is from the pothole. This free server has no GPU, so each
photo takes longer than on the T4 used in the notebooks.
""")

st.divider()
st.caption("Computer Vision course project, Daffodil International University. Team: Raiyan Jahan, Md. Shihab Ar Rafi, "
           "Mahmudul Hasan, Md. Ibna Labid, Md. Riad Hasan. Data: Roboflow public Pothole dataset (ODbL v1.0).")
