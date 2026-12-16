"""Step 6: Production Textile Pinhole Inspection Web App (FastAPI + Side-by-Side Viewer).

Hardcoded inference profile (tuned for textile pinhole inspection):
  - Slicing Enabled: True
  - Slice Size:      2048 px
  - Slice Overlap:   50% (0.50)
  - Image Size:      1248 px
  - Confidence:      0.08
  - NMS IoU:         0.10

Accepts user-uploaded images (.jpg, .jpeg, .png, .webp, .heic, .dng) and renders
a side-by-side comparison of the original upload and model detections.
"""
from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import os
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import pillow_heif
import rawpy
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel
from ultralytics import YOLO
import uvicorn

pillow_heif.register_heif_opener()

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "pinhole_yolo11s" / "weights" / "best.pt"
MAX_SIDE = 2048
MAX_CACHE = 30

# Hardcoded inference settings
SLICE_ENABLED = True
SLICE_SIZE = 2048
SLICE_OVERLAP = 0.50
IMGSZ = 1248
CONF_THRESHOLD = 0.08
IOU_THRESHOLD = 0.10

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = YOLO(str(WEIGHTS))

app = FastAPI(title="Textile Pinhole Inspection")
IMAGE_CACHE: OrderedDict[str, dict] = OrderedDict()


def _cache_put(image_id: str, entry: dict) -> None:
    IMAGE_CACHE[image_id] = entry
    IMAGE_CACHE.move_to_end(image_id)
    while len(IMAGE_CACHE) > MAX_CACHE:
        IMAGE_CACHE.popitem(last=False)


def decode_upload(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, int, int]:
    ext = Path(filename).suffix.upper()
    if ext == ".DNG":
        with rawpy.imread(BytesIO(raw_bytes)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        im = ImageOps.exif_transpose(Image.open(BytesIO(raw_bytes))).convert("RGB")
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = bgr.shape[:2]
    scale = MAX_SIDE / max(orig_h, orig_w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (round(orig_w * scale), round(orig_h * scale)), interpolation=cv2.INTER_AREA)
    return bgr, orig_w, orig_h


def build_tiles(w: int, h: int, slice_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if not SLICE_ENABLED or slice_size <= 0 or (slice_size >= w and slice_size >= h):
        return [(0, 0, w, h)]
    step = max(64, int(round(slice_size * (1.0 - overlap))))

    def axis_starts(length: int) -> list[int]:
        if slice_size >= length:
            return [0]
        starts = list(range(0, max(1, length - slice_size + 1), step))
        last = length - slice_size
        if starts[-1] != last:
            starts.append(last)
        return starts

    xs = axis_starts(w)
    ys = axis_starts(h)
    return [(x, y, min(x + slice_size, w), min(y + slice_size, h)) for y in ys for x in xs]


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thr]
    return keep


class PredictReq(BaseModel):
    image_id: str
    slice_size: int = SLICE_SIZE
    slice_overlap: float = SLICE_OVERLAP


@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "uploaded": len(IMAGE_CACHE)}


@app.get("/api/uploads")
def list_uploads():
    items = []
    for image_id, entry in reversed(IMAGE_CACHE.items()):
        items.append(
            {
                "image_id": image_id,
                "name": entry["name"],
                "width": entry["w"],
                "height": entry["h"],
                "orig_width": entry["orig_w"],
                "orig_height": entry["orig_h"],
                "pred": entry.get("pred"),
            }
        )
    return {"uploads": items}


@app.post("/api/upload")
async def upload_image(request: Request):
    raw = await request.body()
    if not raw:
        raise HTTPException(400, "Empty upload")
    filename = request.headers.get("x-filename", "upload.jpg")
    try:
        bgr, orig_w, orig_h = decode_upload(raw, filename)
    except Exception as exc:
        raise HTTPException(400, f"Could not decode image '{filename}': {exc}") from exc
    h, w = bgr.shape[:2]
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise HTTPException(500, "Encode error")
    image_id = uuid.uuid4().hex[:12]
    _cache_put(
        image_id,
        {"jpeg": enc.tobytes(), "name": filename, "w": w, "h": h, "orig_w": orig_w, "orig_h": orig_h, "pred": None},
    )
    return {
        "image_id": image_id,
        "name": filename,
        "width": w,
        "height": h,
        "orig_width": orig_w,
        "orig_height": orig_h,
    }


@app.get("/api/image/{image_id}")
def get_image(image_id: str):
    entry = IMAGE_CACHE.get(image_id)
    if not entry:
        raise HTTPException(404, "Image expired or not found")
    return Response(content=entry["jpeg"], media_type="image/jpeg")


@app.post("/api/predict")
def predict(req: PredictReq):
    entry = IMAGE_CACHE.get(req.image_id)
    if not entry:
        raise HTTPException(404, "Image not found; please re-upload")

    bgr = cv2.imdecode(np.frombuffer(entry["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(500, "Failed to decode cached image")
    h, w = bgr.shape[:2]
    slice_size = max(256, min(4096, int(req.slice_size)))
    slice_overlap = max(0.0, min(0.85, float(req.slice_overlap)))
    tiles = build_tiles(w, h, slice_size, slice_overlap)

    t0 = time.perf_counter()
    all_boxes: list[list[float]] = []
    all_scores: list[float] = []
    all_classes: list[int] = []

    if len(tiles) == 1 and tiles[0] == (0, 0, w, h):
        res = MODEL.predict(
            bgr, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, agnostic_nms=True, device=DEVICE, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for b, c, cl in zip(xyxy, confs, clss):
                all_boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])
                all_scores.append(float(c))
                all_classes.append(int(cl))
    else:
        crops = [bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles]
        batch_size = 8
        for i in range(0, len(crops), batch_size):
            chunk = crops[i : i + batch_size]
            chunk_tiles = tiles[i : i + batch_size]
            results = MODEL.predict(
                chunk, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, agnostic_nms=True, device=DEVICE, verbose=False
            )
            for res, (tx1, ty1, _, _) in zip(results, chunk_tiles):
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy()
                    for b, c, cl in zip(xyxy, confs, clss):
                        all_boxes.append([float(b[0] + tx1), float(b[1] + ty1), float(b[2] + tx1), float(b[3] + ty1)])
                        all_scores.append(float(c))
                        all_classes.append(int(cl))

    detections = []
    if all_boxes:
        boxes_np = np.asarray(all_boxes, dtype=np.float32)
        scores_np = np.asarray(all_scores, dtype=np.float32)
        classes_np = np.asarray(all_classes, dtype=np.int32)

        # Class-agnostic NMS across tiles so overlapping pinhole/stain picks the strongest class
        keep = nms_boxes(boxes_np, scores_np, IOU_THRESHOLD)

        # Suppress pinhole false-positives largely contained inside a detected stain box
        def _lbl(cid: int) -> str:
            return str(MODEL.names.get(cid, cid)) if isinstance(MODEL.names, dict) else str(MODEL.names[cid])

        stain_idxs = [k for k in keep if _lbl(int(classes_np[k])) == "stain"]
        if stain_idxs:
            filtered_keep: list[int] = []
            for k in keep:
                if _lbl(int(classes_np[k])) == "pinhole":
                    px1, py1, px2, py2 = boxes_np[k]
                    p_area = max(1.0, (px2 - px1) * (py2 - py1))
                    inside_stain = False
                    for sk in stain_idxs:
                        sx1, sy1, sx2, sy2 = boxes_np[sk]
                        inter = max(0.0, min(px2, sx2) - max(px1, sx1)) * max(0.0, min(py2, sy2) - max(py1, sy1))
                        if (inter / p_area) >= 0.50 and float(scores_np[sk]) >= float(scores_np[k]):
                            inside_stain = True
                            break
                    if inside_stain:
                        continue
                filtered_keep.append(k)
            keep = filtered_keep

        keep.sort(key=lambda k: float(scores_np[k]), reverse=True)
        for idx, k in enumerate(keep, start=1):
            x1, y1, x2, y2 = boxes_np[k].tolist()
            cls_id = int(classes_np[k])
            label = _lbl(cls_id)
            detections.append(
                {
                    "id": idx,
                    "label": label,
                    "conf": round(float(scores_np[k]), 4),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                    "w": round(x2 - x1, 1),
                    "h": round(y2 - y1, 1),
                }
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    result = {
        "detections": detections,
        "tiles": [list(t) for t in tiles],
        "num_tiles": len(tiles),
        "latency_ms": latency_ms,
        "device": DEVICE,
        "width": w,
        "height": h,
    }
    entry["pred"] = result
    return result


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Textile Pinhole Inspector</title>
<style>
  :root {
    --bg: #0b0f14;
    --panel: #121821;
    --panel-2: #17202c;
    --border: #243041;
    --text: #e6edf5;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --ok: #22c55e;
    --danger: #f43f5e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    height: 56px;
    padding: 0 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; letter-spacing: 0.2px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .header-right { display: flex; gap: 10px; align-items: center; }
  .pill {
    background: var(--panel-2);
    border: 1px solid var(--border);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .pill.live { color: var(--accent); border-color: rgba(56,189,248,.35); }
  .pill.busy { color: var(--warn); border-color: rgba(245,158,11,.45); }
  .pill.defect { color: #fb7185; border-color: rgba(244,63,94,.45); background: rgba(244,63,94,.12); font-weight: 600; }
  .pill.pass { color: #4ade80; border-color: rgba(34,197,94,.45); background: rgba(34,197,94,.12); font-weight: 600; }

  .btn {
    background: var(--accent);
    color: #06131f;
    border: none;
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
    transition: opacity .15s;
  }
  .btn:hover { opacity: .9; }
  .btn.secondary {
    background: #1f2a38;
    color: var(--text);
    border: 1px solid var(--border);
  }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 340px;
    min-height: 0;
  }

  .stage {
    position: relative;
    display: flex;
    flex-direction: column;
    background: radial-gradient(circle at center, #111824 0%, #090d12 100%);
    padding: 18px;
    min-height: 0;
    overflow: hidden;
  }

  .empty-wrap {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .empty-state {
    border: 2px dashed var(--border);
    border-radius: 14px;
    padding: 52px 60px;
    text-align: center;
    max-width: 520px;
    background: rgba(18,24,33,.72);
    transition: border-color .15s, background .15s;
    cursor: pointer;
  }
  .empty-state.dragover { border-color: var(--accent); background: rgba(56,189,248,.08); }
  .empty-state h2 { margin: 0 0 8px; font-size: 18px; font-weight: 600; }
  .empty-state p { margin: 0 0 18px; color: var(--muted); font-size: 13px; line-height: 1.55; }

  .compare-grid {
    flex: 1;
    display: none;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    min-height: 0;
  }
  .pane {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .pane-head {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--panel-2);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.4px;
    text-transform: uppercase;
    color: var(--muted);
    flex-shrink: 0;
  }
  .pane-body {
    position: relative;
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px;
    min-height: 0;
    background: #0a0e14;
  }
  .pane-body img, .pane-body canvas {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 6px;
    box-shadow: 0 10px 30px rgba(0,0,0,.45);
  }

  aside {
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }
  .card-title {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 11px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .stats-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
  }
  .stat {
    background: #0e141c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    text-align: center;
  }
  .stat .num { font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .stat .lbl { font-size: 10.5px; color: var(--muted); margin-top: 2px; }

  .upload-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 190px;
    overflow-y: auto;
  }
  .upload-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 10px;
    border-radius: 7px;
    background: #0e141c;
    border: 1px solid var(--border);
    cursor: pointer;
    font-size: 12.5px;
    transition: border-color .15s, background .15s;
  }
  .upload-item:hover { border-color: rgba(56,189,248,.5); }
  .upload-item.active { border-color: var(--accent); background: rgba(56,189,248,.10); }
  .upload-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 190px; }
  .upload-badge {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(244,63,94,.16);
    color: #fb7185;
    font-weight: 600;
    flex-shrink: 0;
  }
  .upload-badge.clean { background: rgba(34,197,94,.14); color: #4ade80; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th { text-align: left; color: var(--muted); font-weight: 500; padding: 5px 4px; border-bottom: 1px solid var(--border); }
  td { padding: 6px 4px; border-bottom: 1px solid rgba(36,48,65,.5); }
  .conf-chip {
    background: rgba(244,63,94,.16);
    color: #fb7185;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 600;
  }
  .conf-chip.stain {
    background: rgba(245,158,11,.18);
    color: #fbbf24;
  }
  .conf-control {
    background: #0e141c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    margin-bottom: 12px;
  }
  .conf-control-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .conf-control-head strong {
    color: var(--accent);
    font-variant-numeric: tabular-nums;
  }
  .conf-control input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
    margin: 0;
  }
  .muted-note { color: var(--muted); font-size: 12px; text-align: center; padding: 10px 0; }

  .loader-overlay {
    position: absolute;
    inset: 0;
    background: rgba(11, 15, 20, 0.72);
    backdrop-filter: blur(2px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 20;
  }
  .loader-overlay.show { display: flex; }
  .spinner {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    border: 3.5px solid rgba(56, 189, 248, 0.2);
    border-top-color: var(--accent);
    animation: spin 0.75s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="dot"></span>
    <span>Textile Pinhole Inspector</span>
  </div>
  <div class="header-right">
    <span id="verdictPill" class="pill" style="display:none;"></span>
    <button id="repredictBtn" class="btn secondary" style="display:none;" type="button">Re-predict</button>
    <button id="downloadBtn" class="btn secondary" style="display:none;" type="button">Download Prediction</button>
    <button id="headerUploadBtn" class="btn" type="button">Upload Image</button>
    <input id="fileInput" type="file" accept=".jpg,.jpeg,.png,.webp,.heic,.HEIC,.dng,.DNG,image/*" multiple hidden />
  </div>
</header>

<main>
  <section class="stage" id="dropStage">
    <div id="pageLoader" class="loader-overlay show"><div class="spinner"></div></div>
    <div id="emptyWrap" class="empty-wrap">
      <div id="emptyState" class="empty-state">
        <h2>Upload Fabric Image for Pinhole Inspection</h2>
        <p>Drag &amp; drop one or more fabric photos here, or click to browse.<br/>Supports <strong>JPG, PNG, WEBP, HEIC, and RAW DNG</strong>.<br/>Original image and model prediction will display side by side.</p>
        <button class="btn" id="browseEmptyBtn" type="button">Select Fabric Image</button>
      </div>
    </div>

    <div id="compareGrid" class="compare-grid">
      <div class="pane">
        <div class="pane-head">
          <span>Uploaded Image (Original)</span>
          <span id="origMeta" style="font-weight:500; text-transform:none;">—</span>
        </div>
        <div class="pane-body">
          <img id="origImg" alt="Uploaded fabric image" />
        </div>
      </div>
      <div class="pane">
        <div class="pane-head">
          <span>Model Prediction</span>
          <span id="predMeta" style="font-weight:500; text-transform:none;">—</span>
        </div>
        <div class="pane-body">
          <div id="predLoader" class="loader-overlay"><div class="spinner"></div></div>
          <canvas id="predCanvas"></canvas>
        </div>
      </div>
    </div>
  </section>

  <aside>
    <div class="card">
      <div class="card-title">
        <span>Uploaded Images</span>
        <span id="uploadCount">0</span>
      </div>
      <div id="uploadList" class="upload-list">
        <div class="muted-note">No images uploaded yet.</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Inspection Summary</span></div>
      <div class="stats-grid" style="margin-bottom:12px;">
        <div class="stat"><div class="num" id="statCount">—</div><div class="lbl">Defects Detected</div></div>
        <div class="stat"><div class="num" id="statLatency">—</div><div class="lbl">Inference Time</div></div>
      </div>
      <div class="conf-control">
        <div class="conf-control-head">
          <span>Confidence Threshold</span>
          <strong id="confVal">8%</strong>
        </div>
        <input id="confSlider" type="range" min="0.08" max="0.95" step="0.01" value="0.08" />
      </div>
      <div class="conf-control">
        <div class="conf-control-head">
          <span>Slicing Window</span>
          <strong id="sliceSizeVal">2048 px</strong>
        </div>
        <input id="sliceSizeSlider" type="range" min="512" max="2048" step="128" value="2048" />
      </div>
      <div class="conf-control">
        <div class="conf-control-head">
          <span>SAHI Overlap</span>
          <strong id="sahiOverlapVal">50%</strong>
        </div>
        <input id="sahiOverlapSlider" type="range" min="0" max="0.75" step="0.05" value="0.50" />
      </div>
      <div id="detTableWrap">
        <div class="muted-note">Upload a fabric image to view detections.</div>
      </div>
    </div>
  </aside>
</main>

<script>
const el = id => document.getElementById(id);
const predCanvas = el('predCanvas');
const ctx = predCanvas.getContext('2d');
const origImg = el('origImg');

// Session-only list of user-uploaded images
const uploadedItems = [];
let activeId = null;
let confThreshold = 0.08;
let sliceSize = 2048;
let sliceOverlap = 0.50;

function getFilteredDetections(pred) {
  if (!pred || !pred.detections) return [];
  return pred.detections
    .filter(d => d.conf >= confThreshold)
    .map((d, idx) => ({ ...d, id: idx + 1 }));
}

function setStatus(text, busy = false) {
  const p = el('statusPill');
  if (!p) return;
  p.textContent = text;
  p.className = 'pill ' + (busy ? 'busy' : 'live');
}

function drawPrediction(imgEl, pred) {
  const w = imgEl.naturalWidth;
  const h = imgEl.naturalHeight;
  predCanvas.width = w;
  predCanvas.height = h;
  ctx.drawImage(imgEl, 0, 0, w, h);

  if (!pred) return;

  // Slice grid overlay when tiled into >1 slice
  if (pred.tiles && pred.tiles.length > 1) {
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = Math.max(2, Math.round(Math.max(w, h) / 700));
    ctx.setLineDash([12, 8]);
    for (const [tx1, ty1, tx2, ty2] of pred.tiles) {
      ctx.strokeRect(tx1, ty1, tx2 - tx1, ty2 - ty1);
    }
    ctx.restore();
  }

  const lw = Math.max(3, Math.round(Math.max(w, h) / 420));
  const fontSize = Math.max(18, Math.round(Math.max(w, h) / 55));
  ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;

  const dets = getFilteredDetections(pred);
  for (const d of dets) {
    const bw = d.x2 - d.x1;
    const bh = d.y2 - d.y1;
    const isStain = d.label === 'stain';
    const strokeCol = isStain ? '#f59e0b' : '#f43f5e';
    const fillCol = isStain ? 'rgba(245, 158, 11, 0.16)' : 'rgba(244, 63, 94, 0.14)';
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = lw;
    ctx.strokeRect(d.x1, d.y1, bw, bh);
    ctx.fillStyle = fillCol;
    ctx.fillRect(d.x1, d.y1, bw, bh);

    const tag = `#${d.id} ${d.label} ${(d.conf * 100).toFixed(1)}%`;
    const tm = ctx.measureText(tag);
    const padX = 8, padY = 5;
    const boxH = fontSize + padY * 2;
    const boxY = Math.max(0, d.y1 - boxH - 2);
    ctx.fillStyle = strokeCol;
    ctx.fillRect(d.x1, boxY, tm.width + padX * 2, boxH);
    ctx.fillStyle = isStain ? '#0b0f14' : '#ffffff';
    ctx.fillText(tag, d.x1 + padX, boxY + fontSize + padY - 3);
  }
}

function renderTable(dets) {
  const wrap = el('detTableWrap');
  if (!dets || dets.length === 0) {
    wrap.innerHTML = '<div class="muted-note">No defects detected.</div>';
    return;
  }
  const rows = dets.map(d => {
    const chipCls = d.label === 'stain' ? 'conf-chip stain' : 'conf-chip';
    return `
    <tr>
      <td>#${d.id}</td>
      <td><span class="${chipCls}">${d.label}</span></td>
      <td>${(d.conf * 100).toFixed(1)}%</td>
      <td>${Math.round(d.w)}×${Math.round(d.h)}</td>
    </tr>
  `;
  }).join('');
  wrap.innerHTML = `
    <table>
      <thead><tr><th>ID</th><th>Type</th><th>Conf</th><th>Box px</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function summarizeCounts(dets) {
  if (!dets || dets.length === 0) return '0 defects';
  const counts = {};
  for (const d of dets) counts[d.label] = (counts[d.label] || 0) + 1;
  return Object.entries(counts)
    .map(([lbl, c]) => `${c} ${lbl}${c === 1 ? '' : 's'}`)
    .join(', ');
}

function renderUploadList() {
  el('uploadCount').textContent = uploadedItems.length;
  const list = el('uploadList');
  if (uploadedItems.length === 0) {
    list.innerHTML = '<div class="muted-note">No images uploaded yet.</div>';
    return;
  }
  list.innerHTML = uploadedItems.map(item => {
    const count = item.pred ? getFilteredDetections(item.pred).length : '…';
    const cls = item.pred ? (count > 0 ? 'upload-badge' : 'upload-badge clean') : 'upload-badge clean';
    const label = item.pred ? (count === 1 ? '1 defect' : `${count} defects`) : 'running';
    return `
      <div class="upload-item ${item.image_id === activeId ? 'active' : ''}" data-id="${item.image_id}">
        <span class="upload-name" title="${item.name}">${item.name}</span>
        <span class="${cls}">${label}</span>
      </div>
    `;
  }).join('');
  list.querySelectorAll('.upload-item').forEach(node => {
    node.onclick = () => selectItem(node.dataset.id);
  });
}

function updateActiveSummary(item) {
  if (!item || !item.pred) return;
  const dets = getFilteredDetections(item.pred);
  const n = dets.length;
  el('statCount').textContent = n;
  el('statLatency').textContent = `${Math.round(item.pred.latency_ms)} ms`;
  el('predMeta').textContent = `${summarizeCounts(dets)} · ${Math.round(item.pred.latency_ms)} ms`;
  const vp = el('verdictPill');
  vp.style.display = 'inline-block';
  vp.className = 'pill ' + (n > 0 ? 'defect' : 'pass');
  vp.textContent = n > 0 ? `DEFECT FOUND (${n})` : 'PASS · NO DEFECT';
  renderTable(dets);
}

function showItem(item) {
  activeId = item.image_id;
  el('emptyWrap').style.display = 'none';
  el('compareGrid').style.display = 'grid';
  el('repredictBtn').style.display = 'inline-block';
  el('downloadBtn').style.display = 'inline-block';
  el('origMeta').textContent = `${item.name} · ${item.width}×${item.height}`;
  renderUploadList();

  origImg.onload = () => {
    drawPrediction(origImg, item.pred);
  };
  origImg.src = item.url;

  if (item.pred) {
    updateActiveSummary(item);
  } else {
    el('statCount').textContent = '…';
    el('statLatency').textContent = '…';
    el('predMeta').textContent = 'Running inference…';
  }
}

el('confSlider').addEventListener('input', e => {
  confThreshold = parseFloat(e.target.value);
  el('confVal').textContent = `${Math.round(confThreshold * 100)}%`;
  renderUploadList();
  const item = uploadedItems.find(x => x.image_id === activeId);
  if (item && item.pred) {
    if (origImg.complete && origImg.naturalWidth > 0) drawPrediction(origImg, item.pred);
    updateActiveSummary(item);
  }
});

el('sliceSizeSlider').addEventListener('input', e => {
  sliceSize = parseInt(e.target.value, 10);
  el('sliceSizeVal').textContent = `${sliceSize} px`;
});
el('sliceSizeSlider').addEventListener('change', () => {
  const item = uploadedItems.find(x => x.image_id === activeId);
  if (item) runPredictForItem(item);
});

el('sahiOverlapSlider').addEventListener('input', e => {
  sliceOverlap = parseFloat(e.target.value);
  el('sahiOverlapVal').textContent = `${Math.round(sliceOverlap * 100)}%`;
});
el('sahiOverlapSlider').addEventListener('change', () => {
  const item = uploadedItems.find(x => x.image_id === activeId);
  if (item) runPredictForItem(item);
});

function selectItem(id) {
  const item = uploadedItems.find(x => x.image_id === id);
  if (item) showItem(item);
}

async function runPredictForItem(item) {
  el('predMeta').textContent = 'Running inference…';
  el('repredictBtn').disabled = true;
  el('predLoader').classList.add('show');
  try {
    const prRes = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: item.image_id,
        slice_size: sliceSize,
        slice_overlap: sliceOverlap,
      }),
    });
    if (!prRes.ok) throw new Error(await prRes.text());
    item.pred = await prRes.json();
    if (activeId === item.image_id) showItem(item);
    else renderUploadList();
  } catch (err) {
    el('predMeta').textContent = 'Error: ' + err.message;
  } finally {
    el('predLoader').classList.remove('show');
    el('repredictBtn').disabled = false;
  }
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  for (const file of files) {
    el('pageLoader').classList.add('show');
    try {
      const upRes = await fetch('/api/upload', {
        method: 'POST',
        headers: { 'X-Filename': file.name },
        body: file,
      });
      if (!upRes.ok) throw new Error(await upRes.text());
      const meta = await upRes.json();
      const item = { ...meta, url: `/api/image/${meta.image_id}`, pred: null };
      uploadedItems.unshift(item);
      el('pageLoader').classList.remove('show');
      showItem(item);
      await runPredictForItem(item);
    } catch (err) {
      el('pageLoader').classList.remove('show');
      el('predMeta').textContent = 'Upload error: ' + err.message;
    }
  }
}

async function loadExistingUploads() {
  el('pageLoader').classList.add('show');
  try {
    const res = await fetch('/api/uploads');
    if (!res.ok) return;
    const data = await res.json();
    if (!data.uploads || !data.uploads.length) return;
    for (const u of data.uploads) {
      uploadedItems.push({ ...u, url: `/api/image/${u.image_id}` });
    }
    showItem(uploadedItems[0]);
  } catch (_) {
  } finally {
    el('pageLoader').classList.remove('show');
  }
}

el('repredictBtn').onclick = () => {
  const item = uploadedItems.find(x => x.image_id === activeId);
  if (item) runPredictForItem(item);
};

loadExistingUploads();

el('headerUploadBtn').onclick = () => el('fileInput').click();
el('browseEmptyBtn').onclick = () => el('fileInput').click();
el('fileInput').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };

const stage = el('dropStage');
['dragenter', 'dragover'].forEach(ev => stage.addEventListener(ev, e => {
  e.preventDefault();
  el('emptyState').classList.add('dragover');
}));
['dragleave', 'drop'].forEach(ev => stage.addEventListener(ev, e => {
  e.preventDefault();
  el('emptyState').classList.remove('dragover');
}));
stage.addEventListener('drop', e => {
  if (e.dataTransfer.files && e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
});

el('downloadBtn').onclick = () => {
  const item = uploadedItems.find(x => x.image_id === activeId);
  if (!item) return;
  const a = document.createElement('a');
  a.download = `pinhole_pred_${item.name.replace(/\.[^.]+$/, '')}.png`;
  a.href = predCanvas.toDataURL('image/png');
  a.click();
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(
        f"Loading YOLO11s pinhole detector on {DEVICE}: {WEIGHTS} "
        f"(slice={SLICE_ENABLED}/{SLICE_SIZE}px/{int(SLICE_OVERLAP*100)}%, "
        f"imgsz={IMGSZ}, conf={CONF_THRESHOLD}, iou={IOU_THRESHOLD})"
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
