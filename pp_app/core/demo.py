"""Step 3 (optional) - Render a demo video with YOLO detections.

Refactored from ``demo_yolo.py``. YOLO detections can be filtered with a
background-subtraction (foreground) mask. Optionally writes the coordinates
of accepted detections to a .txt file: ``frame x1 y1 x2 y2 conf class``
(pixel coordinates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .common import check_stop, model_display_name, resolve_model_path

TEAL = (0, 128, 255)
WHITE = (255, 255, 255)


@dataclass
class DemoConfig:
    video_path: str
    model: str
    output_dir: str
    class_names: list[str] = field(default_factory=list)  # empty = use names stored in the model
    save_coordinates: bool = False
    nr_subjects: int | None = None   # keep only the N most confident detections per frame
    nr_frames: int | None = None     # stop after N frames
    use_bg_detection: bool = False
    conf_thresh: float = 0.01
    iou_thresh: float = 0.25
    warmup_frames: int = 30
    img_size: int = 640
    foreground_pixel_ratio_thresh: float = 0.05


def run_demo(cfg: DemoConfig, log=print, progress=None, stop_event=None, preview=None) -> Path:
    """Process the video. ``preview(frame_bgr)`` is called now and then with an
    annotated frame. Returns the path of the output video."""
    import cv2
    from ultralytics import YOLO

    model_path = resolve_model_path(cfg.model)
    log(f"Loading YOLO model {model_path} ...")
    model = YOLO(str(model_path))
    model_name = model_display_name(model_path)

    if cfg.class_names:
        class_names = dict(enumerate(cfg.class_names))
    else:
        class_names = dict(getattr(model, "names", {}) or {})

    video_path = Path(cfg.video_path)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_label = "ON" if cfg.use_bg_detection else "OFF"
    frames_label = cfg.nr_frames if cfg.nr_frames else "all"
    save_name = (f"{video_path.stem.replace('_', '-')}_DETECTION_{model_name}_"
                 f"{str(cfg.conf_thresh).replace('.', '-')}_{frames_label}-frames_bgDetection-{bg_label}")
    out_video = out_dir / f"{save_name}.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if cfg.nr_frames:
        total = min(total, cfg.nr_frames) if total else cfg.nr_frames

    back_sub = None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if cfg.use_bg_detection:
        back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

    txt = None
    if cfg.save_coordinates:
        txt = open(out_dir / f"{save_name}.txt", "w", encoding="utf-8")
        txt.write("# frame x1 y1 x2 y2 conf class\n")

    log(f"Output video: {out_video}\nProcessing video...")
    frame_idx = 0
    warmups = 0
    try:
        while True:
            check_stop(stop_event)
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            fgmask = back_sub.apply(frame) if back_sub is not None else None
            if back_sub is not None and warmups < cfg.warmup_frames:
                warmups += 1
                text = f"Warming background model {warmups}/{cfg.warmup_frames}"
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (5, 5), (5 + w + 10, 5 + h + 10), TEAL, -1)
                cv2.putText(frame, text, (10, 5 + h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
            else:
                _annotate(cv2, model, cfg, frame, fgmask, kernel, width, height,
                          class_names, frame_idx, txt)

            writer.write(frame)
            if progress and (frame_idx % 10 == 0):
                progress(frame_idx, total)
            if preview and frame_idx % 5 == 0:
                preview(frame)
            if cfg.nr_frames and frame_idx >= cfg.nr_frames:
                log(f"{cfg.nr_frames} frames reached. Stopping.")
                break
    finally:
        cap.release()
        writer.release()
        if txt:
            txt.close()
    log(f"Done. {frame_idx} frames written to {out_video}")
    return out_video


def _annotate(cv2, model, cfg, frame, fgmask, kernel, width, height, class_names, frame_idx, txt):
    r = model.predict(frame, imgsz=cfg.img_size, conf=cfg.conf_thresh, iou=cfg.iou_thresh, verbose=False)[0]
    boxes = []
    if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cids = r.boxes.cls.cpu().numpy().astype(int)
        boxes = [(int(a), int(b), int(c), int(d), float(cf), int(ci))
                 for (a, b, c, d), cf, ci in zip(xyxy, confs, cids)]

    fg_bin = None
    if fgmask is not None:
        _, fg_bin = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, kernel)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_DILATE, kernel)

    accepted = []
    for x1, y1, x2, y2, conf, cid in boxes:
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(width - 1, x2), min(height - 1, y2)
        if fg_bin is None:
            accepted.append((x1c, y1c, x2c, y2c, conf, cid))
            continue
        crop = fg_bin[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            continue
        ratio = cv2.countNonZero(crop) / float(max(1, x2c - x1c) * max(1, y2c - y1c))
        if ratio >= cfg.foreground_pixel_ratio_thresh:
            accepted.append((x1c, y1c, x2c, y2c, conf, cid))

    accepted.sort(key=lambda b: b[4], reverse=True)
    if cfg.nr_subjects:
        accepted = accepted[:cfg.nr_subjects]

    for x1, y1, x2, y2, conf, cid in accepted:
        cls_name = class_names.get(cid, f"class {cid}")
        label = f"{cls_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), TEAL, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), TEAL, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        if txt:
            txt.write(f"{frame_idx} {x1} {y1} {x2} {y2} {conf:.4f} {cls_name}\n")
