"""
DEMO SCRIPT
GENERATING YOLO DETECTIONS WITH COORDINATES FOR VIDEO INPUT

AN OUTPUT VIDEO IS SAVED AS .MP4

COORDINATES OF DETECTIONS ARE SAVED IN .TXT
ONE LINE: FRAME_ID, X, Y, W, H
(ALL VALUES NORMALIZED TO THE IMAGE SIZE)

YOLO DETECTION IS COMBINED WITH FOREGROUND DETECTION TO FIND OBJECTS.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from tqdm import tqdm


def load_model(model_path):
    return YOLO(str(model_path))


def prepare_video_io(video_path, output_video_path):
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out_writer = cv2.VideoWriter(
        str(output_video_path),
        fourcc,
        fps,
        (width, height)
    )

    return cap, out_writer, fps, width, height


def process_video(
    model,
    model_name,
    video_path,
    output_dir,
    class_names,
    save_coordinates,
    conf_thresh,
    iou_thresh,
    warmup_frames,
    img_size,
    foreground_pixel_ratio_threshold,
    nr_subjects,
    nr_frames,
    use_bg_detection=False
):
    output_dir.mkdir(parents=True, exist_ok=True)

    video_name = video_path.stem

    bg_label = "ON" if use_bg_detection else "OFF"

    output_save_name = f"{video_name.replace('_', '-')}_DETECTION_{model_name}_{str(conf_thresh).replace('.', '-')}_{nr_frames}-frames_bgDetection-{bg_label}"
    output_video_path = output_dir / f"{output_save_name}.mp4"

    print("\nOutput video will be saved as " + output_video_path.name)

    cap, out_writer, fps, width, height = prepare_video_io(video_path, output_video_path)

    backSub = None
    if use_bg_detection:
        backSub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False)

    txt_file = None
    
    if save_coordinates:
        txt_file = open(output_dir / f"{output_save_name}.txt", "w")
        txt_file.write("# frame x1 y1 x2 y2 conf class.\n")

    TEAL = (0, 128, 255)
    WHITE = (255, 255, 255)

    frame_idx = 0
    warmups = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total_frames)

    print("\nProcessing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        pbar.update(1)

        if use_bg_detection:
            fgmask = backSub.apply(frame)

            if warmups < warmup_frames:
                warmups += 1
                text = f"Warming background model {warmups}/{warmup_frames}"
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (5, 5), (5 + w + 10, 5 + h + 10), TEAL, -1)
                cv2.putText(frame, text, (10, 5 + h + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
                out_writer.write(frame)
                continue

        results = model.predict(
            frame,
            imgsz=img_size,
            conf=conf_thresh,
            iou=iou_thresh,
            verbose=False
        )
        r = results[0]

        boxes_data = []
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            class_ids = r.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, class_ids):
                boxes_data.append((int(x1), int(y1), int(x2), int(y2), float(conf), cid))

        if use_bg_detection:
            _, fg_bin = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, kernel)
            fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_DILATE, kernel)

        accepted = []

        for x1, y1, x2, y2, conf, cid in boxes_data:

            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(width - 1, x2), min(height - 1, y2)

            if not use_bg_detection:
                accepted.append((x1c, y1c, x2c, y2c, conf, cid))
                continue

            w, h = max(1, x2c - x1c), max(1, y2c - y1c)
            crop = fg_bin[y1c:y2c, x1c:x2c]
            if crop.size == 0:
                continue
            fg_ratio = cv2.countNonZero(crop) / float(w * h)
            if fg_ratio >= foreground_pixel_ratio_threshold:
                accepted.append((x1c, y1c, x2c, y2c, conf, cid))

        if accepted:
            accepted.sort(key=lambda x: x[4], reverse=True)
            if nr_subjects is not None:
                accepted = accepted[:nr_subjects]

        for x1, y1, x2, y2, conf, cid in accepted:
            cls_name = class_names.get(cid, f"class {cid}")
            label = f"{cls_name} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), TEAL, 3)
            (txt_w, txt_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - txt_h - 6),
                          (x1 + txt_w + 6, y1), TEAL, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)

            if txt_file:
                txt_file.write(
                    f"{frame_idx} {x1} {y1} {x2} {y2} {conf:.4f} {cls_name}\n"
                )

        out_writer.write(frame)

        if nr_frames is not None:
            if frame_idx >= nr_frames:
                print(f"{nr_frames} frames reached. Stopping.")
                break

    pbar.close()
    cap.release()
    out_writer.release()
    if txt_file:
        txt_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video_path", type=str, required=True, help="Path to the input video.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the YOLO model.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output folder.")

    parser.add_argument("--class_names", nargs="*", default=None, help="Class names of objects to detect (ordered by index in the model), default: None.")
    parser.add_argument("--save_coordinates", action="store_true", help="Save coordinates of detections. Add flag for True.")
    parser.add_argument("--nr_subjects", type=int, default=None, help="The maximum number of objects in one frame. Default: None, i.e., infinitely many.")
    parser.add_argument("--nr_frames", type=int, default=None, help="The maximum number of frames to process. Default: None, i.e., process all.")
    parser.add_argument("--use_bg_detection", action="store_true", help="Use background subtraction to filter YOLO detections. Add flag for True.")

    parser.add_argument("--conf_thresh", type=float, default=0.01, help="Minimum confidence level of detections. Default: 0.01.")
    parser.add_argument("--iou_thresh", type=float, default=0.25)
    parser.add_argument("--warmup_frames", type=int, default=30)
    parser.add_argument("--img_size", type=int, default=640)
    parser.add_argument("--foreground_pixel_ratio_thresh", type=float, default=0.05)

    args = parser.parse_args()

    class_names = (
        {i: name for i, name in enumerate(args.class_names)}
        if args.class_names else {}
    )

    print("\nLoading YOLO model...")
    model = load_model(Path(args.model_path))
    model_name = Path(args.model_path).parent.stem
    print("YOLO model loaded.")

    process_video(
        model=model,
        model_name=model_name,
        video_path=Path(args.video_path),
        output_dir=Path(args.output_dir),
        class_names=class_names,
        save_coordinates=args.save_coordinates,
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
        warmup_frames=args.warmup_frames,
        img_size=args.img_size,
        foreground_pixel_ratio_threshold=args.foreground_pixel_ratio_thresh,
        nr_subjects=args.nr_subjects,
        nr_frames=args.nr_frames,
        use_bg_detection=args.use_bg_detection
    )