"""Step 4 - Live place-preference experiment.

Refactored from ``select_ROI_place_preference.py``:

* A camera (or a video file, useful for testing) is read frame by frame.
* The animal is located with the fine-tuned YOLO model (every
  ``detect_interval`` frames, or when motion is detected while not tracking)
  and followed in between with an OpenCV tracker.
* Up to 7 zones (ROIs) are defined beforehand. Whenever the animal's centre
  is in a zone, that zone's sound is played; outside all zones: silence.

Stimulus modes
--------------
``adaptive`` (original behaviour)
    Every zone plays an amplitude-modulated 440 Hz tone. Every
    ``round_duration_s`` seconds the time spent in each zone is reported to a
    Bayesian optimiser (scikit-optimize, Gaussian process) which proposes new
    (modulation frequency, depth) pairs for the zones; a short white-noise
    burst marks the change.
``files``
    Each zone plays an audio file chosen by the user.

Outputs (in ``<output dir>``)::

    videos/<subject>_<stamp>.mp4               annotated video
    results/<subject>_<stamp>_zones.json       zone rectangles + settings
    results/<subject>_<stamp>_visits.csv       every zone entry/exit
    results/<subject>_<stamp>_summary.csv      total time per zone
    results/<subject>_<stamp>_rounds.csv       (adaptive) time per zone per round
    results/opt_<subject>_<stamp>.csv          (adaptive) optimiser trials, as in the original
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .audio import FileEngine, ToneEngine
from .common import model_display_name, resolve_model_path, validate_subject_id

MAX_ZONES = 7


@dataclass
class ExperimentConfig:
    subject_id: str                          # e.g. m_tab_01
    model: str
    source: str = "0"                        # camera index ("0", "1", ...) or video file path
    rois: list = field(default_factory=list)  # [(x, y, w, h), ...] in frame pixels
    output_dir: str = "outputs"
    timeout_s: float = 308
    detect_interval: int = 10
    img_size: int = 512
    use_gpu: bool = True
    record_video: bool = True
    stimulus_mode: str = "adaptive"          # "adaptive" or "files"
    # adaptive mode
    round_duration_s: float = 30
    carrier_freq: float = 440.0
    fmod_min: float = 2.0
    fmod_max: float = 200.0
    depth_min: float = 0.0
    depth_max: float = 1.0
    n_initial_points: int = 4
    noise_burst_s: float = 1.0
    # files mode
    audio_files: dict = field(default_factory=dict)  # {zone number (1-7): path}
    loop_audio: bool = True
    volume: float = 1.0


# --------------------------------------------------------------------------- video helpers

def open_source(source: str):
    import cv2
    src = source.strip()
    cap = cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source '{source}'. "
                           "Check the camera index / file path (and camera permissions on macOS).")
    return cap


def grab_frame(source: str):
    """Return one frame from the source (used to draw the zones)."""
    cap = open_source(source)
    try:
        frame = None
        # Cameras often deliver a few dark frames while auto-exposure settles.
        for _ in range(10 if source.strip().isdigit() else 1):
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise RuntimeError("The video source did not deliver a frame.")
        return frame
    finally:
        cap.release()


def create_tracker():
    """KCF as in the original (needs opencv-contrib); falls back to CSRT/MIL."""
    import cv2
    for name in ("TrackerKCF_create", "TrackerCSRT_create"):
        for mod in (cv2, getattr(cv2, "legacy", None)):
            factory = getattr(mod, name, None) if mod is not None else None
            if factory is not None:
                return factory()
    return cv2.TrackerMIL_create()


def zone_at(rois, point) -> int:
    """1-based number of the first zone containing ``point``; 0 = none."""
    px, py = point
    for i, (x, y, w, h) in enumerate(rois, 1):
        if x <= px <= x + w and y <= py <= y + h:
            return i
    return 0


def make_optimizer(fmod_min=2.0, fmod_max=200.0, depth_min=0.0, depth_max=1.0, n_initial_points=4):
    """Bayesian optimiser over (modulation frequency, depth), Gaussian-process based.

    Equivalent to ``Optimizer(SPACE, base_estimator="GP", n_initial_points=4)`` in
    the original script. The GP is built here rather than via the "GP" shortcut
    because scikit-optimize 0.10.2 (no longer maintained) passes ``n_jobs`` to
    the GP, which newer scikit-learn versions reject."""
    try:
        import numpy as np
        from skopt import Optimizer
        from skopt.space import Real
        from skopt.utils import cook_estimator
    except ImportError as exc:
        raise RuntimeError("The adaptive-tone mode needs the package scikit-optimize, which is not "
                           "installed.\nInstall it with:  python -m pip install scikit-optimize") from exc
    dims = [Real(fmod_min, fmod_max, name="f_mod"), Real(depth_min, depth_max, name="mod_depth")]
    gp = cook_estimator("GP", space=dims, random_state=int(np.random.randint(0, 2**31 - 1)))
    return Optimizer(dims, base_estimator=gp, n_initial_points=n_initial_points)


# --------------------------------------------------------------------------- session

class ExperimentSession:
    def __init__(self, cfg: ExperimentConfig, log=print, preview=None, status=None, stop_event=None):
        self.cfg = cfg
        self.log = log
        self.preview = preview or (lambda frame: None)
        self.status = status or (lambda text: None)
        self.stop_event = stop_event

    # ---- setup
    def _validate(self):
        c = self.cfg
        self.sex, self.person, self.session = validate_subject_id(c.subject_id)
        if not c.rois:
            raise ValueError("No zones defined. Grab a frame and draw the zones first.")
        if len(c.rois) > MAX_ZONES:
            raise ValueError(f"At most {MAX_ZONES} zones are supported.")
        if c.stimulus_mode not in ("adaptive", "files"):
            raise ValueError(f"Unknown stimulus mode {c.stimulus_mode}")
        if c.stimulus_mode == "files":
            files = {int(k): v for k, v in c.audio_files.items() if v and int(k) <= len(c.rois)}
            if not files:
                raise ValueError("Choose an audio file for at least one zone.")
            for z, p in files.items():
                if not os.path.isfile(p):
                    raise ValueError(f"Audio file for zone {z} not found: {p}")

    def _load_model(self):
        from ultralytics import YOLO
        path = resolve_model_path(self.cfg.model)
        self.log(f"Loading model: {path}")
        model = YOLO(str(path))
        if self.cfg.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    model.to("cuda")
                    model.half()
                    self.log("Using CUDA with half precision")
                else:
                    self.log("No CUDA-compatible GPU found, using CPU")
            except Exception as exc:
                self.log(f"Could not use GPU ({exc}), using CPU")
        return model, model_display_name(path)

    # ---- main
    def run(self) -> dict:
        import cv2

        c = self.cfg
        self._validate()
        rois = [tuple(int(v) for v in r) for r in c.rois]
        n_zones = len(rois)
        model, model_name = self._load_model()

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"{c.subject_id}_{stamp}"
        res_dir = Path(c.output_dir) / "results"
        vid_dir = Path(c.output_dir) / "videos"
        res_dir.mkdir(parents=True, exist_ok=True)
        if c.record_video:
            vid_dir.mkdir(parents=True, exist_ok=True)
        with open(res_dir / f"{base}_zones.json", "w", encoding="utf-8") as fh:
            json.dump({"model_name": model_name, "started": stamp, "config": asdict(c)}, fh, indent=2)

        # Audio + optimiser
        opt = None
        if c.stimulus_mode == "adaptive":
            opt = make_optimizer(c.fmod_min, c.fmod_max, c.depth_min, c.depth_max, c.n_initial_points)
            audio = ToneEngine(c.carrier_freq, c.volume)
            for i, p in enumerate(opt.ask(n_points=n_zones), 1):
                audio.zone_parameters[i] = (float(p[0]), float(p[1]))
            self.log("Initial stimuli: " + ", ".join(
                f"zone {i}: {audio.zone_parameters[i][0]:.1f} Hz / depth {audio.zone_parameters[i][1]:.2f}"
                for i in range(1, n_zones + 1)))
        else:
            audio = FileEngine({k: v for k, v in c.audio_files.items() if int(k) <= n_zones},
                               c.loop_audio, c.volume)

        cap = open_source(c.source)
        is_file = not c.source.strip().isdigit()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = None
        scale_x, scale_y = w / c.img_size, h / c.img_size
        tracker, tracking = None, False
        box_center = (-1, -1)
        prev_gray = None
        frame_idx = 0
        current_zone = 0
        zone_totals = {i: 0.0 for i in range(1, n_zones + 1)}
        zone_timers = {i: 0.0 for i in range(1, n_zones + 1)}
        visits = []          # [zone, enter_s, exit_s]
        rounds = []          # rows for rounds.csv
        round_no = 1
        start = time.time()
        last_tick = start
        next_opt = start + c.round_duration_s
        end_reason = "timeout"

        try:
            if c.record_video:
                writer = cv2.VideoWriter(str(vid_dir / f"{base}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
            audio.start()
            self.log(f"Session started ({n_zones} zones, timeout {c.timeout_s:.0f} s). Press Stop to end early.")
            start = last_tick = time.time()
            next_opt = start + c.round_duration_s
            while True:
                ok, frame = cap.read()
                if not ok:
                    end_reason = "video ended" if is_file else "camera stopped delivering frames"
                    break
                frame_idx += 1
                if is_file:  # play files in real time so timing matches a live session
                    delay = start + frame_idx / fps - time.time()
                    if delay > 0:
                        time.sleep(delay)

                now = time.time()
                dt, last_tick = now - last_tick, now
                if current_zone:
                    zone_timers[current_zone] += dt
                    zone_totals[current_zone] += dt

                # Motion detection
                gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
                motion = False
                if prev_gray is not None:
                    delta = cv2.threshold(cv2.absdiff(prev_gray, gray), 25, 255, cv2.THRESH_BINARY)[1]
                    motion = cv2.countNonZero(delta) > 5000
                prev_gray = gray

                # Bayesian optimisation round
                if opt is not None and now >= next_opt:
                    configs = [list(audio.zone_parameters[i]) for i in range(1, n_zones + 1)]
                    times = [zone_timers[i] for i in range(1, n_zones + 1)]
                    for i in range(1, n_zones + 1):
                        rounds.append([round_no, i, *audio.zone_parameters[i], round(zone_timers[i], 3)])
                    opt.tell(configs, [-t for t in times])  # skopt minimises -> negative time
                    new_points = opt.ask(n_points=n_zones)
                    for i, p in enumerate(new_points, 1):
                        audio.zone_parameters[i] = (float(p[0]), float(p[1]))
                    audio.trigger_noise_burst(c.noise_burst_s)
                    zone_timers = {i: 0.0 for i in range(1, n_zones + 1)}
                    round_no += 1
                    next_opt = now + c.round_duration_s
                    self.log(f"Round {round_no - 1} done (time in zones: "
                             + ", ".join(f"{t:.1f}s" for t in times) + "). New stimuli: "
                             + ", ".join(f"{p[0]:.1f}Hz/{p[1]:.2f}" for p in new_points))

                # YOLO detection / tracking
                if (motion and not tracking) or frame_idx % c.detect_interval == 0:
                    det = model(cv2.resize(frame, (c.img_size, c.img_size)), verbose=False)[0]
                    if det.boxes is not None and len(det.boxes) > 0:
                        x1, y1, x2, y2 = det.boxes[0].xyxy.cpu().numpy()[0]
                        bx, by = int(x1 * scale_x), int(y1 * scale_y)
                        bw, bh = max(1, int((x2 - x1) * scale_x)), max(1, int((y2 - y1) * scale_y))
                        tracker = create_tracker()
                        tracker.init(frame, (bx, by, bw, bh))
                        tracking = True
                if tracking:
                    ok_t, box = tracker.update(frame)
                    if ok_t:
                        x, y, bw, bh = (int(v) for v in box)
                        box_center = (x + bw // 2, y + bh // 2)
                        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
                    else:
                        tracking = False

                # Zones
                zone = zone_at(rois, box_center)
                if zone != current_zone:
                    t_rel = now - start
                    if visits and visits[-1][2] is None:
                        visits[-1][2] = t_rel
                    if zone:
                        visits.append([zone, t_rel, None])
                    current_zone = zone
                    audio.set_zone(zone)
                for i, (x, y, rw, rh) in enumerate(rois, 1):
                    color, thick = ((0, 0, 255), 3) if i == zone else ((255, 200, 0), 1)
                    cv2.rectangle(frame, (x, y), (x + rw, y + rh), color, thick)
                    cv2.putText(frame, str(i), (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                elapsed = now - start
                info = f"Zone: {zone} | Time: {int(elapsed)}s"
                if opt is not None:
                    info += f" | Round {round_no} ({max(0, int(next_opt - now))}s left)"
                cv2.putText(frame, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if writer is not None:
                    writer.write(frame)
                self.preview(frame)
                self.status(info)

                if getattr(audio, "error", None):
                    raise RuntimeError(f"Audio output failed: {audio.error}")
                if self.stop_event is not None and self.stop_event.is_set():
                    end_reason = "stopped by user"
                    break
                if elapsed > c.timeout_s:
                    break
        finally:
            audio.stop()
            cap.release()
            if writer is not None:
                writer.release()
            end_t = time.time() - start
            if visits and visits[-1][2] is None:
                visits[-1][2] = end_t
            self._save(res_dir, base, c, visits, zone_totals, rounds, opt, end_t)
        self.log(f"Session ended: {end_reason} after {end_t:.1f} s.")
        return {"results_dir": str(res_dir), "zone_totals": zone_totals}

    # ---- outputs
    def _save(self, res_dir, base, c, visits, zone_totals, rounds, opt, duration):
        meta = {"subject": self.person, "sex": self.sex, "session": self.session}

        with open(res_dir / f"{base}_visits.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["subject", "sex", "session", "zone", "enter_s", "exit_s", "duration_s", "stimulus"])
            for zone, t0, t1 in visits:
                wr.writerow([*meta.values(), zone, f"{t0:.3f}", f"{t1:.3f}", f"{t1 - t0:.3f}",
                             self._stimulus_label(c, zone)])

        with open(res_dir / f"{base}_summary.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["subject", "sex", "session", "zone", "time_in_zone_s", "fraction_of_session"])
            for zone, t in zone_totals.items():
                wr.writerow([*meta.values(), zone, f"{t:.3f}", f"{t / duration:.4f}" if duration else ""])
            outside = max(0.0, duration - sum(zone_totals.values()))
            wr.writerow([*meta.values(), 0, f"{outside:.3f}", f"{outside / duration:.4f}" if duration else ""])

        if opt is None:
            self.log(f"Results saved in {res_dir}")
            return

        with open(res_dir / f"{base}_rounds.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["round", "zone", "f_mod", "depth_mod", "time_in_zone_s"])
            wr.writerows(rounds)

        if len(opt.yi) > 0:
            res = opt.get_result()
            path = res_dir / f"opt_{base}.csv"
            with open(path, "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["f_mod", "depth_mod", "score_neg_time"])
                for (f, d), score in zip(res.x_iters, res.func_vals):
                    wr.writerow([f, d, score])
            self.log(f"Predicted best stimulus: f_mod={res.x[0]:.2f} Hz, depth={res.x[1]:.2f}")
        else:
            self.log("Session ended before the first optimisation round; no optimiser data saved.")
        self.log(f"Results saved in {res_dir}")

    @staticmethod
    def _stimulus_label(c, zone):
        if c.stimulus_mode == "files":
            p = c.audio_files.get(zone) or c.audio_files.get(str(zone))
            return os.path.basename(p) if p else "silence"
        return "AM tone (adaptive)"
