#!/usr/bin/env python3

# /// script
# require-python = ">=3.11"
# dependencies = [
#    "ultralytics >=8.3.153",
#    "opencv-python >=4.11.0.86",
#    "pandas >=2.3.0",
#    "pygame >=2.6.1",
#    "scikit-optimize",
#    "numpy"
# ]
# ///

import os
import time
import argparse
import numpy as np
import pygame
import cv2
import pandas as pd
from threading import Thread
from datetime import datetime
from ultralytics import YOLO
from skopt import Optimizer
from skopt.space import Real

# --- Experiment Configuration ---
ROUND_DURATION_SECONDS = 30  # Change this, e.g., to 60 for 1 min; 300 for 5-min rounds

# --- Audio Constants ---
SAMPLE_RATE = 44100
CARRIER_FREQ = 440 
CHUNK_SIZE = 1024 

# --- Global Shared State ---
zone_parameters = [(2, 0.5)] * 8  # (mod_freq, depth)
current_zone_idx = 0 
noise_burst_remaining = 0 
roi_bounds = [] # Set by select_roi()

# --- Bayesian Setup ---
SPACE = [Real(2.0, 200.0, name='f_mod'), Real(0.0, 1.0, name='mod_depth')]
opt = Optimizer(SPACE, base_estimator="GP", n_initial_points=4)
zone_timers = {i: 0.0 for i in range(1, 8)}

###################
# Audio Functions #
###################

def generate_tone_chunk(phase, mod_freq, mod_depth, duration_samples):
    t = (np.arange(duration_samples) + phase) / SAMPLE_RATE
    
    # mod_depth is already 0.0 to 1.0 from the SPACE
    # We use 1.0 as the multiplier to ensure we never exceed digital 0dB
    carrier = np.sin(2 * np.pi * CARRIER_FREQ * t)
    
    # This modulator oscillates between (1 - mod_depth) and 1.0
    # If mod_depth is 1.0, it oscillates between 0.0 and 1.0 (Full AM)
    modulator = (1.0 - mod_depth) + (mod_depth * 0.5 * (1.0 + np.sin(2 * np.pi * mod_freq * t)))
    
    wave = carrier * modulator
    return (wave * 32767).astype(np.int16)

def generate_white_noise(duration_samples):
    noise = np.random.uniform(-1, 1, duration_samples)
    return (noise * 12000).astype(np.int16) 

def audio_thread_func(stop_callback):
    global current_zone_idx, noise_burst_remaining, zone_parameters
    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1)
    channel = pygame.mixer.Channel(0)
    sample_clock = 0
    
    while not stop_callback():
        m_freq, m_depth = zone_parameters[current_zone_idx]
        
        # Determine if we play silence (Zone 0) or the AM Tone
        if current_zone_idx == 0 and noise_burst_remaining <= 0:
            chunk = np.zeros(CHUNK_SIZE, dtype=np.int16)
        else:
            chunk = generate_tone_chunk(sample_clock, m_freq, m_depth, CHUNK_SIZE)
            
            # If a burst has been requested by the main loop, mix it in
            if noise_burst_remaining > 0:
                noise_chunk = generate_white_noise(CHUNK_SIZE)
                chunk = np.clip(chunk.astype(np.int32) + noise_chunk, -32768, 32767).astype(np.int16)
                noise_burst_remaining -= CHUNK_SIZE
        
        sound = pygame.sndarray.make_sound(chunk)
        while channel.get_queue() and not stop_callback():
            time.sleep(0.002)
        channel.queue(sound)
        sample_clock += CHUNK_SIZE


def Check_userdata(test_person_arg=None):
    global test_person, datestmp, filename, sex, session, person

    if test_person_arg:
        test_person = test_person_arg
        check_input = test_person.split("_")
        if len(check_input) != 3:
            raise ValueError(f"Invalid test_person format: '{test_person}'. Expected like m_tab_01")
        sex = check_input[0]
        if sex not in ("m", "f", "x"):
            raise ValueError(f"Invalid sex '{sex}'. Must be m, f, or x")
        session = check_input[2]
        try:
            int(session)
        except ValueError:
            raise ValueError(f"Invalid session '{session}'. Must be a number")
        person = check_input[1]
        datestmp = time.strftime("%Y%m%d")
        filename = test_person + "_" + datestmp + ".csv"
        return

    # Interactive mode
    while True:
        test_person = input("Enter test person (m_tab_01): ")
        datestmp = time.strftime("%Y%m%d")
        filename = test_person + "_" + datestmp + ".csv"
        check_input = test_person.split("_")

        if len(check_input) != 3:
            print("length error - use format: m_tab_01")
            continue
        sex = check_input[0]
        if sex not in ("m", "f", "x"):
            print("sex error - must be m, f, or x")
            continue
        session = check_input[2]
        try:
            int(session)
        except ValueError:
            print("number error - session must be a number")
            continue
        person = check_input[1]
        break

def log_event(cond):
    global start_time, previous_time, df, previous_cond, previous_songs, songs

    if cond == "free":
        songs = []
    now = datetime.now()
    prev_time_short = previous_time.strftime('%H:%M:%S')
    now_short = now.strftime('%H:%M:%S')
    new_line = {
        'subject': person, 'sex': sex, 'session': session,
        'start': prev_time_short, 'end': now_short, 'condition': previous_cond,
        'time': (now - previous_time).total_seconds(), 'stimulus': previous_songs
    }
    df.loc[len(df)] = new_line
    previous_time = start_time
    start_time = now
    previous_songs = songs
    previous_cond = cond

def Set_up_video(model_arg=None):
    global yolo, filename, cwd, output_save_name

    cwd = os.getcwd()
    model_folder = os.path.join(cwd, "models")

    if model_arg is not None:
        # Non-interactive: use provided model index or name
        models = sorted(os.listdir(model_folder))
        if isinstance(model_arg, int):
            yolo_model = models[model_arg]
        else:
            yolo_model = model_arg
    else:
        # Interactive mode
        models = sorted([d for d in os.listdir(model_folder)
                        if os.path.isdir(os.path.join(model_folder, d))])
        print("\nChoose your model:\n")
        while True:
            for i in range(len(models)):
                print(i, ":", models[i])
            try:
                model = int(input())
            except ValueError:
                print("must be a number between 0 and", len(models)-1)
                continue
            if not 0 <= model < len(models):
                print("must be a number between 0 and", len(models)-1)
                continue
            yolo_model = models[model]
            break

    yolo_model_path = os.path.join(model_folder, yolo_model, "model.pt")
    print(f"Loading model: {yolo_model}")
    yolo = YOLO(yolo_model_path)

    # Use CUDA if available
    try:
        yolo.to("cuda")
        yolo.half()
        print("Using CUDA with half precision")
    except Exception:
        print("No CUDA compatible GPU, using CPU")

    video_name = test_person + "_" + datestmp + ".mp4"
    video_output_dir = os.path.join(cwd, "outputs", "videos")
    os.makedirs(video_output_dir, exist_ok=True)
    output_save_name = os.path.join(video_output_dir, video_name)
    result_dir = os.path.join(cwd, "outputs", "results")
    os.makedirs(result_dir, exist_ok=True)
    filename = os.path.join(result_dir, filename)

def select_roi():
    global videoCap, points_order, roi_bounds

    videoCap = cv2.VideoCapture(0)
    roi_limit = 7
    points_order = []
    ret, frame = videoCap.read()
    if not ret:
        print("no video")
        quit()

    roi_positions = cv2.selectROIs("Select ROIs", frame)
    cv2.destroyWindow("Select ROIs")
    roi_positions = roi_positions[:roi_limit]

    # Pre-compute ROI bounds for faster lookup (avoid recalculating every frame)
    roi_bounds = []
    for i in range(len(roi_positions)):
        add = i + 1
        temp_point = [add]
        for j in roi_positions[i]:
            temp_point.append(int(j))
        points_order.append(temp_point)
        # Pre-compute: [id, x_min, x_max, y_min, y_max]
        x1 = temp_point[1]
        x2 = x1 + temp_point[3]
        y1 = temp_point[2]
        y2 = y1 + temp_point[4]
        roi_bounds.append((add, x1, x2, y1, y2))

###################
# Video Functions #
###################

def inside_box(x_min, x_max, y_min, y_max, x, y):
    return (x_min <= x <= x_max) and (y_min <= y <= y_max)

def Process_video(timeout_seconds=308, detect_interval=10, img_size=512):
    global videoCap, out_writer, zone_parameters, zone_timers, current_zone_idx
    
    # --- 1. Initialization ---
    prog_start = time.time()
    last_tick_time = prog_start
    next_opt_time = prog_start + ROUND_DURATION_SECONDS  # First optimization after n s
    
    stream_w = int(videoCap.get(cv2.CAP_PROP_FRAME_WIDTH))
    stream_h = int(videoCap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = videoCap.get(cv2.CAP_PROP_FPS) or 30.0
    out_writer = cv2.VideoWriter(output_save_name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (stream_w, stream_h))

    scale_x, scale_y = stream_w / img_size, stream_h / img_size
    tracker, tracking, active_object, activepoint = None, False, False, []
    box_center = [0, 0]
    frame_idx = 0
    prev_gray = None

    print(f"Starting Video Processing... Timeout: {timeout_seconds}s")

    while True:
        ret, frame = videoCap.read()
        if not ret: break
        frame_idx += 1

        # --- 2. Timing and ROI Accumulation ---
        now = time.time()
        dt = now - last_tick_time
        last_tick_time = now

        if active_object and len(activepoint) > 0:
            rid = activepoint[0]
            # Accumulate time spent in this specific zone
            zone_timers[rid] = zone_timers.get(rid, 0.0) + dt

        # --- 3. Motion Detection ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        motion_detected = False
        if prev_gray is not None:
            delta = cv2.absdiff(prev_gray, gray)
            thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
            if cv2.countNonZero(thresh) > 5000:
                motion_detected = True
        prev_gray = gray

        # --- 4. Optimization Trigger (The Fix) ---
        if now >= next_opt_time:
            n_rois = len(roi_bounds)
            if n_rois > 0:
                print(f"\n--- OPTIMIZING (Interval Reached) ---")
                
                # Gather params and results for zones 1 to N
                current_configs = [zone_parameters[i] for i in range(1, n_rois + 1)]
                observed_times = [zone_timers.get(i, 0.0) for i in range(1, n_rois + 1)]
                
                # Tell optimizer: we use negative time because skopt minimizes by default
                opt.tell(current_configs, [-t for t in observed_times])

                # This triggers a 1-second burst immediately after 
                # new values are drawn, regardless of zone entry.
                global noise_burst_remaining
                noise_burst_remaining = int(1.0 * SAMPLE_RATE) 
                
                # Reset for next round (flexible interval)
                next_opt_time = now + 60
                
                # Ask for new parameters
                new_points = opt.ask(n_points=n_rois)
                
                # Update live parameters
                for i, params in enumerate(new_points):
                    zone_parameters[i+1] = tuple(params)
                
                # Reset timers for the next round
                zone_timers = {i: 0.0 for i in range(1, 8)}
                next_opt_time = now + ROUND_DURATION_SECONDS  # Set next interval
                print(f"New Stimuli Deployed: {new_points}. Next update in {ROUND_DURATION_SECONDS}s.")

        # --- 5. YOLO / Tracking ---
        if (motion_detected and not tracking) or frame_idx % detect_interval == 0:
            detect_frame = cv2.resize(frame, (img_size, img_size))
            results = yolo(detect_frame, verbose=False)[0]
            if results.boxes:
                box = results.boxes[0]
                x1_y, y1_y, x2_y, y2_y = box.xyxy.cpu().numpy()[0]
                x, y, w, h = int(x1_y*scale_x), int(y1_y*scale_y), int((x2_y-x1_y)*scale_x), int((y2_y-y1_y)*scale_y)
                tracker = cv2.TrackerKCF_create()
                tracker.init(frame, (x, y, w, h))
                tracking = True

        if tracking:
            success, box = tracker.update(frame)
            if success:
                x, y, w, h = [int(v) for v in box]
                box_center = (x + w//2, y + h//2)
                cv2.rectangle(frame, (x, y), (x+h, y+h), (0, 255, 255), 2)
            else:
                tracking = False

        # --- 6. ROI Collision Logic ---
        found_in_roi = False
        for rid, rx1, rx2, ry1, ry2 in roi_bounds:
            if (rx1 <= box_center[0] <= rx2) and (ry1 <= box_center[1] <= ry2):
                active_object = True
                activepoint = [rid, rx1, rx2, ry1, ry2]
                current_zone_idx = rid
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 3)
                found_in_roi = True
                break
        
        if not found_in_roi:
            active_object = False
            current_zone_idx = 0

        # --- 7. UI and Exit ---
        cv2.putText(frame, f"Zone: {current_zone_idx} | Time: {int(now - prog_start)}s", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Experiment', frame)
        out_writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or (now - prog_start) > timeout_seconds:
            print("Session complete or user quit.")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Place Preference Experiment")
    parser.add_argument("--test-person", type=str, help="Test person ID (e.g. m_tab_01)")
    parser.add_argument("--model", type=str, help="Model folder name or index")
    parser.add_argument("--model-index", type=int, help="Model index number")
    parser.add_argument("--timeout", type=int, default=308, help="Session timeout in seconds")
    parser.add_argument("--detect-interval", type=int, default=10, help="YOLO detection interval")
    parser.add_argument("--img-size", type=int, default=512, help="YOLO image size")
    args = parser.parse_args()

    # Define these globally so Check_userdata can modify them
    global person, sex, session, test_person, datestmp, filename, model_arg, cwd
    person, sex, session = "", "", ""
    cwd = os.getcwd()

    Check_userdata(args.test_person)
    model_arg = args.model_index if args.model_index is not None else args.model
    Set_up_video(model_arg)
    select_roi()

    # --- Get initial suggestions from BO immediately ---
    initial_points = opt.ask(n_points=4)
    for i, params in enumerate(initial_points):
        zone_parameters[i+1] = tuple(params)
    print(f"Initial Stimuli Assigned: {zone_parameters[1:5]}")

    stop_threads = False
    prog_start_time = time.time()
    play_thread = Thread(target=audio_thread_func, args=(lambda: stop_threads, prog_start_time))
    play_thread.start()

    try:
        Process_video(
            timeout_seconds=args.timeout,
            detect_interval=args.detect_interval,
            img_size=args.img_size
        )
    finally:
        stop_threads = True
        if play_thread.is_alive():
            play_thread.join()
        
        # --- Save Bayesian Results Safely ---
        # ONLY run this if the optimizer actually has data points
        if len(opt.yi) > 0:
            res = opt.get_result()
            best_f, best_d = res.x
            
            trials_df = pd.DataFrame(res.x_iters, columns=['f_mod', 'depth_mod'])
            trials_df['score_neg_time'] = res.func_vals
            
            results_path = os.path.join(cwd, "outputs", "results", f"opt_{test_person}.csv")
            trials_df.to_csv(results_path, index=False)
            
            print(f"\n--- Experiment Summary ---")
            print(f"Final Predicted Best Stimulus: Freq={best_f:.2f}Hz, Depth={best_d:.2f}")
            print(f"Detailed logs saved to: {results_path}")
        else:
            print("\n--- Experiment Summary ---")
            print("Session ended before first optimization cycle. No data saved.")

        # Cleanup hardware
        videoCap.release()
        if 'out_writer' in globals():
            out_writer.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
