# Place Preference – desktop app

A graphical app for the place-preference pipeline. Each step of the original
scripts (in `original_scripts/`) is one tab:

| Tab | Original script | What it does |
|---|---|---|
| 1 · Prepare dataset | `organize_CVAT_to_YOLO.py` | CVAT export → YOLO folder layout, train/val/test split (default 70/10/20) |
| 2 · Fine-tune model | `fineTune_yolo.py` | Fine-tunes a YOLO model (default 10 epochs), saves `model.pt` + metrics |
| 3 · Demo video | `demo_yolo.py` | Optional: draws the detections into a recorded video to check a model |
| 4 · Place preference | `select_ROI_place_preference.py` | Live session: zones, tracking, sound per zone, logging |

All output from the processing (including Ultralytics training progress) goes to
the log panel at the bottom. **Stop** (bottom right) cancels the running task.
The app remembers every setting between runs.

## Using the app

### 1 · Prepare dataset
* **CVAT dataset folder**: the unzipped CVAT export (format *Ultralytics YOLO
  Detection 1.0*), containing `labels/train`, `data.yaml` and `train.txt`.
* **Images folder**: the folder with the image files.
* The dataset folder is reorganised **in place**, so keep a copy of the export.
  The app checks everything first and refuses to start if images are missing or
  the folder was already converted, so a bad input can't leave it half-converted.
* The test set goes to `<test location>/<dataset name>/` and gets its own
  `data.yaml`, so tab 2 can evaluate the final model on it.
* With the same seed you get exactly the same split as with the original script.

### 2 · Fine-tune model
* **Base model**: a `.pt` file, either a model you fine-tuned earlier or an
  Ultralytics model. You can also just type `yolo11n.pt` and it is downloaded.
* Output: `<output folder>/yolo_<date-time>/model.pt`, `val_performance.csv`,
  `test_performance.csv` (if a test set is given), `metadata.csv`, and the
  Ultralytics training plots in `training/`.
* Training on a CPU is slow. With an NVIDIA GPU, use the CUDA build (see below);
  on Apple Silicon set *Device* to `mps`.

### 3 · Demo video
Same options as `demo_yolo.py`, plus a live preview.

### 4 · Place preference
1. Enter the **subject ID** (`sex_name_session`, e.g. `m_tab_01`) and choose the model.
2. **Camera / video**: `0` is the first camera. You can also choose a video file
   to test the whole set-up without animals. It is played in real time.
3. **Grab frame & draw zones**: drag up to 7 rectangles. Zone numbers follow the
   drawing order. Zones can be saved and loaded as `.json` so they stay identical
   across sessions.
4. Choose the **sound**:
   * **Adaptive AM tones** (the original script's behaviour): a 440 Hz carrier,
     amplitude-modulated differently in each zone. After every round (default
     30 s), a Bayesian optimiser gets the time spent in each zone and proposes new
     modulation frequency/depth values, and a 1 s noise burst marks the change.
   * **One audio file per zone**: choose a wav/ogg/mp3/flac file for each zone.
     It plays (looped) while the animal is in that zone. Empty zone = silence.
5. **Start session**. It ends after *Duration* seconds (default 308, as in the
   original) or when you press Stop.

Outputs in the chosen output folder:

```
videos/<subject>_<date-time>.mp4              annotated video
results/<subject>_<date-time>_zones.json      zones + all settings of the session
results/<subject>_<date-time>_visits.csv      every zone entry/exit with times
results/<subject>_<date-time>_summary.csv     total time per zone (zone 0 = outside)
results/<subject>_<date-time>_rounds.csv      adaptive mode: stimulus + time per zone per round
results/opt_<subject>_<date-time>.csv         adaptive mode: optimiser trials (as in the original)
```

## Getting the executables

PyInstaller can't cross-compile, so each OS has to be built on that OS. The
included GitHub Actions workflow (`.github/workflows/build.yml`) does this on
GitHub's own Windows, macOS and Linux machines:

1. Put this folder in a GitHub repository (it can be private).
2. On GitHub, go to **Actions → Build executables → Run workflow**. Choose
   `cpu` (smaller, about 1 GB unpacked) or `cu124` (NVIDIA GPU support, about 3 GB)
   for the Windows/Linux builds.
3. After about 20–30 min, download the zips from the run's **Artifacts** section:
   `PlacePreference-windows-x64.zip`, `PlacePreference-macos-arm64.zip`,
   `PlacePreference-linux-x64.tar.gz`.
   If you push a tag such as `v1.0.0`, they are also attached to a GitHub Release.

Before packaging, each build runs a self-test that loads PyTorch/YOLO, OpenCV,
the optimiser and the audio library, and converts a small synthetic dataset.

**Running them**
* **Windows**: unzip, then run `PlacePreference\PlacePreference.exe`. SmartScreen
  may warn ("unknown publisher"). Click *More info → Run anyway*.
* **macOS** (Apple Silicon): unzip and move `PlacePreference.app` to Applications.
  The app isn't notarised, so the first time, right-click → *Open* (or run
  `xattr -dr com.apple.quarantine /Applications/PlacePreference.app`).
  Allow camera access when asked.
* **Linux**: `tar xzf PlacePreference-linux-x64.tar.gz && ./PlacePreference/PlacePreference`

Intel Macs aren't built because PyTorch no longer ships wheels for them. On
an Intel Mac, run from source (below).

### Building locally / running from source

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or see requirements.txt
pip install -r requirements.txt
pip uninstall -y opencv-python opencv-python-headless && pip install opencv-contrib-python
python run_app.py                 # start the GUI
python run_app.py --self-test     # check the installation

pip install pyinstaller
pyinstaller packaging/place_preference.spec --noconfirm   # -> dist/
```

## Code layout

```
run_app.py              entry point (GUI / --self-test)
pp_app/core/            processing logic, no GUI code (usable from Python scripts)
  organize.py  finetune.py  demo.py  experiment.py  audio.py
pp_app/gui/             Tkinter user interface
packaging/              PyInstaller spec
original_scripts/       the scripts this app is based on (unchanged)
```

## Changes compared to the original scripts

* `select_ROI_place_preference.py`:
  * The audio thread was started with two arguments but its function takes one,
    so the thread crashed immediately and **no sound was played**. Fixed.
  * Initial stimuli were requested for 4 zones regardless of how many zones were
    drawn, so zones 5–7 kept a fixed default stimulus. Now one per zone.
  * The tracking box was drawn with height instead of width (cosmetic).
  * The model is chosen with a file picker instead of a `models/` folder next
    to the script.
  * Camera index and video file are selectable (camera 0 was hard-coded).
  * Results are saved with date *and time*, so a second session on the same day
    doesn't overwrite the first.
  * Additional outputs: visits, per-zone summary, per-round data, zone file.
* `organize_CVAT_to_YOLO.py`: `--split_test False` on the command line was read
  as *True* (`type=bool`); the GUI uses checkboxes. Inputs are validated before
  anything is moved. Image extensions other than `.png` work. The test set gets
  a `data.yaml`.
* `fineTune_yolo.py`: accepts a `.pt` file directly (or a folder with `model.pt`,
  as before). Training runs are stored inside the output folder (instead of
  `runs/` in the current directory). Optional evaluation on the test set.
* `demo_yolo.py`: if no class names are given, the names stored in the model are used.
