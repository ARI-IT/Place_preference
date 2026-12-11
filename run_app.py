"""Entry point for the Place Preference GUI (also used by PyInstaller).

    python run_app.py                      start the GUI
    python run_app.py --self-test [log]    check that all components load (used by the CI build)
"""

import multiprocessing
import sys


def self_test(log_path=None) -> int:
    """Exercise every heavy dependency without needing a display, camera or sound card."""
    import io
    import os
    import tempfile
    import traceback

    out = open(log_path, "w", encoding="utf-8") if log_path else (sys.stdout or io.StringIO())
    sys.stdout = sys.stderr = out
    ok = True

    def step(name, fn):
        nonlocal ok
        try:
            fn()
            print(f"[ OK ] {name}", flush=True)
        except Exception:
            ok = False
            print(f"[FAIL] {name}\n{traceback.format_exc()}", flush=True)

    def gui_modules():
        import tkinter  # noqa: F401
        from PIL import ImageTk  # noqa: F401
        from pp_app.gui import app, roi_selector  # noqa: F401

    def opencv():
        import cv2
        import numpy as np
        from pp_app.core.experiment import create_tracker
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[100:140, 100:160] = 255
        t = create_tracker()
        t.init(frame, (95, 95, 70, 50))
        t.update(frame)
        print(f"       OpenCV {cv2.__version__}, tracker {type(t).__name__}")

    def torchvision_ops():
        import glob
        import importlib.util
        import torch
        spec = importlib.util.find_spec("torchvision")
        folder = os.path.dirname(spec.origin)
        ext = [f for f in glob.glob(os.path.join(folder, "_C*")) if os.path.isfile(f)]
        print(f"       torchvision folder: {folder}")
        print(f"       extension files: {[os.path.basename(f) for f in ext] or 'NONE'}")
        if not ext:
            raise RuntimeError("torchvision's compiled extension (_C) is missing from the package")
        torch.ops.load_library(ext[0])  # raises with the real reason if it cannot be loaded
        import torchvision
        torchvision.ops.nms(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([1.0]), 0.5)
        print(f"       torchvision {torchvision.__version__}")

    def yolo():
        import numpy as np
        import torch
        from ultralytics import YOLO
        m = YOLO("yolo11n.yaml")  # built from the bundled config, no download needed
        m.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)
        print(f"       torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")

    def optimiser():
        from pp_app.core.experiment import make_optimizer
        opt = make_optimizer(n_initial_points=4)
        for _ in range(3):  # 9 points > 4 initial points, so the GP is actually fitted
            pts = opt.ask(n_points=3)
            opt.tell(pts, [-1.0, -2.0, -3.0])
        opt.get_result()

    def audio():
        import pygame  # noqa: F401
        import pygame.sndarray  # noqa: F401
        from pp_app.core.audio import generate_tone_chunk
        assert generate_tone_chunk(0, 10, 0.5, 1024, 44100, 440).shape == (1024,)

    def organize():
        from pp_app.core.organize import OrganizeConfig, organize as run
        with tempfile.TemporaryDirectory() as d:
            imgs, ds = os.path.join(d, "images"), os.path.join(d, "ds")
            os.makedirs(imgs)
            os.makedirs(os.path.join(ds, "labels", "train"))
            names = [f"m{i % 2}_{i:03d}.png" for i in range(20)]
            for n in names:
                open(os.path.join(imgs, n), "wb").close()
                with open(os.path.join(ds, "labels", "train", n[:-4] + ".txt"), "w") as fh:
                    fh.write("0 0.5 0.5 0.1 0.1\n")
            with open(os.path.join(ds, "train.txt"), "w") as fh:
                fh.write("\n".join(f"data/images/train/{n}" for n in names))
            with open(os.path.join(ds, "data.yaml"), "w") as fh:
                fh.write("names:\n  0: mouse\n")
            s = run(OrganizeConfig(ds, imgs, os.path.join(d, "test_sets"), seed=23), log=lambda m: None)
            assert (s["train"], s["val"], s["test"]) == (14, 2, 4), s

    step("GUI modules", gui_modules)
    step("OpenCV + tracker", opencv)
    step("torchvision operators", torchvision_ops)
    step("PyTorch + Ultralytics YOLO", yolo)
    step("scikit-optimize", optimiser)
    step("pygame audio", audio)
    step("dataset organiser", organize)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED", flush=True)
    return 0 if ok else 1


def main():
    multiprocessing.freeze_support()  # needed for training data-loader workers in the frozen app
    if "--self-test" in sys.argv:
        i = sys.argv.index("--self-test")
        log = sys.argv[i + 1] if len(sys.argv) > i + 1 else None
        sys.exit(self_test(log))

    from pp_app.gui.logview import install_redirect
    install_redirect()  # before Ultralytics is imported anywhere
    from pp_app.gui.app import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()
