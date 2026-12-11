# PyInstaller spec - build with:   pyinstaller packaging/place_preference.spec --noconfirm
# Must be run on the target OS (PyInstaller cannot cross-compile).
# Result: dist/PlacePreference/ (Windows, Linux) or dist/PlacePreference.app (macOS).
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
NAME = "PlacePreference"

datas, binaries, hiddenimports = [], [], []
# Ultralytics loads model/dataset YAML configs at runtime and imports modules dynamically.
for pkg in ("ultralytics", "skopt"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("pp_app")
# Package metadata: Ultralytics and others look up installed versions at runtime
# (importlib.metadata), which fails in a frozen app unless the metadata is bundled.
for dist in ("torch", "torchvision", "ultralytics", "ultralytics-thop", "numpy", "opencv-contrib-python",
             "opencv-python", "scikit-learn", "scikit-optimize", "scipy", "pillow", "pygame", "pyyaml",
             "matplotlib", "polars", "psutil", "requests", "tqdm"):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass  # not installed - fine
hiddenimports += ["sklearn.gaussian_process", "sklearn.utils._typedefs", "PIL.ImageTk", "pygame.sndarray"]

a = Analysis(
    [os.path.join(ROOT, "run_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tensorboard", "IPython", "jupyter", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=False,            # no terminal window; output goes to the log panel
    upx=False,
    icon=None,
)

coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{NAME}.app",
        bundle_identifier="org.placepreference.app",
        info_plist={
            "NSCameraUsageDescription": "The camera is used to track the animal during place-preference sessions.",
            "NSHighResolutionCapable": True,
            "CFBundleShortVersionString": "1.0.0",
        },
    )
