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
for pkg in ("ultralytics", "skopt", "torchvision"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += collect_submodules("pp_app")

# torchvision's compiled operators (_C.so / _C.pyd: NMS etc., needed by YOLO) are
# loaded with torch.ops.load_library, not imported, so PyInstaller does not find
# them by itself. Put them explicitly next to torchvision's Python files.
import glob
import importlib.util

_tv = importlib.util.find_spec("torchvision")
if _tv is not None and _tv.origin:
    for _f in glob.glob(os.path.join(os.path.dirname(_tv.origin), "_C*")):
        if os.path.isfile(_f):
            binaries.append((_f, "torchvision"))
            print("Adding torchvision extension:", _f)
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

excludes = ["tensorboard", "IPython", "jupyter", "notebook", "pytest"]
if sys.platform == "darwin":
    # pygame imports the deprecated pkg_resources but falls back gracefully without
    # it; PyInstaller's start-up hook for pkg_resources crashes on the macOS build
    # ("module 'pkg_resources' has no attribute 'NullProvider'"), so leave it out.
    excludes.append("pkg_resources")

a = Analysis(
    [os.path.join(ROOT, "run_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    # torchvision registers operators using its Python source; keep .py files too.
    module_collection_mode={"torchvision": "pyz+py"},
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
